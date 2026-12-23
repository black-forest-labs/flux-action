# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from unittest.mock import Mock

import pytest
import torch

from flux_action.models import transformer_inf_fp8r as fp

WEIGHT_SHAPES = [(3072, 3072), (3072, 9216), (18432, 3072)]


@pytest.mark.parametrize(
    "name, has_triton, expected",
    [
        ("NVIDIA GeForce RTX 5080", True, fp._fp8r_mm),
        ("NVIDIA GeForce RTX 5090", True, fp._fp8r_mm),
        ("NVIDIA GeForce RTX 5090", False, fp._scaled_mm),
        ("NVIDIA GeForce RTX 5090 Laptop GPU", True, fp._scaled_mm),
        ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", True, fp._scaled_mm),
        ("NVIDIA B200", True, fp._scaled_mm),
    ],
)
def test_matmul_backend(monkeypatch, name, has_triton, expected):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: name)
    monkeypatch.setattr(fp, "find_spec", lambda package: object() if has_triton else None)
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    model = Mock(_compiled_hot=None)
    model._weight_spec.return_value = (torch.device("cuda"), torch.bfloat16)
    fp.FP8RInferenceDiT.compile_hot(model)
    model._compiled_hot()
    model._forward_math.assert_called_once_with(matmul=expected)


@pytest.mark.parametrize("m", [2816, 3200])
@pytest.mark.parametrize(("n", "k"), WEIGHT_SHAPES)
def test_matmul_layout(monkeypatch, m, n, k):
    pytest.importorskip("triton")
    from flux_action.models import _fp8r_triton

    monkeypatch.setattr(_fp8r_triton, "fp8r_mm_via_mxfp8", lambda *args: "triton")
    monkeypatch.setattr(fp, "_scaled_mm", lambda *args: "row")
    with torch.device("meta"):
        x = torch.empty(m, k, dtype=torch.float8_e4m3fn)
        w = torch.empty(n, k, dtype=x.dtype)
        sx, sw = torch.empty(m), torch.empty(n)
        assert fp._fp8r_mm(x, w, sx, sw) == "triton"
        assert fp._fp8r_mm(x, w.T.contiguous().T, sx, sw) == "row"
        assert fp._fp8r_mm(x, w, sx, sw[:-1]) == "row"
        assert fp._fp8r_mm(x, w, sx.bfloat16(), sw) == "row"
        assert fp._fp8r_mm(torch.empty(3328, k, dtype=x.dtype), w, torch.empty(3328), sw) == "row"


@pytest.mark.parametrize("m", [2816, 3200])
@pytest.mark.parametrize(("n", "k"), WEIGHT_SHAPES)
def test_compiled_products_match_row_scaling(monkeypatch, m, n, k):
    device = torch.device("cuda")
    if not torch.cuda.is_available() or not fp._use_block_scaling(device):
        pytest.skip("requires Triton and a desktop RTX 5080 or 5090")

    rng = torch.Generator(device=device).manual_seed(7)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device, generator=rng)
    w = torch.randn(n, k, dtype=torch.bfloat16, device=device, generator=rng)
    # This pair of rows changes one BF16 bit if the scales are multiplied first.
    x[0].zero_()
    x[0, 0] = 1
    w[0].zero_()
    w[0, 0], w[0, 1] = 1 / 256, 203 / 128
    a, sa = fp._quantize_fp8r(x)
    b, sb = fp._quantize_fp8r(w)
    expected = fp._scaled_mm(a, b, sa, sb)
    # Fail if the compiled path falls back to the reference operation.
    monkeypatch.setattr(fp, "_scaled_mm", None)
    actual = torch.compile(fp._fp8r_mm, fullgraph=True, dynamic=False)(a, b, sa, sb)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
