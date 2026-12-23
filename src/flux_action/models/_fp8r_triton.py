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
"""Use MXFP8 instructions for rowwise FP8 matrix multiplication.

To preserve the model's quantization scheme, we set all block scales to one
and apply the original row scales after each dot product.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor

MXFP8_BLOCK_SIZE = tl.constexpr(32)
E8M0_ONE = tl.constexpr(127)


def supports_layout(x: Tensor, weight: Tensor, x_scale: Tensor, weight_scale: Tensor) -> bool:
    # These shapes have complete tiles. The kernel uses flat offsets without masks.
    return (
        weight.shape in ((3072, 3072), (3072, 9216), (18432, 3072))
        and x.shape in ((2816, weight.shape[1]), (3200, weight.shape[1]))
        and x_scale.shape == (x.shape[0],)
        and weight_scale.shape == (weight.shape[0],)
        and x.dtype == weight.dtype == torch.float8_e4m3fn
        and x_scale.dtype == weight_scale.dtype == torch.float32
        and all(t.device == x.device and t.is_contiguous() for t in (x, weight, x_scale, weight_scale))
    )


@triton.jit
def _multiply(
    X,
    W,
    SX,
    SW,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tl.static_assert(M % BM == 0)
    tl.static_assert(N % BN == 0)
    tl.static_assert(K % BK == 0)
    tl.static_assert(BK % MXFP8_BLOCK_SIZE == 0)

    # Favor cache reuse of the larger input. Adjacent program IDs share
    # a weight tile when N > M and an activation tile otherwise.
    pid = tl.program_id(0)
    if N > M:
        row, col = pid % (M // BM), pid // (M // BM)
    else:
        row, col = pid // (N // BN), pid % (N // BN)
    rows = row * BM + tl.arange(0, BM)
    cols = col * BN + tl.arange(0, BN)

    x_unit_scales = tl.full((BM, BK // MXFP8_BLOCK_SIZE), E8M0_ONE, tl.uint8)
    w_unit_scales = tl.full((BN, BK // MXFP8_BLOCK_SIZE), E8M0_ONE, tl.uint8)
    acc = tl.zeros((BM, BN), tl.float32)
    for step in range(K // BK):
        k = step * BK + tl.arange(0, BK)
        x = tl.load(X + (rows[:, None] * K + k[None, :]))
        w = tl.load(W + (cols[:, None] * K + k[None, :]))
        acc = tl.dot_scaled(x, x_unit_scales, "e4m3", tl.trans(w), w_unit_scales, "e4m3", acc=acc)

    # Apply the activation scale first to match PyTorch's rounding.
    x_scale = tl.load(SX + rows)
    w_scale = tl.load(SW + cols)
    result = (acc * x_scale[:, None]) * w_scale[None, :]
    tl.store(Y + (rows[:, None] * N + cols[None, :]), result)


@torch.library.custom_op("flux_action::fp8r_mm_via_mxfp8", mutates_args=(), device_types="cuda")
def fp8r_mm_via_mxfp8(x: Tensor, weight: Tensor, x_scale: Tensor, weight_scale: Tensor) -> Tensor:
    if not supports_layout(x, weight, x_scale, weight_scale):
        raise ValueError("invalid input layout for the FP8r Triton kernel")
    m, k = x.shape
    n = weight.shape[0]
    with torch.cuda.device(x.device):
        out = x.new_empty((m, n), dtype=torch.bfloat16)
        bm, bn, bk = 128, 256, 128
        grid = ((m // bm) * (n // bn),)
        _multiply[grid](
            x,
            weight,
            x_scale,
            weight_scale,
            out,
            m,
            n,
            k,
            BM=bm,
            BN=bn,
            BK=bk,
            num_warps=8,
            num_stages=3,
        )
    return out


@fp8r_mm_via_mxfp8.register_fake
def _infer_output(x, weight, x_scale, weight_scale):
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16)
