"""Generate small, valid placeholder episodes for local testing of the FLUX 3 Action site.

Every generated episode is explicitly marked ``policy: "scripted"`` and kept in
``flux_space/site/sample_episodes/`` (separate from real FLUX output).

Uses only Python standard library + ``ffmpeg`` (to encode tiny valid H.264 MP4s
and JPEG posters). Never writes to /tmp.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

SITE_ROOT = Path(__file__).resolve().parent
DEFAULT_SAMPLE_DIR = SITE_ROOT / "sample_episodes"

# Compact 5x7 uppercase bitmap font for clear placeholder captions without drawtext/freetype.
FONT_5X7: dict[str, tuple[str, ...]] = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
}

PLACEHOLDER_EPISODES: tuple[dict[str, Any], ...] = (
    {
        "episode_id": "scripted_ithor_kitchen_close_01",
        "scene": "ithor_kitchen_01",
        "task_set": "close",
        "prompt": "close the microwave door",
        "seed": 0,
        "success": True,
        "duration_s": 2.0,
        "steps": 30,
        "steps_per_prediction": 32,
        "policy": "scripted",
        "checkpoint": "scripted_standin_not_flux",
        "mean_inference_ms": 0.42,
        "simulator": "MolmoSpaces (MuJoCo)",
        "simulator_version": "0.2.9",
        "created_at": "2026-12-16T15:00:00Z",
        "accent": (56, 128, 198),
    },
    {
        "episode_id": "scripted_ithor_kitchen_open_02",
        "scene": "ithor_kitchen_01",
        "task_set": "open",
        "prompt": "open the lower cabinet drawer",
        "seed": 1,
        "success": False,
        "duration_s": 2.0,
        "steps": 30,
        "steps_per_prediction": 32,
        "policy": "scripted",
        "checkpoint": "scripted_standin_not_flux",
        "mean_inference_ms": 0.39,
        "simulator": "MolmoSpaces (MuJoCo)",
        "simulator_version": "0.2.9",
        "created_at": "2026-12-16T15:01:00Z",
        "accent": (186, 102, 54),
    },
    {
        "episode_id": "scripted_procthor_kitchen_pick_01",
        "scene": "procthor_kitchen_12",
        "task_set": "pick",
        "prompt": "pick up the ceramic mug from the counter",
        "seed": 0,
        "success": True,
        "duration_s": 2.0,
        "steps": 30,
        "steps_per_prediction": 32,
        "policy": "scripted",
        "checkpoint": "scripted_standin_not_flux",
        "mean_inference_ms": 0.45,
        "simulator": "MolmoSpaces (MuJoCo)",
        "simulator_version": "0.2.9",
        "created_at": "2026-12-16T15:02:00Z",
        "accent": (54, 152, 118),
    },
    {
        "episode_id": "scripted_procthor_kitchen_pick_place_02",
        "scene": "procthor_kitchen_12",
        "task_set": "pick_and_place",
        "prompt": "put the red bowl onto the tray",
        "seed": 2,
        "success": False,
        "duration_s": 2.0,
        "steps": 30,
        "steps_per_prediction": 32,
        "policy": "scripted",
        "checkpoint": "scripted_standin_not_flux",
        "mean_inference_ms": 0.41,
        "simulator": "MolmoSpaces (MuJoCo)",
        "simulator_version": "0.2.9",
        "created_at": "2026-12-16T15:03:00Z",
        "accent": (156, 86, 168),
    },
    {
        "episode_id": "scripted_ithor_living_open_01",
        "scene": "ithor_living_room_04",
        "task_set": "open",
        "prompt": "open the side table drawer",
        "seed": 0,
        "success": False,
        "duration_s": 2.0,
        "steps": 30,
        "steps_per_prediction": 32,
        "policy": "scripted",
        "checkpoint": "scripted_standin_not_flux",
        "mean_inference_ms": 0.40,
        "simulator": "MolmoSpaces (MuJoCo)",
        "simulator_version": "0.2.9",
        "created_at": "2026-12-16T15:04:00Z",
        "accent": (98, 118, 178),
    },
)


def _fill_rect(
    buf: bytearray,
    width: int,
    height: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
) -> None:
    rx0 = max(0, min(width, x0))
    rx1 = max(0, min(width, x1))
    ry0 = max(0, min(height, y0))
    ry1 = max(0, min(height, y1))
    if rx0 >= rx1 or ry0 >= ry1:
        return
    row_bytes = bytes(color) * (rx1 - rx0)
    stride = width * 3
    for y in range(ry0, ry1):
        offset = y * stride + rx0 * 3
        buf[offset : offset + len(row_bytes)] = row_bytes


def _draw_text(
    buf: bytearray,
    width: int,
    height: int,
    x: int,
    y: int,
    text: str,
    color: tuple[int, int, int],
    scale: int = 2,
) -> None:
    cursor = x
    for ch in text.upper():
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        for row_idx, row in enumerate(glyph):
            for col_idx, bit in enumerate(row):
                if bit == "1":
                    _fill_rect(
                        buf,
                        width,
                        height,
                        cursor + col_idx * scale,
                        y + row_idx * scale,
                        cursor + (col_idx + 1) * scale,
                        y + (row_idx + 1) * scale,
                        color,
                    )
        cursor += 6 * scale


def _draw_arm(
    buf: bytearray,
    width: int,
    height: int,
    cx: int,
    cy: int,
    phase: float,
    arm_color: tuple[int, int, int],
    grip_color: tuple[int, int, int],
) -> None:
    # Base pedestal
    _fill_rect(buf, width, height, cx - 18, cy - 8, cx + 18, cy + 28, (90, 96, 108))
    # Two-link animated synthetic arm
    a1 = -1.2 + 0.45 * math.sin(phase)
    a2 = 0.7 + 0.55 * math.cos(phase * 1.2)
    l1 = max(24, height // 5)
    l2 = max(20, height // 6)
    j1x = int(cx + l1 * math.cos(a1))
    j1y = int(cy + l1 * math.sin(a1))
    j2x = int(j1x + l2 * math.cos(a1 + a2))
    j2y = int(j1y + l2 * math.sin(a1 + a2))

    for x0, y0, x1, y1, r in ((cx, cy, j1x, j1y, 5), (j1x, j1y, j2x, j2y, 4)):
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for s in range(0, steps + 1, 2):
            px = int(x0 + (x1 - x0) * s / steps)
            py = int(y0 + (y1 - y0) * s / steps)
            _fill_rect(buf, width, height, px - r, py - r, px + r, py + r, arm_color)

    # Gripper open/close indicator
    gap = int(4 + 7 * (0.5 + 0.5 * math.sin(phase * 2.0)))
    _fill_rect(buf, width, height, j2x - gap - 4, j2y - 3, j2x - gap, j2y + 11, grip_color)
    _fill_rect(buf, width, height, j2x + gap, j2y - 3, j2x + gap + 4, j2y + 11, grip_color)


def _render_exterior_frame(
    width: int,
    height: int,
    frame_idx: int,
    total_frames: int,
    ep: dict[str, Any],
) -> bytes:
    buf = bytearray(width * height * 3)
    accent = ep["accent"]
    bg = (28, 33, 42)
    table = (62, 68, 80)
    _fill_rect(buf, width, height, 0, 0, width, height, bg)
    # Top scripted placeholder ribbon
    _fill_rect(buf, width, height, 0, 0, width, 34, (160, 88, 22))
    _draw_text(buf, width, height, 12, 10, "SCRIPTED PLACEHOLDER - NOT FLUX", (255, 248, 235), scale=2)

    # Table surface and target block
    _fill_rect(buf, width, height, 40, height - 72, width - 40, height - 30, table)
    _fill_rect(buf, width, height, width - 160, height - 104, width - 110, height - 72, accent)

    phase = 2.0 * math.pi * frame_idx / max(total_frames, 1)
    _draw_arm(buf, width, height, width // 2 - 40, height - 86, phase, (220, 226, 236), accent)

    # Footer metadata text
    _draw_text(buf, width, height, 12, 46, f"EXTERIOR VIEW  {ep['scene']}", (196, 206, 220), scale=2)
    _draw_text(
        buf,
        width,
        height,
        12,
        height - 22,
        f"TASK: {ep['task_set']}  FRAME {frame_idx + 1}/{total_frames}",
        (165, 176, 192),
        scale=2,
    )
    return bytes(buf)


def _render_inputs_frame(
    width: int,
    height: int,
    frame_idx: int,
    total_frames: int,
    ep: dict[str, Any],
) -> bytes:
    """Render 3-panel DROID composite (wrist top, left + right exteriors bottom)."""
    buf = bytearray(width * height * 3)
    accent = ep["accent"]
    top_h = (height * 2) // 3
    half_w = width // 2
    phase = 2.0 * math.pi * frame_idx / max(total_frames, 1)

    # Top panel: wrist camera
    _fill_rect(buf, width, height, 0, 0, width, top_h, (34, 42, 52))
    _fill_rect(buf, width, height, 0, 0, width, 28, (160, 88, 22))
    _draw_text(buf, width, height, 10, 7, "WRIST CAMERA - SCRIPTED PLACEHOLDER", (255, 248, 235), scale=2)
    obj_x = int(width // 2 + 55 * math.sin(phase))
    obj_y = int(top_h // 2 + 25 * math.cos(phase))
    _fill_rect(buf, width, height, obj_x - 28, obj_y - 22, obj_x + 28, obj_y + 22, accent)

    # Divider lines
    _fill_rect(buf, width, height, 0, top_h - 2, width, top_h + 2, (12, 14, 18))

    # Bottom-left panel: exterior left
    _fill_rect(buf, width, height, 0, top_h + 2, half_w - 1, height, (26, 32, 42))
    _draw_text(buf, width, height, 8, top_h + 10, "EXTERIOR LEFT", (195, 208, 224), scale=2)
    _draw_arm(buf, width, height, half_w // 2, height - 36, phase, (212, 220, 232), accent)

    # Bottom-right panel: exterior right
    _fill_rect(buf, width, height, half_w + 1, top_h + 2, width, height, (30, 36, 46))
    _draw_text(buf, width, height, half_w + 10, top_h + 10, "EXTERIOR RIGHT", (195, 208, 224), scale=2)
    _draw_arm(buf, width, height, half_w + half_w // 2, height - 36, -phase, (212, 220, 232), accent)

    _fill_rect(buf, width, height, half_w - 1, top_h, half_w + 1, height, (12, 14, 18))
    return bytes(buf)


def _encode_mp4(
    ffmpeg_bin: str, out_path: Path, width: int, height: int, fps: int, frames: list[bytes]
) -> None:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "32",
        "-preset",
        "veryfast",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.run(cmd, input=b"".join(frames), capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {out_path}: {proc.stderr.decode('utf-8', 'replace')}")


def _encode_jpg(ffmpeg_bin: str, out_path: Path, width: int, height: int, frame: bytes) -> None:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-i",
        "pipe:0",
        "-frames:v",
        "1",
        "-q:v",
        "6",
        str(out_path),
    ]
    proc = subprocess.run(cmd, input=frame, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {out_path}: {proc.stderr.decode('utf-8', 'replace')}")


def generate_placeholders(out_dir: Path) -> list[Path]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg is required to generate placeholder MP4/JPG files")

    out_dir.mkdir(parents=True, exist_ok=True)
    fps = 15
    total_frames = 30
    ext_w, ext_h = 512, 288
    inp_w, inp_h = 512, 432  # exact 16:9 panels: 512x288 wrist top + two 256x144 exteriors bottom

    created: list[Path] = []
    for ep in PLACEHOLDER_EPISODES:
        ep_dir = out_dir / ep["episode_id"]
        if ep_dir.exists():
            shutil.rmtree(ep_dir)
        ep_dir.mkdir(parents=True, exist_ok=True)

        ext_frames = [_render_exterior_frame(ext_w, ext_h, i, total_frames, ep) for i in range(total_frames)]
        inp_frames = [_render_inputs_frame(inp_w, inp_h, i, total_frames, ep) for i in range(total_frames)]

        _encode_mp4(ffmpeg_bin, ep_dir / "video.mp4", ext_w, ext_h, fps, ext_frames)
        _encode_mp4(ffmpeg_bin, ep_dir / "inputs.mp4", inp_w, inp_h, fps, inp_frames)
        _encode_jpg(ffmpeg_bin, ep_dir / "poster.jpg", ext_w, ext_h, ext_frames[total_frames // 3])

        result = {k: v for k, v in ep.items() if k != "accent"}
        (ep_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        created.append(ep_dir)

    return created


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate small scripted placeholder episodes for local site testing."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_SAMPLE_DIR,
        help=f"Output folder for placeholder episodes (default: {DEFAULT_SAMPLE_DIR}).",
    )
    args = parser.parse_args(argv)

    dirs = generate_placeholders(args.output)
    total_bytes = sum(p.stat().st_size for d in dirs for p in d.rglob("*") if p.is_file())
    print(
        f"Generated {len(dirs)} scripted placeholder episode(s) in {args.output.resolve()} "
        f"({total_bytes / 1024.0:.1f} KB total)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
