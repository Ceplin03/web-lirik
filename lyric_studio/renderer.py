from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .audio_utils import get_audio_duration


ProgressCallback = Optional[Callable[[str, float], None]]

DEFAULT_FONT_PATH = Path(__file__).resolve().parent.parent / "fonts" / "edosz.ttf"
FALLBACK_FONT_PATH = Path(__file__).resolve().parent.parent / "fonts" / "RoadRage-Regular.ttf"
DEFAULT_REF_DIR = Path(__file__).resolve().parent.parent / "images-reference"


def resolve_font_path(font_path: Optional[str | Path] = None) -> Path:
    if font_path and Path(font_path).exists():
        return Path(font_path)
    if DEFAULT_FONT_PATH.exists():
        return DEFAULT_FONT_PATH
    if FALLBACK_FONT_PATH.exists():
        return FALLBACK_FONT_PATH
    raise FileNotFoundError("No brush font found in fonts/ directory.")


def find_default_reference_image() -> Optional[Path]:
    if not DEFAULT_REF_DIR.exists():
        return None
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
        files = sorted(DEFAULT_REF_DIR.glob(ext))
        if files:
            return files[0]
    return None


def build_reference_background(
    width: int = 1920,
    height: int = 1080,
    reference_image: Optional[str | Path] = None,
) -> np.ndarray:
    """Build a crisp 1080p/720p twilight sunset + mountain silhouette background matching reference."""
    ref_path = Path(reference_image) if reference_image else find_default_reference_image()

    # Default calibrated stops matching images-reference/Screenshot 2026-11-15 104913.png
    top_rgb = np.array([34.0, 25.0, 58.0])
    mid_rgb = np.array([86.0, 49.0, 96.0])
    low_rgb = np.array([194.0, 98.0, 88.0])
    ridge_frac: Optional[np.ndarray] = None

    if ref_path and ref_path.exists():
        ref_rgb = Image.open(ref_path).convert("RGB")
        rw, rh = ref_rgb.size
        ref_arr = np.asarray(ref_rgb, dtype=np.float32)

        # Sample clean sky colors away from centered title text
        top_rgb = np.median(ref_arr[int(rh * 0.02) : int(rh * 0.08), int(rw * 0.1) : int(rw * 0.9)], axis=(0, 1))
        mid_left = ref_arr[int(rh * 0.48) : int(rh * 0.56), int(rw * 0.05) : int(rw * 0.20)]
        mid_right = ref_arr[int(rh * 0.48) : int(rh * 0.56), int(rw * 0.80) : int(rw * 0.95)]
        mid_rgb = np.median(np.concatenate([mid_left.reshape(-1, 3), mid_right.reshape(-1, 3)], axis=0), axis=0)
        low_rgb = np.median(ref_arr[int(rh * 0.83) : int(rh * 0.89), int(rw * 0.15) : int(rw * 0.82)], axis=(0, 1))

        # Extract mountain ridge silhouette from bottom 18% (masking bottom-right timestamp badge)
        gray = np.mean(ref_arr, axis=2)
        y_start = int(rh * 0.82)
        ridge_y = []
        max_x = int(rw * 0.85)
        for rx in range(rw):
            if rx >= max_x:
                ridge_y.append(ridge_y[-1] if ridge_y else 0.93)
                continue
            col = gray[y_start:, rx]
            dark_idx = np.where(col < 26.0)[0]
            if len(dark_idx) > 0:
                ridge_y.append((y_start + int(dark_idx[0])) / float(rh))
            else:
                ridge_y.append(0.95)
        ridge_frac = np.interp(np.linspace(0, rw - 1, width), np.arange(rw), np.array(ridge_y))
        # Smooth tiny pixel steps slightly
        kernel = np.ones(7) / 7.0
        ridge_frac = np.convolve(np.pad(ridge_frac, (3, 3), mode="edge"), kernel, mode="valid")

    y = np.linspace(0.0, 1.0, height)[:, None]
    x = np.linspace(0.0, 1.0, width)[None, :]

    # Smooth 3-stop vertical gradient
    rgb = np.zeros((height, width, 3), dtype=np.float32)
    upper_mask = y < 0.52
    t_upper = np.clip(y / 0.52, 0.0, 1.0)
    t_lower = np.clip((y - 0.52) / 0.48, 0.0, 1.0)
    for c in range(3):
        upper_val = top_rgb[c] + (mid_rgb[c] - top_rgb[c]) * (t_upper ** 1.05)
        lower_val = mid_rgb[c] + (low_rgb[c] - mid_rgb[c]) * (t_lower ** 0.95)
        rgb[:, :, c] = np.where(upper_mask, upper_val, lower_val)

    # Warm radial sunset glow near lower-center horizon
    dist = np.sqrt(((x - 0.54) * 1.05) ** 2 + ((y - 0.86) * 1.25) ** 2)
    glow = np.clip(1.0 - dist, 0.0, 1.0) ** 1.85
    rgb[:, :, 0] += glow * 34.0
    rgb[:, :, 1] += glow * 20.0
    rgb[:, :, 2] += glow * 12.0

    # Gentle top-edge vignette
    vig = np.clip(1.0 - 0.22 * ((x - 0.5) * 2.0) ** 2 * (1.0 - y * 0.65), 0.72, 1.0)
    rgb *= vig[:, :, None]

    # Subtle dither to prevent H.264 gradient banding
    rng = np.random.default_rng(42)
    rgb += rng.uniform(-0.85, 0.85, size=rgb.shape).astype(np.float32)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    bg_img = Image.fromarray(rgb)

    # Draw crisp dark mountain silhouette at bottom
    if ridge_frac is None:
        # Procedural fallback silhouette
        xx = np.linspace(0, 1, width)
        ridge_frac = (
            0.93
            - 0.022 * np.sin(xx * 9.5 + 0.4)
            - 0.012 * np.sin(xx * 23.0 + 1.2)
            - 0.005 * np.cos(xx * 57.0)
        )

    poly = [(0, height)]
    for px in range(width):
        poly.append((px, int(round(ridge_frac[px] * height))))
    poly.append((width - 1, height))

    draw = ImageDraw.Draw(bg_img)
    draw.polygon(poly, fill=(7, 5, 9))

    return np.asarray(bg_img, dtype=np.uint8)


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> List[str]:
    words = text.split()
    if not words:
        return [""]
    lines: List[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        bbox = draw.textbbox((0, 0), cand, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _render_text_overlay(
    width: int,
    height: int,
    main_text: str,
    font_path: Path,
    font_size: int,
    sub_text: str = "",
    sub_font_size: int = 44,
    is_instrumental: bool = False,
    uppercase: bool = True,
) -> Tuple[Tuple[int, int, int, int], np.ndarray]:
    """Pre-render crisp white brush text with soft shadow, cropped to tight RGBA bounding box."""
    txt = main_text.upper() if uppercase else main_text
    sub = sub_text.upper() if (sub_text and uppercase) else sub_text

    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    sdraw = ImageDraw.Draw(shadow)

    max_w = int(width * 0.80)
    size = font_size
    font = ImageFont.truetype(str(font_path), size)
    wrapped = _wrap_text(draw, txt, font, max_w)
    # Shrink slightly if wrapping exceeds 2 lines
    while len(wrapped) > 2 and size > int(font_size * 0.58):
        size -= 4
        font = ImageFont.truetype(str(font_path), size)
        wrapped = _wrap_text(draw, txt, font, max_w)

    line_h = int(size * 1.18)
    total_h = len(wrapped) * line_h
    center_y = int(height * 0.45)

    if sub:
        center_y = int(height * 0.43)

    text_color = (235, 225, 245, 210) if is_instrumental else (255, 255, 255, 255)
    shadow_alpha = 135 if is_instrumental else 175
    shadow_off_x = max(3, width // 360)
    shadow_off_y = max(4, height // 220)

    start_y = center_y - total_h // 2 + line_h // 2
    for idx, line in enumerate(wrapped):
        ly = start_y + idx * line_h
        sdraw.text((width // 2 + shadow_off_x, ly + shadow_off_y), line, font=font, fill=(0, 0, 0, shadow_alpha), anchor="mm")
        draw.text((width // 2, ly), line, font=font, fill=text_color, anchor="mm")

    if sub:
        sub_font = ImageFont.truetype(str(font_path), sub_font_size)
        sub_y = start_y + len(wrapped) * line_h + int(sub_font_size * 0.45)
        sdraw.text((width // 2 + shadow_off_x, sub_y + shadow_off_y), sub, font=sub_font, fill=(0, 0, 0, 165), anchor="mm")
        draw.text((width // 2, sub_y), sub, font=sub_font, fill=(255, 255, 255, 245), anchor="mm")

    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=max(3, width // 320)))
    combined = Image.alpha_composite(shadow, canvas)

    bbox = combined.getbbox()
    if not bbox:
        return (0, 0, 1, 1), np.zeros((1, 1, 4), dtype=np.uint8)

    pad = 4
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(width, bbox[2] + pad)
    y1 = min(height, bbox[3] + pad)
    crop = combined.crop((x0, y0, x1, y1))
    return (x0, y0, x1, y1), np.asarray(crop, dtype=np.uint8)


def _compute_alpha(t: float, start: float, end: float, fade_in: float = 0.16, fade_out: float = 0.18) -> float:
    if t < start or t > end:
        return 0.0
    a = 1.0
    if t - start < fade_in and fade_in > 0:
        a = min(a, (t - start) / fade_in)
    if end - t < fade_out and fade_out > 0:
        a = min(a, (end - t) / fade_out)
    # Smoothstep
    a = max(0.0, min(1.0, a))
    return a * a * (3.0 - 2.0 * a)


def render_preview_frame(
    output_image: str | Path,
    text: str,
    sub_text: str = "",
    width: int = 1280,
    height: int = 720,
    font_path: Optional[str | Path] = None,
    reference_image: Optional[str | Path] = None,
    uppercase: bool = True,
) -> Path:
    """Render a single preview PNG frame matching the reference aesthetic."""
    fpath = resolve_font_path(font_path)
    bg = build_reference_background(width=width, height=height, reference_image=reference_image).copy()
    font_size = int(height * (0.115 if sub_text else 0.088))
    sub_size = int(height * 0.052)
    (x0, y0, x1, y1), overlay = _render_text_overlay(
        width, height, text, fpath, font_size, sub_text=sub_text, sub_font_size=sub_size, uppercase=uppercase
    )
    alpha = overlay[:, :, 3:4].astype(np.float32) / 255.0
    roi = bg[y0:y1, x0:x1].astype(np.float32)
    fg = overlay[:, :, :3].astype(np.float32)
    bg[y0:y1, x0:x1] = np.clip(fg * alpha + roi * (1.0 - alpha), 0, 255).astype(np.uint8)
    out = Path(output_image)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(bg).save(out)
    return out


def render_lyric_video(
    audio_path: str | Path,
    aligned_lines: List[dict],
    output_path: str | Path,
    title: str = "",
    artist: str = "",
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    font_path: Optional[str | Path] = None,
    reference_image: Optional[str | Path] = None,
    uppercase: bool = True,
    show_title_card: bool = True,
    progress_cb: ProgressCallback = None,
) -> Path:
    """Render full HD MP4 lyric video matching reference background & brush typography."""
    if progress_cb:
        progress_cb("Preparing background & typography...", 0.05)

    audio_p = Path(audio_path)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    duration = get_audio_duration(audio_p)
    fpath = resolve_font_path(font_path)
    bg = build_reference_background(width=width, height=height, reference_image=reference_image)

    events: List[dict] = []

    # Optional Title Card during intro silence
    if show_title_card and title.strip():
        first_lyric_start = min((float(x["start"]) for x in aligned_lines), default=4.0)
        if first_lyric_start >= 2.2:
            t_start = 0.45
            t_end = max(t_start + 1.5, first_lyric_start - 0.45)
            bbox, rgba = _render_text_overlay(
                width,
                height,
                title.strip(),
                fpath,
                font_size=int(height * 0.135),
                sub_text=artist.strip(),
                sub_font_size=int(height * 0.058),
                uppercase=uppercase,
            )
            events.append(
                {
                    "start": t_start,
                    "end": t_end,
                    "fade_in": 0.45,
                    "fade_out": 0.45,
                    "bbox": bbox,
                    "fg": rgba[:, :, :3].astype(np.float32),
                    "alpha": rgba[:, :, 3:4].astype(np.float32) / 255.0,
                }
            )

    lyric_font_size = int(height * 0.082)
    inst_font_size = int(height * 0.056)
    for ln in aligned_lines:
        is_inst = bool(ln.get("is_instrumental"))
        bbox, rgba = _render_text_overlay(
            width,
            height,
            str(ln["text"]),
            fpath,
            font_size=inst_font_size if is_inst else lyric_font_size,
            is_instrumental=is_inst,
            uppercase=uppercase,
        )
        events.append(
            {
                "start": float(ln["start"]),
                "end": float(ln["end"]),
                "fade_in": 0.35 if is_inst else 0.14,
                "fade_out": 0.35 if is_inst else 0.16,
                "bbox": bbox,
                "fg": rgba[:, :, :3].astype(np.float32),
                "alpha": rgba[:, :, 3:4].astype(np.float32) / 255.0,
            }
        )

    events.sort(key=lambda e: e["start"])

    total_frames = int(np.ceil(duration * fps))
    if progress_cb:
        progress_cb(f"Encoding {total_frames} frames ({width}x{height} @ {fps}fps)...", 0.15)

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-v",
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
        "-i",
        str(audio_p),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_p),
    ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    frame = bg.copy()
    dirty_boxes: List[Tuple[int, int, int, int]] = []
    ev_ptr = 0
    n_ev = len(events)

    try:
        for f_idx in range(total_frames):
            t = f_idx / float(fps)

            # Restore dirty regions from previous frame
            for x0, y0, x1, y1 in dirty_boxes:
                frame[y0:y1, x0:x1] = bg[y0:y1, x0:x1]
            dirty_boxes.clear()

            while ev_ptr < n_ev and events[ev_ptr]["end"] < t:
                ev_ptr += 1

            # Check active events starting around ev_ptr
            k = ev_ptr
            while k < n_ev and events[k]["start"] <= t:
                ev = events[k]
                a = _compute_alpha(t, ev["start"], ev["end"], ev["fade_in"], ev["fade_out"])
                if a > 0.005:
                    x0, y0, x1, y1 = ev["bbox"]
                    alpha_eff = ev["alpha"] * a
                    roi = frame[y0:y1, x0:x1].astype(np.float32)
                    blended = ev["fg"] * alpha_eff + roi * (1.0 - alpha_eff)
                    frame[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
                    dirty_boxes.append((x0, y0, x1, y1))
                k += 1

            proc.stdin.write(frame.tobytes())

            if progress_cb and f_idx % (fps * 3) == 0:
                pct = 0.15 + 0.82 * (f_idx / max(1, total_frames))
                progress_cb(f"Rendering video... {int(100 * f_idx / max(1, total_frames))}%", pct)

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with status {ret}")
    except Exception:
        proc.kill()
        raise

    if progress_cb:
        progress_cb("Video render complete!", 1.0)
    return out_p
