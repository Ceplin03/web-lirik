from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import uvicorn

from lyric_studio.aligner import auto_align, format_lrc, format_srt
from lyric_studio.renderer import render_lyric_video


def cmd_sync(args: argparse.Namespace) -> None:
    def _cb(msg: str, pct: float) -> None:
        print(f"[{int(pct * 100):3d}%] {msg}")

    aligned = auto_align(
        audio_path=args.audio,
        lyrics_path=args.lyrics,
        engine=args.engine,
        api_key=args.gemini_key,
        gemini_model=args.gemini_model,
        whisper_model=args.whisper_model,
        language=args.language,
        progress_cb=_cb,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.audio).stem

    json_path = out_dir / f"{stem}_synced.json"
    lrc_path = out_dir / f"{stem}.lrc"
    srt_path = out_dir / f"{stem}.srt"

    json_path.write_text(json.dumps(aligned, indent=2, ensure_ascii=False), encoding="utf-8")
    lrc_path.write_text(format_lrc(aligned), encoding="utf-8")
    srt_path.write_text(format_srt(aligned), encoding="utf-8")

    print(f"\nSaved:\n  - {json_path}\n  - {lrc_path}\n  - {srt_path}")


def cmd_render(args: argparse.Namespace) -> None:
    audio_p = Path(args.audio)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.timings and Path(args.timings).exists():
        aligned = json.loads(Path(args.timings).read_text(encoding="utf-8"))
        print(f"Loaded timings from {args.timings} ({len(aligned)} lines)")
    else:
        if not args.lyrics:
            raise SystemExit("Either --lyrics or --timings JSON must be provided.")
        aligned = auto_align(
            audio_path=args.audio,
            lyrics_path=args.lyrics,
            engine=args.engine,
            api_key=args.gemini_key,
            gemini_model=args.gemini_model,
            whisper_model=args.whisper_model,
            language=args.language,
            progress_cb=lambda m, p: print(f"[{int(p * 100):3d}%] {m}"),
        )
        timings_out = out_dir / f"{audio_p.stem}_synced.json"
        timings_out.write_text(json.dumps(aligned, indent=2, ensure_ascii=False), encoding="utf-8")

    w, h = (int(x) for x in args.resolution.lower().split("x"))
    out_mp4 = Path(args.output) if args.output else out_dir / f"{audio_p.stem}_lyric_video_{h}p.mp4"
    title = args.title if args.title is not None else audio_p.stem.replace("_", " ").upper()

    render_lyric_video(
        audio_path=audio_p,
        aligned_lines=aligned,
        output_path=out_mp4,
        title=title,
        artist=args.artist or "",
        width=w,
        height=h,
        fps=args.fps,
        font_path=args.font,
        reference_image=args.reference,
        uppercase=not args.no_uppercase,
        show_title_card=not args.no_title_card,
        progress_cb=lambda m, p: print(f"[{int(p * 100):3d}%] {m}"),
    )
    print(f"\nVideo rendered successfully: {out_mp4}")


def cmd_studio(args: argparse.Namespace) -> None:
    print(f"Starting Lyric Sync Studio at http://{args.host}:{args.port}")
    uvicorn.run("lyric_studio.server:app", host=args.host, port=args.port, reload=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Lyric Sync & Reference Video Generator")
    sub = parser.add_subparsers(dest="command", required=True)

    # sync
    p_sync = sub.add_parser("sync", help="Auto-sync lyrics to audio and export JSON/LRC/SRT")
    p_sync.add_argument("--audio", required=True, help="Path to MP3/WAV audio")
    p_sync.add_argument("--lyrics", required=True, help="Path to lyrics .txt file")
    p_sync.add_argument("--engine", default="auto", choices=["auto", "hybrid", "gemini", "whisper"])
    p_sync.add_argument("--gemini-key", default=None, help="Google Gemini API key (or set GEMINI_API_KEY)")
    p_sync.add_argument("--gemini-model", default="gemini-3.5-flash")
    p_sync.add_argument("--whisper-model", default="base")
    p_sync.add_argument("--language", default="id")
    p_sync.add_argument("--output-dir", default="output")
    p_sync.set_defaults(func=cmd_sync)

    # render
    p_ren = sub.add_parser("render", help="Auto-sync (if needed) and render MP4 lyric video")
    p_ren.add_argument("--audio", required=True, help="Path to MP3/WAV audio")
    p_ren.add_argument("--lyrics", default=None, help="Path to lyrics .txt file")
    p_ren.add_argument("--timings", default=None, help="Optional pre-synced JSON file")
    p_ren.add_argument("--engine", default="auto", choices=["auto", "hybrid", "gemini", "whisper"])
    p_ren.add_argument("--gemini-key", default=None, help="Google Gemini API key")
    p_ren.add_argument("--gemini-model", default="gemini-3.5-flash")
    p_ren.add_argument("--whisper-model", default="base")
    p_ren.add_argument("--language", default="id")
    p_ren.add_argument("--title", default=None, help="Song title for intro card")
    p_ren.add_argument("--artist", default="", help="Artist subtitle for intro card")
    p_ren.add_argument("--resolution", default="1920x1080", help="Output WxH (e.g. 1920x1080 or 1280x720)")
    p_ren.add_argument("--fps", type=int, default=30)
    p_ren.add_argument("--font", default=None, help="Optional custom TTF font path")
    p_ren.add_argument("--reference", default=None, help="Optional reference background image")
    p_ren.add_argument("--no-uppercase", action="store_true")
    p_ren.add_argument("--no-title-card", action="store_true")
    p_ren.add_argument("--output-dir", default="output")
    p_ren.add_argument("--output", default=None, help="Exact output MP4 path")
    p_ren.set_defaults(func=cmd_render)

    # studio
    p_stu = sub.add_parser("studio", help="Launch interactive Web Preview & Tap-Sync Studio")
    p_stu.add_argument("--host", default="127.0.0.1")
    p_stu.add_argument("--port", type=int, default=8765)
    p_stu.set_defaults(func=cmd_studio)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
