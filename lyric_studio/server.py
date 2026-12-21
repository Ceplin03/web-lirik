from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .aligner import auto_align, format_lrc, format_srt
from .audio_utils import compute_waveform_peaks, get_audio_duration
from .lyrics_parser import parse_lyrics_text
from .renderer import find_default_reference_image, render_lyric_video, resolve_font_path


ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
OUTPUT_DIR = ROOT_DIR / "output"
UPLOAD_DIR = ROOT_DIR / "uploads"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Lyric Sync Studio", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS: Dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


class SyncRequest(BaseModel):
    audio_path: str
    lyrics_text: str
    engine: str = "auto"
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-3.5-flash"
    whisper_model: str = "base"
    language: str = "id"


class RenderRequest(BaseModel):
    audio_path: str
    lines: List[dict]
    title: str = "BELI GENGSI"
    artist: str = ""
    width: int = 1920
    height: int = 1080
    fps: int = 30
    uppercase: bool = True
    show_title_card: bool = True
    reference_image: Optional[str] = None
    output_name: Optional[str] = None


class ExportTextRequest(BaseModel):
    lines: List[dict]
    fmt: str = "lrc"


def _set_job(job_id: str, **updates) -> None:
    with JOBS_LOCK:
        if job_id not in JOBS:
            JOBS[job_id] = {}
        JOBS[job_id].update(updates)


def _discover_default_assets() -> dict:
    assets_dir = ROOT_DIR / "assets"
    audio_file = None
    lyrics_file = None

    if assets_dir.exists():
        mp3s = sorted(assets_dir.rglob("*.mp3")) + sorted(assets_dir.rglob("*.wav"))
        txts = sorted(assets_dir.rglob("*.txt"))
        if mp3s:
            audio_file = mp3s[0]
        if txts:
            lyrics_file = txts[0]

    ref_img = find_default_reference_image()
    font_file = resolve_font_path()

    lyrics_text = lyrics_file.read_text(encoding="utf-8") if lyrics_file and lyrics_file.exists() else ""
    title_guess = audio_file.stem.replace("_", " ") if audio_file else "UNTITLED"

    # Check if an existing synced json exists in output/
    cached_lines = None
    if audio_file:
        cache_json = OUTPUT_DIR / f"{audio_file.stem}_synced.json"
        if cache_json.exists():
            try:
                cached_lines = json.loads(cache_json.read_text(encoding="utf-8"))
            except Exception:
                cached_lines = None

    return {
        "audio_path": str(audio_file) if audio_file else "",
        "audio_name": audio_file.name if audio_file else "",
        "lyrics_path": str(lyrics_file) if lyrics_file else "",
        "lyrics_text": lyrics_text,
        "title_guess": title_guess,
        "reference_image": str(ref_img) if ref_img else "",
        "font_name": font_file.name,
        "has_env_gemini_key": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
        "cached_lines": cached_lines,
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/defaults")
def get_defaults() -> dict:
    return _discover_default_assets()


@app.get("/api/font")
def get_font() -> FileResponse:
    return FileResponse(resolve_font_path(), media_type="font/ttf")


@app.get("/api/reference-image")
def get_reference_image(path: Optional[str] = None) -> FileResponse:
    target = Path(path) if path else find_default_reference_image()
    if not target or not target.exists():
        raise HTTPException(status_code=404, detail="Reference image not found")
    return FileResponse(target)


@app.get("/api/audio")
def stream_audio(path: str) -> FileResponse:
    p = Path(path)
    if not p.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(p)


@app.get("/api/waveform")
def waveform(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")
    return compute_waveform_peaks(p, num_bins=1200)


@app.post("/api/upload")
async def upload_files(
    audio: Optional[UploadFile] = File(None),
    lyrics: Optional[UploadFile] = File(None),
    lyrics_text: Optional[str] = Form(None),
    reference_image: Optional[UploadFile] = File(None),
) -> dict:
    res = {}
    if audio is not None and audio.filename:
        safe_name = Path(audio.filename).name
        dest = UPLOAD_DIR / safe_name
        dest.write_bytes(await audio.read())
        res["audio_path"] = str(dest)
        res["audio_name"] = safe_name
        res["title_guess"] = Path(safe_name).stem.replace("_", " ").replace("-", " ")

    raw_lyrics = None
    if lyrics is not None and lyrics.filename:
        raw_lyrics = (await lyrics.read()).decode("utf-8", errors="replace")
    elif lyrics_text is not None and lyrics_text.strip():
        raw_lyrics = lyrics_text

    if raw_lyrics is not None:
        res["lyrics_text"] = raw_lyrics
        res["lines"] = [ln.to_dict() for ln in parse_lyrics_text(raw_lyrics)]

    if reference_image is not None and reference_image.filename:
        safe_ref = Path(reference_image.filename).name
        dest = UPLOAD_DIR / safe_ref
        dest.write_bytes(await reference_image.read())
        res["reference_image"] = str(dest)
    return res


@app.post("/api/parse-lyrics")
def parse_lyrics_endpoint(payload: dict) -> dict:
    raw = str(payload.get("lyrics_text", ""))
    lines = [ln.to_dict() for ln in parse_lyrics_text(raw)]
    return {"lines": lines}


@app.post("/api/sync")
def start_sync(req: SyncRequest) -> dict:
    audio_p = Path(req.audio_path)
    if not audio_p.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")

    job_id = str(uuid.uuid4())[:8]
    _set_job(job_id, status="running", progress=0.02, message="Starting alignment...", result=None, error=None)

    def _worker():
        try:
            tmp_lyrics = UPLOAD_DIR / f"_tmp_{job_id}.txt"
            tmp_lyrics.write_text(req.lyrics_text, encoding="utf-8")

            def _cb(msg: str, pct: float):
                _set_job(job_id, message=msg, progress=round(pct, 3))

            aligned = auto_align(
                audio_p,
                tmp_lyrics,
                engine=req.engine,
                api_key=req.gemini_api_key,
                gemini_model=req.gemini_model,
                whisper_model=req.whisper_model,
                language=req.language,
                progress_cb=_cb,
            )
            tmp_lyrics.unlink(missing_ok=True)
            cache_json = OUTPUT_DIR / f"{audio_p.stem}_synced.json"
            cache_json.write_text(json.dumps(aligned, indent=2, ensure_ascii=False), encoding="utf-8")
            _set_job(job_id, status="done", progress=1.0, message="Sync complete", result={"lines": aligned})
        except Exception as exc:
            _set_job(job_id, status="error", message=str(exc), error=str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/render")
def start_render(req: RenderRequest) -> dict:
    audio_p = Path(req.audio_path)
    if not audio_p.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")

    job_id = str(uuid.uuid4())[:8]
    out_name = req.output_name or f"{audio_p.stem}_lyric_video_{req.height}p.mp4"
    out_path = OUTPUT_DIR / out_name
    _set_job(job_id, status="running", progress=0.02, message="Preparing video render...", result=None, error=None)

    def _worker():
        try:
            def _cb(msg: str, pct: float):
                _set_job(job_id, message=msg, progress=round(pct, 3))

            render_lyric_video(
                audio_path=audio_p,
                aligned_lines=req.lines,
                output_path=out_path,
                title=req.title,
                artist=req.artist,
                width=req.width,
                height=req.height,
                fps=req.fps,
                reference_image=req.reference_image,
                uppercase=req.uppercase,
                show_title_card=req.show_title_card,
                progress_cb=_cb,
            )
            _set_job(
                job_id,
                status="done",
                progress=1.0,
                message="Render complete!",
                result={"output_path": str(out_path), "filename": out_path.name},
            )
        except Exception as exc:
            _set_job(job_id, status="error", message=str(exc), error=str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/download/{filename}")
def download_output(filename: str) -> FileResponse:
    target = OUTPUT_DIR / Path(filename).name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Rendered file not found")
    return FileResponse(target, filename=target.name)


@app.post("/api/export-subtitles")
def export_subtitles(req: ExportTextRequest) -> JSONResponse:
    if req.fmt == "srt":
        content = format_srt(req.lines)
    elif req.fmt == "json":
        content = json.dumps(req.lines, indent=2, ensure_ascii=False)
    else:
        content = format_lrc(req.lines)
    return JSONResponse({"content": content})


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
