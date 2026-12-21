# Lyric Sync Studio

Automated lyric-to-music synchronization and reference-styled lyric video generator.

![Lyric Sync Studio Preview](docs/screenshots/preview.png)

## Features
- **3 Alignment Engines**:
  - `hybrid` (recommended with Gemini API key): Combines **Google Gemini Audio** (`gemini-3.5-flash` / `gemini-3.5-flash-lite` / `gemini-3.8-flash`) structural understanding with **Whisper Phonetic DP** + **Vocal-Band Onset Snapping** (`250Hz–3500Hz`).
  - `gemini`: Uses Google Gemini Audio API + Vocal-Band Onset Snapping.
  - `whisper`: 100% offline local alignment using `faster-whisper` + phonetic Line-Window DP + Vocal-Band Onset Snapping.
- **Reference Visual Fidelity (`images-reference`)**:
  - Automatically extracts the twilight sunset gradient & dark mountain ridge silhouette from `images-reference/`.
  - Uses **Edo SZ** (`fonts/edosz.ttf`) distressed dry-brush white typography with soft drop shadow and smooth fade transitions, plus an intro Title Card.
- **Interactive Web Studio (`studio`)**:
  - Live 60fps Canvas video preview synced to the audio waveform.
  - Click-to-seek waveform, per-line `±50ms` nudge, global offset, and **Tap-Sync (`Spacebar`)** for 100% manual precision when needed.
  - One-click export to **1080p / 720p MP4**, `.lrc`, `.srt`, and `.json`.

## Quick Start

### 1. Launch Interactive Web Studio (Recommended)
```powershell
python main.py studio
```
Open **http://127.0.0.1:8765** in your browser. `Beli_Gengsi.mp3`, `Lirik_Beli_Gengsi.txt`, and the reference image are pre-loaded automatically.

### 2. Automated CLI Sync & Render
Using Google Gemini API key (Hybrid mode):
```powershell
$env:GEMINI_API_KEY="your_api_key_here"
python main.py render --audio "assets/Beli_Gengsi/Beli_Gengsi.mp3" --lyrics "assets/Beli_Gengsi/Lirik_Beli_Gengsi.txt" --engine hybrid --title "BELI GENGSI"
```

Using 100% offline local mode:
```powershell
python main.py render --audio "assets/Beli_Gengsi/Beli_Gengsi.mp3" --lyrics "assets/Beli_Gengsi/Lirik_Beli_Gengsi.txt" --engine whisper --title "BELI GENGSI"
```

Sync subtitles only (`.json`, `.lrc`, `.srt`):
```powershell
python main.py sync --audio "assets/Beli_Gengsi/Beli_Gengsi.mp3" --lyrics "assets/Beli_Gengsi/Lirik_Beli_Gengsi.txt" --engine auto
```
