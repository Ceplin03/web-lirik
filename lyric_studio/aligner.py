from __future__ import annotations

import json
import os
import re
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from .audio_utils import get_audio_duration, snap_timings_to_vocal_onsets
from .lyrics_parser import LyricLine, normalize_word, parse_lyrics_file, tokenize_words


ProgressCallback = Optional[Callable[[str, float], None]]


def _emit(cb: ProgressCallback, msg: str, pct: float) -> None:
    if cb:
        cb(msg, pct)


def _phonetic_norm(text: str) -> str:
    """Normalize Indonesian/English lyric text to phonetic skeleton for alignment."""
    s = text.lower()
    s = re.sub(r"[^a-z0-9\s]", "", s)
    # Common phonetic equivalences in Whisper Indonesian/English singing
    s = s.replace("kh", "k").replace("sy", "s").replace("ny", "n").replace("ng", "n")
    s = s.replace("au", "o").replace("ai", "e").replace("ph", "f")
    s = s.replace("v", "f").replace("p", "f").replace("z", "s").replace("c", "k").replace("q", "k")
    s = s.replace("y", "i").replace("w", "u")
    # Collapse repeated letters (e.g. nappas -> napas)
    s = re.sub(r"(.)\1+", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _filter_hallucinations(asr_words: List[Tuple[str, float, float]]) -> List[Tuple[str, float, float]]:
    """Remove Whisper decoding loops like 'tunggu tunggu tunggu tunggu' during solos."""
    if not asr_words:
        return []
    cleaned: List[Tuple[str, float, float]] = []
    run_word = ""
    run_items: List[Tuple[str, float, float]] = []

    def _flush():
        if len(run_items) < 4:
            cleaned.extend(run_items)

    for item in asr_words:
        w = item[0]
        if w == run_word:
            run_items.append(item)
        else:
            _flush()
            run_word = w
            run_items = [item]
    _flush()
    return cleaned


def _align_lines_dp(
    lines: List[LyricLine],
    asr_words: List[Tuple[str, float, float]],
    duration: float,
) -> dict[int, dict]:
    """Align each lyric line to a monotonic span of ASR words using Line-Window DP."""
    sung_lines = [ln for ln in lines if not ln.is_instrumental]
    n_lines = len(sung_lines)
    n_words = len(asr_words)
    if n_lines == 0:
        return {}
    if n_words == 0:
        step = duration / n_lines
        return {
            ln.index: {
                "index": ln.index,
                "text": ln.text,
                "section": ln.section,
                "is_instrumental": False,
                "start": round(i * step, 3),
                "end": round((i + 0.9) * step, 3),
                "confidence": 0.2,
                "words": [],
            }
            for i, ln in enumerate(sung_lines)
        }

    # Precompute phonetic strings for ASR words and cumulative char lengths
    asr_phon = [_phonetic_norm(w[0]).replace(" ", "") for w in asr_words]
    asr_cum_len = [0]
    for pw in asr_phon:
        asr_cum_len.append(asr_cum_len[-1] + len(pw))

    line_phon = [_phonetic_norm(ln.text).replace(" ", "") for ln in sung_lines]
    line_char_lens = [max(1, len(p)) for p in line_phon]

    # DP[i][j] = best score aligning sung_lines[0..i-1] ending at or before asr_words[j]
    # Also track choice: (prev_j, k_start, matched_sim) where k_start == -1 means line i was skipped
    skip_penalty = -0.35
    dp = [[-1e9] * (n_words + 1) for _ in range(n_lines + 1)]
    back: List[List[Tuple[int, int, float]]] = [[(-1, -1, 0.0)] * (n_words + 1) for _ in range(n_lines + 1)]

    for j in range(n_words + 1):
        dp[0][j] = 0.0

    for i in range(1, n_lines + 1):
        lp = line_phon[i - 1]
        target_len = line_char_lens[i - 1]
        min_chars = max(3, int(target_len * 0.55))
        max_chars = max(8, int(target_len * 1.55))

        # Option A: skip line i (at same j)
        for j in range(n_words + 1):
            dp[i][j] = dp[i - 1][j] + skip_penalty
            back[i][j] = (j, -1, 0.0)

        # Option B: match line i to ASR word span [k .. j)
        for j in range(1, n_words + 1):
            # Find candidate k where cumulative chars in [k..j) is within [min_chars, max_chars]
            k = j - 1
            while k >= 0:
                span_chars = asr_cum_len[j] - asr_cum_len[k]
                if span_chars > max_chars and (j - k) > 2:
                    break
                if span_chars >= min_chars or (j - k) >= 2:
                    # Quick duration sanity: a single line shouldn't span > 10s
                    span_dur = asr_words[j - 1][2] - asr_words[k][1]
                    if 0.35 <= span_dur <= 9.5:
                        cand_str = "".join(asr_phon[k:j])
                        sim = SequenceMatcher(None, lp, cand_str, autojunk=False).ratio()
                        if sim >= 0.53:
                            score = dp[i - 1][k] + (sim * 2.6 - 0.65)
                            if score > dp[i][j]:
                                dp[i][j] = score
                                back[i][j] = (k, k, sim)
                k -= 1

        # Lightly penalize skipping ASR words horizontally to stay locally anchored
        for j in range(1, n_words + 1):
            if dp[i][j - 1] - 0.025 > dp[i][j]:
                dp[i][j] = dp[i][j - 1] - 0.025
                back[i][j] = (j - 1, -2, 0.0)  # -2 = carry-over from j-1

    # Backtrack from best final state
    best_j = max(range(n_words + 1), key=lambda j: dp[n_lines][j])
    matched_spans: List[Optional[Tuple[int, int, float]]] = [None] * n_lines
    i, j = n_lines, best_j
    while i > 0:
        prev_j, k_start, sim = back[i][j]
        if k_start == -2:
            j = prev_j
            continue
        if k_start >= 0:
            matched_spans[i - 1] = (k_start, j, sim)
        i -= 1
        j = prev_j

    # Build raw timings from matched spans
    raw_timings: List[Optional[Tuple[float, float, float]]] = [None] * n_lines
    for idx_l, span in enumerate(matched_spans):
        if span is not None:
            k0, j1, sim = span
            raw_timings[idx_l] = (asr_words[k0][1], asr_words[j1 - 1][2], sim)

    # Interpolate any unmatched lines proportionally by character count across surrounding gaps
    anchored = [i for i, v in enumerate(raw_timings) if v is not None]
    if not anchored:
        step = duration / n_lines
        for i in range(n_lines):
            raw_timings[i] = (i * step, (i + 0.9) * step, 0.2)
    else:
        first_i = anchored[0]
        if first_i > 0:
            t_anchor = raw_timings[first_i][0]
            weights = [line_char_lens[k] for k in range(first_i)]
            est_span = min(t_anchor, sum(weights) * 0.075)
            t0 = max(0.0, t_anchor - est_span)
            tot_w = sum(weights)
            cur = t0
            for k in range(first_i):
                d = est_span * (weights[k] / tot_w)
                raw_timings[k] = (cur, cur + d * 0.92, 0.3)
                cur += d

        for a_pos in range(len(anchored) - 1):
            i1 = anchored[a_pos]
            i2 = anchored[a_pos + 1]
            if i2 - i1 <= 1:
                continue
            t_s = raw_timings[i1][1] + 0.05
            t_e = max(t_s + 0.5 * (i2 - i1 - 1), raw_timings[i2][0] - 0.05)
            gap = t_e - t_s
            weights = [line_char_lens[k] for k in range(i1 + 1, i2)]
            tot_w = sum(weights)
            cur = t_s
            for offset, wlen in enumerate(weights):
                d = gap * (wlen / tot_w)
                raw_timings[i1 + 1 + offset] = (cur, cur + d * 0.92, 0.4)
                cur += d

        last_i = anchored[-1]
        if last_i < n_lines - 1:
            t_last = raw_timings[last_i][1] + 0.05
            weights = [line_char_lens[k] for k in range(last_i + 1, n_lines)]
            est_span = min(max(1.0, duration - t_last), sum(weights) * 0.08)
            tot_w = sum(weights)
            cur = t_last
            for offset, wlen in enumerate(weights):
                d = est_span * (wlen / tot_w)
                raw_timings[last_i + 1 + offset] = (cur, cur + d * 0.92, 0.3)
                cur += d

    line_map: dict[int, dict] = {}
    for idx_l, ln in enumerate(sung_lines):
        s_t, e_t, conf = raw_timings[idx_l] or (0.0, 1.0, 0.2)
        toks = tokenize_words(ln.text)
        words_out = []
        if toks:
            weights = [max(1, len(t)) for t in toks]
            tot = sum(weights)
            cur = s_t
            span_d = max(0.3, e_t - s_t)
            for t, wl in zip(toks, weights):
                wd = span_d * (wl / tot)
                words_out.append({"word": t, "start": round(cur, 3), "end": round(cur + wd * 0.92, 3)})
                cur += wd
        line_map[ln.index] = {
            "index": ln.index,
            "text": ln.text,
            "section": ln.section,
            "is_instrumental": False,
            "start": round(s_t, 3),
            "end": round(max(s_t + 0.5, e_t), 3),
            "confidence": round(min(1.0, conf * 1.15), 3),
            "words": words_out,
        }
    return line_map


def _load_whisper_model(model_size: str):
    from faster_whisper import WhisperModel

    try:
        return WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
            local_files_only=True,
        )
    except Exception:
        return WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
            local_files_only=False,
        )


def align_with_whisper_dtw(
    audio_path: str | Path,
    lines: List[LyricLine],
    model_size: str = "base",
    language: str = "id",
    snap_onsets: bool = True,
    progress_cb: ProgressCallback = None,
) -> List[dict]:
    """Align known lyrics to audio using faster-whisper word timestamps + phonetic char alignment."""
    duration = get_audio_duration(audio_path)
    _emit(progress_cb, f"Loading Whisper ({model_size})...", 0.1)
    model = _load_whisper_model(model_size)

    _emit(progress_cb, "Analyzing vocal timestamps across full song...", 0.25)
    segments, _ = model.transcribe(
        str(audio_path),
        language=language,
        word_timestamps=True,
        vad_filter=False,
        beam_size=1,
        condition_on_previous_text=False,
        no_speech_threshold=1.0,
        log_prob_threshold=None,
        compression_ratio_threshold=None,
    )

    asr_words: List[Tuple[str, float, float]] = []
    for seg in segments:
        if getattr(seg, "words", None):
            for w in seg.words:
                nw = normalize_word(w.word)
                if nw:
                    asr_words.append((nw, float(w.start), float(w.end)))
        else:
            toks = [normalize_word(t) for t in tokenize_words(seg.text)]
            toks = [t for t in toks if t]
            if toks:
                dt = (float(seg.end) - float(seg.start)) / len(toks)
                for idx_t, t in enumerate(toks):
                    asr_words.append((t, float(seg.start) + idx_t * dt, float(seg.start) + (idx_t + 1) * dt))

    asr_words = _filter_hallucinations(asr_words)

    _emit(progress_cb, "Aligning exact lyric sequence...", 0.65)
    line_map = _align_lines_dp(lines, asr_words, duration)

    # Reconstruct full list including instrumental breaks placed inside gaps
    result: List[dict] = []
    for i, ln in enumerate(lines):
        if ln.is_instrumental:
            prev_end = result[-1]["end"] if result else 0.0
            next_start = duration
            for nxt in lines[i + 1 :]:
                if nxt.index in line_map:
                    next_start = line_map[nxt.index]["start"]
                    break
            gap = next_start - prev_end
            start_t = round(prev_end + min(0.8, gap * 0.15), 3)
            end_t = round(max(start_t + 1.0, next_start - min(0.8, gap * 0.15)), 3)
            result.append(
                {
                    "index": ln.index,
                    "text": ln.text,
                    "section": ln.section,
                    "is_instrumental": True,
                    "start": start_t,
                    "end": end_t,
                    "confidence": 0.9,
                    "words": [],
                }
            )
        elif ln.index in line_map:
            result.append(line_map[ln.index])

    result = _sanitize_timings(result, duration)
    if snap_onsets:
        _emit(progress_cb, "Snapping timestamps to vocal onsets...", 0.85)
        result = snap_timings_to_vocal_onsets(result, audio_path)
        result = _sanitize_timings(result, duration)

    _emit(progress_cb, "Alignment complete", 1.0)
    return result


def align_with_gemini(
    audio_path: str | Path,
    lines: List[LyricLine],
    api_key: Optional[str] = None,
    model_name: str = "gemini-3.5-flash",
    snap_onsets: bool = True,
    progress_cb: ProgressCallback = None,
) -> List[dict]:
    """Align lyrics directly with Google Gemini Audio Understanding API."""
    from google import genai
    from google.genai import types

    key = (api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not key:
        raise ValueError("Gemini API key is required for Gemini alignment.")

    duration = get_audio_duration(audio_path)
    client = genai.Client(api_key=key)

    _emit(progress_cb, "Uploading audio to Google Gemini...", 0.15)
    uploaded = client.files.upload(file=str(audio_path))
    try:
        for _ in range(45):
            state_name = getattr(getattr(uploaded, "state", None), "name", "ACTIVE")
            if state_name == "ACTIVE":
                break
            if state_name == "FAILED":
                raise RuntimeError("Gemini failed to process the uploaded audio file.")
            time.sleep(1.5)
            uploaded = client.files.get(name=uploaded.name)

        _emit(progress_cb, f"Gemini ({model_name}) listening & syncing lyrics...", 0.45)

        numbered_lines = [
            {
                "index": ln.index,
                "section": ln.section,
                "is_instrumental": ln.is_instrumental,
                "text": ln.text,
            }
            for ln in lines
        ]

        prompt = f"""You are a precision audio-to-lyric forced aligner.
Listen carefully to the attached audio song (total duration: {duration:.2f} seconds).
Below is the EXACT ordered list of lyric lines (and instrumental break markers) for this song.

Your task:
1. For EVERY single item (index 0 through {len(lines) - 1}), determine the EXACT timestamp in seconds (with 0.01s precision, e.g., 14.32) when the vocalist begins singing that line (`start`) and finishes singing that line (`end`).
2. Pay close attention to:
   - Musical intro before the first lyric starts.
   - Exact breath/pause gaps between verses, pre-choruses, and choruses.
   - Instrumental solos (marked `is_instrumental: true`), placing their `start` and `end` across the instrumental break.
   - Outro fade-out timing up to {duration:.2f}s.
3. Timestamps MUST be strictly non-decreasing (`start < end`, and `line[i].start >= line[i-1].end - 0.15`), and within `0.0` to `{duration:.2f}`.
4. Return ONLY valid JSON matching:
{{
  "title_guess": "string",
  "lines": [
    {{"index": 0, "start": 12.45, "end": 16.20}}
  ]
}}

Exact lines to align:
{json.dumps(numbered_lines, ensure_ascii=False, indent=2)}
"""

        resp = client.models.generate_content(
            model=model_name,
            contents=[uploaded, prompt],
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )

        raw_json = resp.text or "{}"
        raw_json = re.sub(r"^```json\s*|\s*```$", "", raw_json.strip(), flags=re.IGNORECASE)
        parsed = json.loads(raw_json)
        items_by_idx = {int(item["index"]): item for item in parsed.get("lines", []) if "index" in item}

        result: List[dict] = []
        for ln in lines:
            matched = items_by_idx.get(ln.index)
            start_t = float(matched["start"]) if matched else 0.0
            end_t = float(matched["end"]) if matched else start_t + 2.0
            words_list = []
            if not ln.is_instrumental:
                toks = tokenize_words(ln.text)
                if toks:
                    weights = [max(1, len(t)) for t in toks]
                    tot = sum(weights)
                    cur = start_t
                    span = max(0.3, end_t - start_t)
                    for t, wlen in zip(toks, weights):
                        wd = span * (wlen / tot)
                        words_list.append({"word": t, "start": round(cur, 3), "end": round(cur + wd * 0.92, 3)})
                        cur += wd

            result.append(
                {
                    "index": ln.index,
                    "text": ln.text,
                    "section": ln.section,
                    "is_instrumental": ln.is_instrumental,
                    "start": round(start_t, 3),
                    "end": round(end_t, 3),
                    "confidence": 0.85 if matched else 0.2,
                    "words": words_list,
                }
            )

        result = _sanitize_timings(result, duration)
        if snap_onsets:
            _emit(progress_cb, "Snapping Gemini timestamps to vocal onsets...", 0.85)
            result = snap_timings_to_vocal_onsets(result, audio_path)
            result = _sanitize_timings(result, duration)

        _emit(progress_cb, "Gemini alignment complete", 1.0)
        return result
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass


def align_hybrid(
    audio_path: str | Path,
    lines: List[LyricLine],
    api_key: Optional[str] = None,
    gemini_model: str = "gemini-3.5-flash",
    whisper_model: str = "base",
    language: str = "id",
    progress_cb: ProgressCallback = None,
) -> List[dict]:
    """Combine Gemini structural audio alignment with Whisper phonetic alignment + vocal onset snapping."""
    duration = get_audio_duration(audio_path)

    _emit(progress_cb, "Step 1/3: Running Gemini Audio alignment...", 0.1)
    gem_lines = align_with_gemini(
        audio_path,
        lines,
        api_key=api_key,
        model_name=gemini_model,
        snap_onsets=False,
    )

    _emit(progress_cb, "Step 2/3: Running Whisper phonetic alignment...", 0.5)
    wh_lines = align_with_whisper_dtw(
        audio_path,
        lines,
        model_size=whisper_model,
        language=language,
        snap_onsets=False,
    )

    _emit(progress_cb, "Step 3/3: Fusing acoustic + semantic timings...", 0.82)
    fused: List[dict] = []
    for g, w in zip(gem_lines, wh_lines):
        if g["is_instrumental"]:
            fused.append(g)
            continue

        w_conf = float(w.get("confidence", 0.0))
        diff_start = abs(float(w["start"]) - float(g["start"]))
        if w_conf >= 0.45 and diff_start <= 3.5:
            best = dict(w)
            best["confidence"] = round(min(1.0, (w_conf + 0.9) / 2.0), 3)
        elif w_conf >= 0.30 and diff_start <= 1.8:
            s = round(0.65 * float(w["start"]) + 0.35 * float(g["start"]), 3)
            e = round(0.65 * float(w["end"]) + 0.35 * float(g["end"]), 3)
            best = dict(w)
            best["start"] = s
            best["end"] = max(s + 0.5, e)
            best["confidence"] = round(w_conf, 3)
        else:
            best = dict(g)
        fused.append(best)

    fused = _sanitize_timings(fused, duration)
    fused = snap_timings_to_vocal_onsets(fused, audio_path)
    fused = _sanitize_timings(fused, duration)
    _emit(progress_cb, "Hybrid alignment complete", 1.0)
    return fused


def _sanitize_timings(lines: List[dict], duration: float) -> List[dict]:
    """Ensure every line has valid, monotonic, non-overlapping timestamps."""
    out = [dict(x) for x in lines]
    prev_end = 0.0
    for i, item in enumerate(out):
        s = max(0.0, min(duration - 0.3, float(item.get("start", 0.0))))
        if s < prev_end:
            s = prev_end + 0.02
        e = max(s + 0.45, min(duration, float(item.get("end", s + 2.0))))
        if i + 1 < len(out):
            nxt_s = float(out[i + 1].get("start", duration))
            if nxt_s > s + 0.45 and e > nxt_s:
                e = max(s + 0.45, nxt_s - 0.03)
        item["start"] = round(s, 3)
        item["end"] = round(e, 3)
        prev_end = item["end"]
    return out


def format_lrc(lines: List[dict]) -> str:
    rows = []
    for ln in lines:
        t = float(ln["start"])
        mm = int(t // 60)
        ss = t % 60
        rows.append(f"[{mm:02d}:{ss:05.2f}] {ln['text']}")
    return "\n".join(rows) + "\n"


def format_srt(lines: List[dict]) -> str:
    def _ts(t: float) -> str:
        ms = int(round((t % 1) * 1000))
        tot = int(t)
        hh = tot // 3600
        mm = (tot % 3600) // 60
        ss = tot % 60
        return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"

    blocks = []
    for idx, ln in enumerate(lines, 1):
        blocks.append(f"{idx}\n{_ts(ln['start'])} --> {_ts(ln['end'])}\n{ln['text']}\n")
    return "\n".join(blocks)


def auto_align(
    audio_path: str | Path,
    lyrics_path: str | Path,
    engine: str = "auto",
    api_key: Optional[str] = None,
    gemini_model: str = "gemini-3.5-flash",
    whisper_model: str = "base",
    language: str = "id",
    progress_cb: ProgressCallback = None,
) -> List[dict]:
    """High-level entry point for automatic lyric alignment."""
    lines = parse_lyrics_file(lyrics_path)
    key = (api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()

    chosen = engine.lower()
    if chosen == "auto":
        chosen = "hybrid" if key else "whisper"

    if chosen == "hybrid":
        return align_hybrid(
            audio_path,
            lines,
            api_key=key,
            gemini_model=gemini_model,
            whisper_model=whisper_model,
            language=language,
            progress_cb=progress_cb,
        )
    elif chosen == "gemini":
        return align_with_gemini(
            audio_path,
            lines,
            api_key=key,
            model_name=gemini_model,
            progress_cb=progress_cb,
        )
    elif chosen == "whisper":
        return align_with_whisper_dtw(
            audio_path,
            lines,
            model_size=whisper_model,
            language=language,
            progress_cb=progress_cb,
        )
    else:
        raise ValueError(f"Unknown alignment engine: {engine}")
