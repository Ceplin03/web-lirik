from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional


SECTION_RE = re.compile(r"^\s*[\(\[]\s*([^\)\]]+?)\s*[\)\]]\s*$")
TRAILING_NOTE_RE = re.compile(r"\s*[\(\[]\s*(fade\s*out|ad[- ]?lib|repeat|x\d+|outro|instrumental)[^\)\]]*[\)\]]\s*$", re.IGNORECASE)

INSTRUMENTAL_KEYWORDS = (
    "solo",
    "instrumental",
    "interlude",
    "intro",
    "break",
    "guitar",
    "synth",
    "piano",
    "sax",
    "drum",
)


@dataclass
class LyricLine:
    index: int
    text: str
    section: str = ""
    is_instrumental: bool = False
    start: float = 0.0
    end: float = 0.0
    confidence: float = 1.0
    words: Optional[List[dict]] = None

    def to_dict(self) -> dict:
        return asdict(self)


def parse_lyrics_text(raw_text: str) -> List[LyricLine]:
    """Parse raw lyric text with section markers like (Verse 1), (Chorus), etc."""
    lines: List[LyricLine] = []
    current_section = ""
    idx = 0

    for raw_line in raw_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue

        sec_match = SECTION_RE.match(stripped)
        if sec_match:
            label = sec_match.group(1).strip()
            current_section = label
            lower = label.lower()
            if any(k in lower for k in INSTRUMENTAL_KEYWORDS) and not any(
                v in lower for v in ("verse", "chorus", "bridge", "outro", "pre-chorus", "hook")
            ):
                lines.append(
                    LyricLine(
                        index=idx,
                        text=f"♪ {label} ♪",
                        section=label,
                        is_instrumental=True,
                    )
                )
                idx += 1
            continue

        cleaned = TRAILING_NOTE_RE.sub("", stripped).strip()
        if not cleaned:
            continue

        lines.append(
            LyricLine(
                index=idx,
                text=cleaned,
                section=current_section,
                is_instrumental=False,
            )
        )
        idx += 1

    return lines


def parse_lyrics_file(path: str | Path) -> List[LyricLine]:
    content = Path(path).read_text(encoding="utf-8")
    return parse_lyrics_text(content)


def normalize_word(word: str) -> str:
    return re.sub(r"[^\w]", "", word.lower(), flags=re.UNICODE)


def tokenize_words(text: str) -> List[str]:
    return [w for w in re.split(r"\s+", text.strip()) if w]
