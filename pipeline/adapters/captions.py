"""Caption file generation and burn-in. Library glue only.

Builds .srt/.ass from word-level timestamps and burns them via ffmpeg's
subtitles filter. Word-grouping (how many words per caption card) is a
caller-supplied parameter, not decided here.
"""

import subprocess
from pathlib import Path


def _format_srt_timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _group_words(words: list[dict], words_per_card: int) -> list[dict]:
    groups = []
    for i in range(0, len(words), words_per_card):
        chunk = words[i:i + words_per_card]
        groups.append({
            "text": " ".join(w["word"] for w in chunk),
            "start": chunk[0]["start"],
            "end": chunk[-1]["end"],
        })
    return groups


def write_srt(words: list[dict], output_path: Path, words_per_card: int = 4) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cards = _group_words(words, words_per_card)
    lines = []
    for i, card in enumerate(cards, start=1):
        lines.append(str(i))
        lines.append(f"{_format_srt_timestamp(card['start'])} --> {_format_srt_timestamp(card['end'])}")
        lines.append(card["text"])
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def _format_ass_timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:d}:{minutes:02d}:{secs:05.2f}"


_ASS_HEADER = """[Script Info]
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.601

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,2,0,2,10,10,20,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def write_ass(words: list[dict], output_path: Path, words_per_card: int = 4) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cards = _group_words(words, words_per_card)
    lines = [_ASS_HEADER]
    for card in cards:
        start = _format_ass_timestamp(card["start"])
        end = _format_ass_timestamp(card["end"])
        lines.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{card['text']}")
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def burn_in(video_path: Path, srt_path: Path, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # ffmpeg subtitles filter needs escaped colons/backslashes on Windows paths.
    srt_filter_path = str(srt_path).replace("\\", "/").replace(":", "\\:")
    vf = f"subtitles='{srt_filter_path}'"
    cmd = ["ffmpeg", "-y", "-i", str(video_path), "-vf", vf, "-c:a", "copy", str(output_path)]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return output_path
