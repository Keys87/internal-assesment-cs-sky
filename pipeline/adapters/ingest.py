"""Video download and audio extraction. Library glue — no design decisions.

yt-dlp for remote URLs, ffprobe for metadata, ffmpeg for audio extraction.
"""

import json
import shutil
import subprocess
from pathlib import Path

import yt_dlp

from pipeline.adapters.ffmpeg_ops import run_ffmpeg


def is_url(source: str) -> bool:
    return source.startswith("http://") or source.startswith("https://")


def download_video(url: str, output_dir: Path) -> Path:
    """Download and normalize to an mp4/H.264 file under output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ydl_opts = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "outtmpl": str(output_dir / "%(id)s.%(ext)s"),
        "quiet": True,
        "noprogress": True,
    }
    # YouTube needs a JS runtime to solve its challenges; yt-dlp only enables deno by default.
    node_path = shutil.which("node")
    if node_path:
        ydl_opts["js_runtimes"] = {"node": {"path": node_path}}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        return Path(ydl.prepare_filename(info)).with_suffix(".mp4")


def probe(video_path: Path) -> dict:
    """Return duration, fps, width, height via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate:format=duration",
        "-of", "json",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(result.stdout)
    stream = info["streams"][0]
    num, den = stream["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    return {
        "duration": float(info["format"]["duration"]),
        "fps": fps,
        "width": int(stream["width"]),
        "height": int(stream["height"]),
    }


def extract_audio(video_path: Path, output_path: Path) -> Path:
    """Extract 16kHz mono WAV for Whisper."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-acodec", "pcm_s16le",
        str(output_path),
    ]
    run_ffmpeg(cmd)
    return output_path


def acquire(source: str, output_dir: Path) -> Path:
    """Return a local video path — downloads if source is a URL, else validates the local path."""
    if is_url(source):
        return download_video(source, output_dir)
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Input video not found: {path}")
    return path
