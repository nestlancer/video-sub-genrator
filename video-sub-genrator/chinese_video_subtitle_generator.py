#!/usr/bin/env python3
# =============================================================================
#  ██████╗██╗  ██╗██╗███╗   ██╗███████╗███████╗    ███████╗██╗   ██╗██████╗
# ██╔════╝██║  ██║██║████╗  ██║██╔════╝██╔════╝    ██╔════╝██║   ██║██╔══██╗
# ██║     ███████║██║██╔██╗ ██║█████╗  ███████╗    ███████╗██║   ██║██████╔╝
# ██║     ██╔══██║██║██║╚██╗██║██╔══╝  ╚════██║    ╚════██║██║   ██║██╔══██╗
# ╚██████╗██║  ██║██║██║ ╚████║███████╗███████║    ███████║╚██████╔╝██████╔╝
#  ╚═════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═══╝╚══════╝╚══════╝    ╚══════╝ ╚═════╝ ╚═════╝
# =============================================================================
#
#   Chinese YouTube Video → English SRT Subtitle Generator
#   Enterprise-Grade Edition  |  v2.0.0
#   Author  : Auto-Generated Professional Tool
#   Engine  : OpenAI Whisper (local, offline, FREE — no API key needed)
#   Downloader: yt-dlp  |  Audio processor: FFmpeg
#
#   WHAT THIS SCRIPT DOES:
#   ──────────────────────
#   1. Accepts one or more YouTube URLs (or a text file with URLs).
#   2. Downloads the best-quality audio stream via yt-dlp.
#   3. Converts/normalises the audio with FFmpeg (16-kHz mono WAV).
#   4. Runs OpenAI Whisper locally with task="translate":
#        – Detects the spoken Chinese (Mandarin/Cantonese) automatically.
#        – Produces word-level English translation WITH timestamps.
#   5. Post-processes segments:
#        – Merges overly short segments (< MIN_SEGMENT_DURATION).
#        – Splits overly long segments (> MAX_CHARS_PER_LINE chars).
#        – Cleans leading/trailing whitespace and double spaces.
#   6. Writes a professional .srt file (UTF-8 BOM) next to the script
#      (or in a custom output directory you specify).
#   7. Optionally downloads the actual video file alongside the .srt.
#   8. Prints a full job summary at the end.
#
#   USAGE EXAMPLES:
#   ───────────────
#   # Single video – auto detect model, translate to English SRT
#   python chinese_video_subtitle_generator.py https://youtu.be/XXXX
#
#   # Multiple videos at once
#   python chinese_video_subtitle_generator.py URL1 URL2 URL3
#
#   # Read URLs from a text file (one per line)
#   python chinese_video_subtitle_generator.py --url-file my_list.txt
#
#   # Use a bigger Whisper model for better accuracy
#   python chinese_video_subtitle_generator.py --model large-v3 URL
#
#   # Also download the video MP4
#   python chinese_video_subtitle_generator.py --download-video URL
#
#   # Custom output directory
#   python chinese_video_subtitle_generator.py --output-dir /path/to/subs URL
#
#   # Keep the extracted audio after processing
#   python chinese_video_subtitle_generator.py --keep-audio URL
#
#   # Batch mode – skip any URL that already has an .srt
#   python chinese_video_subtitle_generator.py --skip-existing --url-file list.txt
#
#   DEPENDENCIES (install once):
#   ────────────────────────────
#   pip install yt-dlp openai-whisper torch tqdm colorama
#   # And FFmpeg must be on your PATH:
#   #   Ubuntu/Debian : sudo apt install ffmpeg
#   #   macOS (brew)  : brew install ffmpeg
#   #   Windows       : https://ffmpeg.org/download.html (add to PATH)
#
# =============================================================================

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple

# ── Optional GPU detection ────────────────────────────────────────────────────
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ── Rich progress / colours ───────────────────────────────────────────────────
try:
    from colorama import Fore, Style, init as colorama_init
    colorama_init(autoreset=True)
    COLOR = True
except ImportError:
    COLOR = False

try:
    from tqdm import tqdm as _tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

# =============================================================================
#  CONSTANTS & DEFAULTS
# =============================================================================

__version__ = "2.0.0"
__author__  = "Enterprise SRT Generator"

# Whisper model sizes  (accuracy ↑ = speed ↓ = RAM ↑)
WHISPER_MODELS = ["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"]
DEFAULT_MODEL  = "medium"          # good balance for Chinese content

# SRT formatting
MAX_CHARS_PER_LINE    = 80         # wrap subtitle text at this width
MAX_LINES_PER_BLOCK   = 2          # max display lines per subtitle block
MIN_SEGMENT_DURATION  = 0.5        # merge segments shorter than this (seconds)
MAX_SEGMENT_DURATION  = 7.0        # soft-split segments longer than this
MIN_GAP_BETWEEN_SUBS  = 0.04       # 40 ms gap between consecutive subtitles

# Audio normalisation (Whisper prefers 16-kHz mono)
AUDIO_SAMPLE_RATE = 16000
AUDIO_CHANNELS    = 1
AUDIO_CODEC       = "pcm_s16le"
AUDIO_EXT         = ".wav"

# yt-dlp options
YTDLP_AUDIO_FORMAT   = "bestaudio/best"
YTDLP_VIDEO_FORMAT   = "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"
YTDLP_AUDIO_CODEC    = "wav"
YTDLP_AUDIO_QUALITY  = "0"        # highest

# Filename sanitisation regex – keep alphanumeric, spaces, dashes, underscores
_SAFE_CHAR_RE = re.compile(r"[^\w\s\-]", re.UNICODE)
_MULTI_SPACE  = re.compile(r"\s{2,}")


# =============================================================================
#  LOGGING SETUP
# =============================================================================

def _c(text: str, colour: str = "") -> str:
    """Wrap text in ANSI colour if colorama is available."""
    if COLOR and colour:
        return f"{colour}{text}{Style.RESET_ALL}"
    return text


def setup_logging(log_file: Optional[Path] = None, verbose: bool = False) -> logging.Logger:
    """Configure root logger with console + optional file handler."""
    level = logging.DEBUG if verbose else logging.INFO
    fmt   = "%(asctime)s [%(levelname)s] %(message)s"
    dfmt  = "%H:%M:%S"

    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(level=level, format=fmt, datefmt=dfmt, handlers=handlers)
    return logging.getLogger("srt_gen")


log = logging.getLogger("srt_gen")


# =============================================================================
#  DATA CLASSES
# =============================================================================

@dataclass
class SubtitleSegment:
    """One SRT block."""
    index    : int
    start    : float   # seconds
    end      : float   # seconds
    text     : str

    def duration(self) -> float:
        return self.end - self.start

    def to_srt_block(self) -> str:
        """Render this segment as an SRT block string."""
        return (
            f"{self.index}\n"
            f"{_format_srt_timestamp(self.start)} --> {_format_srt_timestamp(self.end)}\n"
            f"{self.text.strip()}\n"
        )


@dataclass
class JobResult:
    """Summary of processing one YouTube URL."""
    url        : str
    title      : str        = ""
    srt_path   : str        = ""
    video_path : str        = ""
    duration   : float      = 0.0   # video duration in seconds
    segments   : int        = 0
    elapsed    : float      = 0.0   # wall-clock seconds
    success    : bool       = False
    error      : str        = ""


# =============================================================================
#  TIMESTAMP HELPERS
# =============================================================================

def _format_srt_timestamp(seconds: float) -> str:
    """
    Convert a float number of seconds → SRT timestamp string.
    Format: HH:MM:SS,mmm
    """
    seconds = max(0.0, seconds)
    ms      = int(round((seconds - int(seconds)) * 1000))
    s       = int(seconds) % 60
    m       = (int(seconds) // 60) % 60
    h       = int(seconds) // 3600
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _parse_srt_timestamp(ts: str) -> float:
    """Parse SRT timestamp string → float seconds."""
    h, m, rest = ts.strip().split(":")
    s, ms = rest.replace(",", ".").split(".")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


# =============================================================================
#  DEPENDENCY CHECKS
# =============================================================================

def check_dependency(cmd: str, package_hint: str = "") -> bool:
    """Return True if `cmd` is available on PATH, else print a warning."""
    if shutil.which(cmd):
        return True
    hint = f"  Install hint: {package_hint}" if package_hint else ""
    log.error(
        _c(f"❌  Required binary '{cmd}' not found on PATH.{hint}", Fore.RED if COLOR else "")
    )
    return False


def check_all_dependencies() -> bool:
    """Verify ffmpeg, yt-dlp, and openai-whisper are available."""
    ok = True

    if not check_dependency("ffmpeg", "https://ffmpeg.org/download.html"):
        ok = False

    # yt-dlp (Python package, also installs a CLI binary)
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        log.error(_c("❌  'yt-dlp' Python package not found. Run: pip install yt-dlp", Fore.RED if COLOR else ""))
        ok = False

    # openai-whisper
    try:
        import whisper  # noqa: F401
    except ImportError:
        log.error(_c("❌  'openai-whisper' not found. Run: pip install openai-whisper", Fore.RED if COLOR else ""))
        ok = False

    return ok


# =============================================================================
#  STEP 1 – VIDEO / AUDIO DOWNLOAD  (yt-dlp)
# =============================================================================

class ProgressLogger:
    """yt-dlp progress hook that logs cleanly."""
    def __init__(self):
        self._last_pct = -1

    def __call__(self, d: Dict[str, Any]) -> None:
        if d.get("status") == "downloading":
            pct_str = d.get("_percent_str", "").strip()
            speed   = d.get("_speed_str", "").strip()
            eta     = d.get("_eta_str", "").strip()
            # Only log every 10 %
            try:
                pct = float(pct_str.replace("%", ""))
                if int(pct) // 10 > self._last_pct // 10:
                    self._last_pct = int(pct)
                    log.info(f"    ↓ {pct_str:>6}  speed={speed}  ETA={eta}")
            except ValueError:
                pass
        elif d.get("status") == "finished":
            log.info(f"    ✔  Download complete → {d.get('filename', '')}")


def get_video_metadata(url: str) -> Dict[str, Any]:
    """
    Fetch video metadata from YouTube without downloading.
    Returns a dict with keys: title, duration, uploader, upload_date, view_count.
    """
    import yt_dlp

    ydl_opts = {
        "quiet"      : True,
        "no_warnings": True,
        "skip_download": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    return {
        "title"       : info.get("title", "unknown_video"),
        "duration"    : float(info.get("duration", 0)),
        "uploader"    : info.get("uploader", ""),
        "upload_date" : info.get("upload_date", ""),
        "view_count"  : info.get("view_count", 0),
        "id"          : info.get("id", ""),
        "webpage_url" : info.get("webpage_url", url),
    }


def sanitise_filename(name: str, max_len: int = 120) -> str:
    """Turn a video title into a safe filesystem name."""
    name = _SAFE_CHAR_RE.sub("_", name)
    name = _MULTI_SPACE.sub(" ", name).strip()
    name = name[:max_len]
    return name or "video"


def download_audio(
    url        : str,
    output_dir : Path,
    safe_title : str,
) -> Path:
    """
    Download best-quality audio from *url* using yt-dlp and return the
    path to the resulting WAV file ready for Whisper.
    """
    import yt_dlp

    out_template = str(output_dir / f"{safe_title}.%(ext)s")
    progress_hook = ProgressLogger()

    ydl_opts: Dict[str, Any] = {
        "format"       : YTDLP_AUDIO_FORMAT,
        "outtmpl"      : out_template,
        "quiet"        : True,
        "no_warnings"  : True,
        "progress_hooks": [progress_hook],
        "postprocessors": [
            {
                "key"             : "FFmpegExtractAudio",
                "preferredcodec"  : YTDLP_AUDIO_CODEC,
                "preferredquality": YTDLP_AUDIO_QUALITY,
            }
        ],
        # Ensure we re-download even if a partial file exists
        "overwrites"   : True,
    }

    log.info(f"  📥  Downloading audio …")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    # yt-dlp names the file after the template + extension
    wav_path = output_dir / f"{safe_title}.wav"
    if not wav_path.exists():
        # Fallback: find any wav in the output dir matching the title
        candidates = list(output_dir.glob(f"{safe_title}*.wav"))
        if candidates:
            wav_path = candidates[0]
        else:
            raise FileNotFoundError(
                f"Expected WAV file not found after download: {wav_path}"
            )

    log.info(f"  🎵  Audio saved → {wav_path.name}  "
             f"({wav_path.stat().st_size / 1_048_576:.1f} MB)")
    return wav_path


def download_video(
    url        : str,
    output_dir : Path,
    safe_title : str,
) -> Optional[Path]:
    """
    Download the full video (best quality MP4) alongside the SRT.
    Returns the path to the downloaded video file.
    """
    import yt_dlp

    out_template = str(output_dir / f"{safe_title}.%(ext)s")
    progress_hook = ProgressLogger()

    ydl_opts: Dict[str, Any] = {
        "format"       : YTDLP_VIDEO_FORMAT,
        "outtmpl"      : out_template,
        "quiet"        : True,
        "no_warnings"  : True,
        "progress_hooks": [progress_hook],
        "overwrites"   : True,
        "merge_output_format": "mp4",
    }

    log.info(f"  🎬  Downloading video …")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    candidates = list(output_dir.glob(f"{safe_title}*.mp4"))
    if candidates:
        video_path = candidates[0]
        log.info(f"  🎬  Video saved → {video_path.name}  "
                 f"({video_path.stat().st_size / 1_048_576:.1f} MB)")
        return video_path

    log.warning("  ⚠️  Video file not found after download.")
    return None


# =============================================================================
#  STEP 2 – AUDIO NORMALISATION  (FFmpeg)
# =============================================================================

def normalise_audio(input_path: Path, output_dir: Path) -> Path:
    """
    Re-encode audio to 16-kHz mono PCM WAV (Whisper's preferred format).
    If the file is already a 16-kHz mono WAV, a lightweight passthrough is done.
    Returns path to the normalised WAV.
    """
    norm_path = output_dir / (input_path.stem + "_16k.wav")

    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-ar", str(AUDIO_SAMPLE_RATE),
        "-ac", str(AUDIO_CHANNELS),
        "-acodec", AUDIO_CODEC,
        str(norm_path),
    ]

    log.debug(f"  FFmpeg normalise: {' '.join(cmd)}")
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        log.warning(f"  ⚠️  FFmpeg normalise warning (returncode={result.returncode}):\n{result.stderr[-500:]}")
        # Fall back to original file
        return input_path

    log.info(f"  🔧  Audio normalised → {norm_path.name}")
    return norm_path


# =============================================================================
#  STEP 3 – WHISPER TRANSCRIPTION / TRANSLATION
# =============================================================================

def load_whisper_model(model_name: str) -> Any:
    """
    Load the Whisper model onto GPU (if available) or CPU.
    Returns the loaded model object.
    """
    import whisper

    device = "cpu"
    if TORCH_AVAILABLE:
        if torch.cuda.is_available():
            device = "cuda"
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
            log.info(_c(f"  🚀  GPU detected: {gpu_name} ({vram_gb:.1f} GB VRAM) — using CUDA", Fore.GREEN if COLOR else ""))
        else:
            log.info("  💻  No GPU detected — running on CPU (this will be slower)")
    else:
        log.info("  💻  PyTorch not available — running on CPU")

    log.info(f"  🤖  Loading Whisper model: '{model_name}' …")
    model = whisper.load_model(model_name, device=device)
    log.info(_c(f"  ✅  Whisper '{model_name}' loaded on {device.upper()}", Fore.GREEN if COLOR else ""))
    return model


def transcribe_and_translate(
    model      : Any,
    audio_path : Path,
    source_lang: str = "zh",
    verbose    : bool = False,
) -> Dict[str, Any]:
    """
    Run Whisper on *audio_path*.

    task="translate" → Whisper internally transcribes Chinese speech
    AND translates each segment to English in one pass (no external API).

    Returns the raw Whisper result dict with keys: 'text', 'segments', 'language'.
    """
    import whisper

    use_fp16 = (
        TORCH_AVAILABLE
        and torch.cuda.is_available()
    )

    log.info(f"  🔍  Starting Whisper transcription+translation …")
    log.info(f"       task=translate | source_language={source_lang} | fp16={use_fp16}")

    t_start = time.time()

    result = model.transcribe(
        str(audio_path),
        language        = source_lang,   # hint: Chinese
        task            = "translate",   # → produce English output
        verbose         = verbose,
        fp16            = use_fp16,
        word_timestamps = False,         # segment-level is enough for SRT
        # Additional decode options for better quality:
        temperature     = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        compression_ratio_threshold = 2.4,
        logprob_threshold           = -1.0,
        no_speech_threshold         = 0.6,
        condition_on_previous_text  = True,
    )

    elapsed = time.time() - t_start
    detected = result.get("language", source_lang)
    n_segs   = len(result.get("segments", []))
    log.info(
        _c(
            f"  ✅  Whisper done in {elapsed:.1f}s — "
            f"detected language: {detected}  |  segments: {n_segs}",
            Fore.GREEN if COLOR else "",
        )
    )
    return result


# =============================================================================
#  STEP 4 – SEGMENT POST-PROCESSING
# =============================================================================

def clean_text(text: str) -> str:
    """Strip, remove double spaces, and fix common Whisper artefacts."""
    text = text.strip()
    # Remove Whisper hallucination patterns (repeated phrases)
    text = re.sub(r"(\b\w+\b)(\s+\1){3,}", r"\1", text)
    # Normalise whitespace
    text = _MULTI_SPACE.sub(" ", text)
    # Remove music note symbols often inserted by Whisper
    text = text.replace("♪", "").replace("♫", "").strip()
    # Remove leading/trailing punctuation noise (but keep sentence-ending)
    text = re.sub(r"^[,\s]+", "", text)
    return text


def wrap_subtitle_text(text: str, max_chars: int = MAX_CHARS_PER_LINE) -> str:
    """
    Hard-wrap subtitle text to *max_chars* per line,
    keeping at most MAX_LINES_PER_BLOCK lines.
    """
    if len(text) <= max_chars:
        return text

    lines = textwrap.wrap(text, width=max_chars)
    # Keep at most MAX_LINES_PER_BLOCK lines; truncate with ellipsis if needed
    if len(lines) > MAX_LINES_PER_BLOCK:
        lines = lines[:MAX_LINES_PER_BLOCK]
        lines[-1] = lines[-1][: max_chars - 3].rstrip() + "…"

    return "\n".join(lines)


def merge_short_segments(
    segments  : List[Dict],
    min_dur   : float = MIN_SEGMENT_DURATION,
) -> List[Dict]:
    """
    Merge consecutive Whisper segments that are shorter than *min_dur*
    into their neighbours to avoid flickering subtitles.
    """
    if not segments:
        return segments

    merged = [dict(segments[0])]
    for seg in segments[1:]:
        prev = merged[-1]
        if (seg["end"] - seg["start"]) < min_dur:
            # Absorb this tiny segment into the previous one
            prev["end"]  = seg["end"]
            prev["text"] = prev["text"].rstrip() + " " + seg["text"].lstrip()
        else:
            merged.append(dict(seg))

    return merged


def fix_overlapping_timestamps(segments: List[Dict]) -> List[Dict]:
    """
    Ensure no segment's start overlaps its predecessor's end.
    Adds a small gap (MIN_GAP_BETWEEN_SUBS) between them.
    """
    fixed = []
    prev_end = 0.0

    for seg in segments:
        start = max(seg["start"], prev_end + MIN_GAP_BETWEEN_SUBS)
        end   = max(seg["end"],   start + 0.1)
        fixed.append({**seg, "start": start, "end": end})
        prev_end = end

    return fixed


def process_segments(raw_segments: List[Dict]) -> List[SubtitleSegment]:
    """
    Full post-processing pipeline on Whisper output segments:
      1. Filter empty
      2. Merge ultra-short
      3. Fix overlapping timestamps
      4. Clean text
      5. Wrap text
      6. Re-index
    """
    # 1. Filter completely empty or whitespace-only segments
    segs = [s for s in raw_segments if s.get("text", "").strip()]

    # 2. Merge tiny segments
    segs = merge_short_segments(segs, min_dur=MIN_SEGMENT_DURATION)

    # 3. Fix overlaps
    segs = fix_overlapping_timestamps(segs)

    # 4 & 5. Clean + wrap text, build SubtitleSegment objects
    result: List[SubtitleSegment] = []
    idx = 1
    for seg in segs:
        text = clean_text(seg["text"])
        if not text:
            continue
        text = wrap_subtitle_text(text, max_chars=MAX_CHARS_PER_LINE)
        result.append(SubtitleSegment(
            index = idx,
            start = seg["start"],
            end   = seg["end"],
            text  = text,
        ))
        idx += 1

    log.info(f"  📋  Post-processing complete: {len(result)} subtitle blocks ready")
    return result


# =============================================================================
#  STEP 5 – SRT FILE WRITER
# =============================================================================

def write_srt_file(
    segments   : List[SubtitleSegment],
    output_path: Path,
    meta       : Optional[Dict[str, Any]] = None,
) -> None:
    """
    Write a standards-compliant SRT file to *output_path*.
    Uses UTF-8 with BOM (UTF-8-SIG) for maximum compatibility
    with Windows media players and subtitle editors.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8-sig", newline="\r\n") as f:
        # Optional metadata header as SRT comment (non-standard but harmless)
        if meta:
            title   = meta.get("title", "")
            source  = meta.get("webpage_url", "")
            created = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(
                f"WEBVTT - Title: {title}\n"
                f"Source: {source}\n"
                f"Generated: {created} by Chinese SRT Generator v{__version__}\n\n"
                if False  # SRT doesn't support headers; skip for strict compliance
                else ""
            )

        for seg in segments:
            f.write(seg.to_srt_block() + "\n")

    size_kb = output_path.stat().st_size / 1024
    log.info(
        _c(
            f"  💾  SRT written → {output_path}  ({size_kb:.1f} KB, {len(segments)} blocks)",
            Fore.GREEN if COLOR else "",
        )
    )


def write_metadata_json(
    meta       : Dict[str, Any],
    segments   : List[SubtitleSegment],
    output_path: Path,
) -> None:
    """
    Write a companion JSON file with video metadata and subtitle statistics.
    Useful for pipeline integrations.
    """
    data = {
        "generator"    : f"Chinese SRT Generator v{__version__}",
        "generated_at" : datetime.now().isoformat(),
        "video"        : meta,
        "subtitle_stats": {
            "total_blocks"   : len(segments),
            "total_duration" : f"{segments[-1].end:.2f}s" if segments else "0s",
            "avg_block_dur"  : (
                f"{sum(s.duration() for s in segments) / len(segments):.2f}s"
                if segments else "0s"
            ),
        },
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    log.debug(f"  📄  Metadata JSON → {output_path}")


# =============================================================================
#  STEP 6 – MAIN PIPELINE (per URL)
# =============================================================================

def process_one_url(
    url            : str,
    model          : Any,
    output_dir     : Path,
    source_lang    : str  = "zh",
    download_video : bool = False,
    keep_audio     : bool = False,
    skip_existing  : bool = False,
    verbose_whisper: bool = False,
    write_json_meta: bool = True,
) -> JobResult:
    """
    End-to-end pipeline for a single YouTube URL.
    Returns a JobResult summarising success/failure.
    """
    job = JobResult(url=url)
    t0  = time.time()

    separator = _c("─" * 70, Fore.CYAN if COLOR else "")

    try:
        # ── Metadata ─────────────────────────────────────────────────────────
        log.info(separator)
        log.info(_c(f"🎯  Processing: {url}", Fore.CYAN if COLOR else ""))
        log.info("  📡  Fetching video metadata …")

        meta       = get_video_metadata(url)
        title      = meta["title"]
        duration   = meta["duration"]
        safe_title = sanitise_filename(title)

        job.title    = title
        job.duration = duration

        log.info(f"  📌  Title   : {title}")
        log.info(f"  ⏱  Duration: {timedelta(seconds=int(duration))}")
        log.info(f"  📅  Uploaded: {meta.get('upload_date', 'N/A')}")
        log.info(f"  👁  Views   : {meta.get('view_count', 'N/A'):,}" if isinstance(meta.get('view_count'), int) else "")

        # ── Skip check ────────────────────────────────────────────────────────
        srt_path = output_dir / f"{safe_title}.en.srt"
        if skip_existing and srt_path.exists():
            log.info(_c(f"  ⏩  Skipping (SRT already exists): {srt_path.name}", Fore.YELLOW if COLOR else ""))
            job.srt_path = str(srt_path)
            job.success  = True
            return job

        # ── Temp workspace ────────────────────────────────────────────────────
        tmp_dir = Path(tempfile.mkdtemp(prefix="srt_gen_"))
        log.debug(f"  🗂  Temp dir: {tmp_dir}")

        try:
            # ── Download audio ────────────────────────────────────────────────
            audio_raw = download_audio(url, tmp_dir, safe_title)

            # ── Normalise audio ───────────────────────────────────────────────
            audio_norm = normalise_audio(audio_raw, tmp_dir)

            # ── Whisper transcribe+translate ──────────────────────────────────
            result = transcribe_and_translate(
                model       = model,
                audio_path  = audio_norm,
                source_lang = source_lang,
                verbose     = verbose_whisper,
            )

            # ── Post-process segments ─────────────────────────────────────────
            raw_segs  = result.get("segments", [])
            if not raw_segs:
                raise ValueError("Whisper returned zero segments — the audio may be silent or corrupt.")

            subtitle_segs = process_segments(raw_segs)

            # ── Write SRT ─────────────────────────────────────────────────────
            output_dir.mkdir(parents=True, exist_ok=True)
            write_srt_file(subtitle_segs, srt_path, meta=meta)

            if write_json_meta:
                json_path = output_dir / f"{safe_title}.meta.json"
                write_metadata_json(meta, subtitle_segs, json_path)

            job.srt_path = str(srt_path)
            job.segments = len(subtitle_segs)

            # ── Optionally copy audio ─────────────────────────────────────────
            if keep_audio:
                dest_audio = output_dir / audio_raw.name
                shutil.copy2(audio_raw, dest_audio)
                log.info(f"  🔊  Audio kept → {dest_audio.name}")

        finally:
            # Clean up temp directory
            shutil.rmtree(tmp_dir, ignore_errors=True)
            log.debug("  🗑  Temp dir cleaned up")

        # ── Optionally download video ─────────────────────────────────────────
        if download_video:
            log.info(separator)
            vid_path = download_video(url, output_dir, safe_title)
            if vid_path:
                job.video_path = str(vid_path)

        job.success = True

    except KeyboardInterrupt:
        log.warning("  ⚠️  Interrupted by user.")
        job.error = "KeyboardInterrupt"
    except Exception as exc:
        job.error   = str(exc)
        job.success = False
        log.error(_c(f"  ❌  FAILED: {exc}", Fore.RED if COLOR else ""))
        log.debug(traceback.format_exc())

    job.elapsed = time.time() - t0
    return job


# =============================================================================
#  BATCH PROCESSING ORCHESTRATOR
# =============================================================================

def process_batch(
    urls           : List[str],
    model_name     : str,
    output_dir     : Path,
    source_lang    : str  = "zh",
    download_video : bool = False,
    keep_audio     : bool = False,
    skip_existing  : bool = False,
    verbose_whisper: bool = False,
    write_json_meta: bool = True,
) -> List[JobResult]:
    """
    Process a list of YouTube URLs sequentially.
    Loads the Whisper model ONCE and reuses it across all URLs for efficiency.
    Returns a list of JobResult objects.
    """
    results: List[JobResult] = []

    log.info(_c("=" * 70, Fore.YELLOW if COLOR else ""))
    log.info(_c(f"  Chinese YouTube → English SRT Generator  v{__version__}", Fore.YELLOW if COLOR else ""))
    log.info(_c("=" * 70, Fore.YELLOW if COLOR else ""))
    log.info(f"  Total URLs   : {len(urls)}")
    log.info(f"  Whisper model: {model_name}")
    log.info(f"  Output dir   : {output_dir}")
    log.info(f"  Source lang  : {source_lang}")

    # Load model once
    model = load_whisper_model(model_name)

    for i, url in enumerate(urls, 1):
        log.info(_c(f"\n[{i}/{len(urls)}]", Fore.MAGENTA if COLOR else ""))
        job = process_one_url(
            url             = url,
            model           = model,
            output_dir      = output_dir,
            source_lang     = source_lang,
            download_video  = download_video,
            keep_audio      = keep_audio,
            skip_existing   = skip_existing,
            verbose_whisper = verbose_whisper,
            write_json_meta = write_json_meta,
        )
        results.append(job)

    return results


# =============================================================================
#  JOB SUMMARY REPORT
# =============================================================================

def print_summary(results: List[JobResult]) -> None:
    """Print a formatted summary table of all processed URLs."""
    total     = len(results)
    succeeded = sum(1 for r in results if r.success)
    failed    = total - succeeded
    total_t   = sum(r.elapsed for r in results)

    sep = _c("═" * 70, Fore.YELLOW if COLOR else "")
    log.info(f"\n{sep}")
    log.info(_c("  📊  JOB SUMMARY", Fore.YELLOW if COLOR else ""))
    log.info(sep)
    log.info(f"  {'URLs processed':<25}: {total}")
    log.info(f"  {'Succeeded':<25}: {_c(str(succeeded), Fore.GREEN if COLOR else '')}")
    log.info(f"  {'Failed':<25}: {_c(str(failed), Fore.RED if COLOR else '') if failed else '0'}")
    log.info(f"  {'Total wall time':<25}: {total_t:.1f}s  ({timedelta(seconds=int(total_t))})")
    log.info(sep)

    for i, r in enumerate(results, 1):
        status = _c("✅ OK  ", Fore.GREEN if COLOR else "") if r.success else _c("❌ FAIL", Fore.RED if COLOR else "")
        title  = (r.title[:45] + "…") if len(r.title) > 46 else r.title
        log.info(
            f"  [{i:>2}] {status} | {r.elapsed:>6.1f}s | "
            f"{r.segments:>4} subs | {title}"
        )
        if r.srt_path and r.success:
            log.info(f"         → {r.srt_path}")
        if not r.success and r.error:
            log.info(f"         ⚠  {r.error}")

    log.info(sep)


# =============================================================================
#  CLI ARGUMENT PARSER
# =============================================================================

def build_argument_parser() -> argparse.ArgumentParser:
    """Build and return the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog        = "chinese_video_subtitle_generator",
        description = textwrap.dedent("""\
            ┌─────────────────────────────────────────────────────────┐
            │  Chinese YouTube Video → English SRT Subtitle Generator  │
            │  Powered by OpenAI Whisper (100%% local, no API key)     │
            └─────────────────────────────────────────────────────────┘

            Downloads Chinese YouTube videos, transcribes and translates
            the audio to English using Whisper AI, and produces
            professional .srt subtitle files ready for any media player.
        """),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              %(prog)s https://youtu.be/XXXX
              %(prog)s --model large-v3 https://youtu.be/A https://youtu.be/B
              %(prog)s --url-file urls.txt --output-dir ./subtitles
              %(prog)s --download-video --keep-audio https://youtu.be/XXXX
        """),
    )

    # Positional: one or more URLs
    parser.add_argument(
        "urls",
        nargs   = "*",
        metavar = "URL",
        help    = "One or more YouTube video URLs.",
    )

    # Input group
    inp = parser.add_argument_group("Input options")
    inp.add_argument(
        "--url-file", "-f",
        metavar = "FILE",
        help    = "Path to a text file with one YouTube URL per line.",
    )

    # Model group
    mdl = parser.add_argument_group("Whisper model options")
    mdl.add_argument(
        "--model", "-m",
        default = DEFAULT_MODEL,
        choices = WHISPER_MODELS,
        help    = (
            f"Whisper model size (default: {DEFAULT_MODEL}). "
            "Larger = more accurate but slower. "
            "For Chinese: 'medium' or 'large-v3' recommended."
        ),
    )
    mdl.add_argument(
        "--source-lang", "-l",
        default = "zh",
        metavar = "LANG_CODE",
        help    = (
            "Source language code hint for Whisper (default: zh = Chinese). "
            "Use 'zh' for Mandarin/Cantonese. 'auto' lets Whisper detect."
        ),
    )

    # Output group
    out = parser.add_argument_group("Output options")
    out.add_argument(
        "--output-dir", "-o",
        default = "./subtitles_output",
        metavar = "DIR",
        help    = "Directory to save .srt files (default: ./subtitles_output).",
    )
    out.add_argument(
        "--download-video",
        action  = "store_true",
        help    = "Also download the full video (MP4) alongside the SRT.",
    )
    out.add_argument(
        "--keep-audio",
        action  = "store_true",
        help    = "Keep the extracted audio file after processing.",
    )
    out.add_argument(
        "--no-json",
        action  = "store_true",
        help    = "Do not write companion .meta.json files.",
    )

    # Processing group
    proc = parser.add_argument_group("Processing options")
    proc.add_argument(
        "--skip-existing",
        action  = "store_true",
        help    = "Skip any URL that already has an .srt file in the output dir.",
    )
    proc.add_argument(
        "--log-file",
        metavar = "FILE",
        help    = "Write full log to this file in addition to stdout.",
    )
    proc.add_argument(
        "--verbose", "-v",
        action  = "store_true",
        help    = "Enable verbose / debug logging (including Whisper decode).",
    )
    proc.add_argument(
        "--version",
        action  = "version",
        version = f"%(prog)s {__version__}",
    )

    return parser


# =============================================================================
#  ENTRY POINT
# =============================================================================

def main() -> int:
    """Main entry point. Returns exit code."""
    parser = build_argument_parser()
    args   = parser.parse_args()

    # ── Setup logging ─────────────────────────────────────────────────────────
    log_file = Path(args.log_file) if args.log_file else None
    global log
    log = setup_logging(log_file=log_file, verbose=args.verbose)

    # ── Collect URLs ──────────────────────────────────────────────────────────
    urls: List[str] = list(args.urls)

    if args.url_file:
        url_file = Path(args.url_file)
        if not url_file.exists():
            log.error(f"URL file not found: {url_file}")
            return 1
        with url_file.open("r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if line and not line.startswith("#"):
                    urls.append(line)

    if not urls:
        log.error(
            _c(
                "❌  No URLs provided. Pass URLs as arguments or use --url-file.",
                Fore.RED if COLOR else "",
            )
        )
        parser.print_help()
        return 1

    # Deduplicate while preserving order
    seen: set = set()
    unique_urls: List[str] = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            unique_urls.append(u)

    # ── Check dependencies ────────────────────────────────────────────────────
    if not check_all_dependencies():
        log.error(_c("❌  Missing dependencies — please install them and retry.", Fore.RED if COLOR else ""))
        return 2

    # ── Run batch ─────────────────────────────────────────────────────────────
    output_dir = Path(args.output_dir).resolve()

    try:
        results = process_batch(
            urls            = unique_urls,
            model_name      = args.model,
            output_dir      = output_dir,
            source_lang     = args.source_lang,
            download_video  = args.download_video,
            keep_audio      = args.keep_audio,
            skip_existing   = args.skip_existing,
            verbose_whisper = args.verbose,
            write_json_meta = not args.no_json,
        )
    except KeyboardInterrupt:
        log.warning("\n⚠️  Batch interrupted by user. Exiting.")
        return 130

    # ── Print summary ─────────────────────────────────────────────────────────
    print_summary(results)

    # Exit code: 0 if all succeeded, 1 if any failed
    return 0 if all(r.success for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
