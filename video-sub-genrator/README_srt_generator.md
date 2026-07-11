# 🎬 Chinese YouTube → English SRT Subtitle Generator

> **Enterprise-grade Python 3 script** that downloads Chinese YouTube videos,
> transcribes them with OpenAI Whisper AI, and produces professional `.srt`
> subtitle files in English — **100% offline, no API key required.**

---

## ✨ Features

| Feature | Detail |
|---|---|
| **No API key** | Uses OpenAI Whisper locally — completely free |
| **One-step pipeline** | Download → Extract audio → Translate → Write SRT |
| **GPU acceleration** | Automatically uses NVIDIA CUDA if available |
| **Batch processing** | Process dozens of URLs from a text file |
| **Professional SRT** | Proper timestamps, text wrapping, merged micro-segments |
| **Skip duplicates** | `--skip-existing` flag skips already-processed videos |
| **Companion JSON** | Saves video metadata alongside each SRT |
| **Coloured logging** | Clean, readable terminal output with progress |
| **Error resilient** | One failure doesn't stop the whole batch |

---

## 🚀 Quick Start

### 1 — Install Python dependencies

```bash
pip install -r requirements_srt_generator.txt
```

### 2 — Install FFmpeg (system package)

```bash
# Ubuntu / Debian
sudo apt update && sudo apt install ffmpeg

# macOS (Homebrew)
brew install ffmpeg

# Windows — download from https://ffmpeg.org/download.html
# and add the bin/ folder to your system PATH
```

### 3 — Run it!

```bash
# Single video
python chinese_video_subtitle_generator.py https://www.youtube.com/watch?v=YOUR_VIDEO_ID

# The SRT file will be saved to:  ./subtitles_output/Video_Title.en.srt
```

---

## 📖 All Usage Examples

```bash
# ── Basic ───────────────────────────────────────────────────────────────────

# Single URL (medium model — best balance of speed and accuracy)
python chinese_video_subtitle_generator.py https://youtu.be/XXXX

# Multiple URLs at once
python chinese_video_subtitle_generator.py URL1 URL2 URL3

# ── Model selection ─────────────────────────────────────────────────────────

# Faster but less accurate (good for testing)
python chinese_video_subtitle_generator.py --model small URL

# Best accuracy (requires ~10 GB RAM or 8 GB VRAM)
python chinese_video_subtitle_generator.py --model large-v3 URL

# ── Batch processing ────────────────────────────────────────────────────────

# Read URLs from a text file (one URL per line, # = comment)
python chinese_video_subtitle_generator.py --url-file my_videos.txt

# Skip URLs already processed
python chinese_video_subtitle_generator.py --skip-existing --url-file my_videos.txt

# ── Output control ──────────────────────────────────────────────────────────

# Custom output directory
python chinese_video_subtitle_generator.py --output-dir /home/user/subs URL

# Also download the full MP4 video
python chinese_video_subtitle_generator.py --download-video URL

# Keep the extracted audio WAV file
python chinese_video_subtitle_generator.py --keep-audio URL

# Don't write .meta.json companion files
python chinese_video_subtitle_generator.py --no-json URL

# ── Logging ─────────────────────────────────────────────────────────────────

# Verbose / debug mode (shows Whisper decode stream)
python chinese_video_subtitle_generator.py --verbose URL

# Write full log to a file
python chinese_video_subtitle_generator.py --log-file run.log URL
```

---

## 🔧 Whisper Model Comparison

| Model | Size | RAM | Speed (CPU) | Accuracy |
|---|---|---|---|---|
| `tiny` | 39 MB | ~1 GB | Very fast | Low |
| `base` | 74 MB | ~1 GB | Fast | Moderate |
| `small` | 244 MB | ~2 GB | Medium | Good |
| **`medium`** ✅ | 769 MB | ~5 GB | Slow | **Great** |
| `large-v2` | 1.5 GB | ~10 GB | Very slow | Excellent |
| `large-v3` | 1.5 GB | ~10 GB | Very slow | **Best** |

> **For Chinese content, `medium` is the sweet spot.** Use `large-v3` if you have a GPU.

---

## 📁 Output Files

For a video titled *"学中文 - Learn Chinese"*, running the script produces:

```
subtitles_output/
├── 学中文_-_Learn_Chinese.en.srt        ← The subtitle file (open in VLC!)
└── 学中文_-_Learn_Chinese.meta.json     ← Video metadata (optional)
```

### Sample SRT output

```
1
00:00:01,240 --> 00:00:04,820
Welcome to today's lesson on learning Mandarin Chinese.

2
00:00:05,100 --> 00:00:09,430
Today we will focus on tones and pronunciation basics.

3
00:00:10,000 --> 00:00:14,560
Let's start with the four tones used in standard Mandarin.
```

---

## 🎬 How to Watch with Subtitles

### VLC Media Player (Recommended)
1. Open your video in VLC.
2. Go to **Subtitle → Add Subtitle File…**
3. Select the `.en.srt` file.
4. Enjoy Chinese video with English subtitles! 🎉

### Other players
- **MPC-HC** / **MPC-BE**: Drag the `.srt` onto the video window.
- **mpv**: Place the `.srt` in the same folder as the video with the same filename.
- **PotPlayer**: Drag and drop the `.srt` while playing.

---

## 🛠 How It Works (Pipeline)

```
YouTube URL
    │
    ▼  [yt-dlp]
Best-quality audio stream (WAV)
    │
    ▼  [FFmpeg]
Normalised 16-kHz mono WAV (Whisper's preferred format)
    │
    ▼  [OpenAI Whisper — task="translate"]
Segment list: {start, end, english_text}
    │
    ▼  [Post-processor]
  • Filter empty segments
  • Merge ultra-short segments (< 0.5s)
  • Fix overlapping timestamps
  • Clean Whisper artefacts
  • Word-wrap long lines
    │
    ▼  [SRT Writer]
Professional .srt file (UTF-8 with BOM)
    │
    ▼
 🎉 Done!
```

---

## ⚠️ Troubleshooting

| Problem | Solution |
|---|---|
| `ffmpeg not found` | Install FFmpeg and ensure it's on your system PATH |
| `yt-dlp` fails / 403 error | Update yt-dlp: `pip install -U yt-dlp` |
| Very slow transcription | Use a smaller model (`--model small`) or enable GPU |
| Wrong language detected | Force Chinese: `--source-lang zh` |
| Out of memory | Use smaller model (`--model base` or `--model small`) |
| Subtitles are out of sync | Try `--model medium` or `--model large-v3` for better timing |

---

## 📋 Requirements Summary

- **Python** 3.8 or newer
- **FFmpeg** (system binary)
- **pip packages**: `yt-dlp`, `openai-whisper`, `torch`, `tqdm`, `colorama`

---

## 📜 License

This script is open-source. The underlying tools:
- **yt-dlp** — Unlicense / Public Domain
- **OpenAI Whisper** — MIT License
- **FFmpeg** — LGPL / GPL

---

*Generated by Arena.ai Agent Mode — Chinese SRT Generator v2.0.0*
