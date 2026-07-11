# Chinese YouTube → English SRT Subtitle Generator

A Python 3 script that downloads Chinese YouTube videos, transcribes the speech with **OpenAI Whisper** (running locally), translates it to English, and writes a professional `.srt` subtitle file.

**No API key required.** Everything runs on your machine.

---

## Table of Contents

- [What It Does](#what-it-does)
- [Project Files](#project-files)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Recommended Commands (Resource Limits)](#recommended-commands-resource-limits)
- [Step-by-Step Usage Guide](#step-by-step-usage-guide)
- [All Command-Line Options](#all-command-line-options)
- [Common Workflows](#common-workflows)
- [YouTube Login / Bot Check Fix](#youtube-login--bot-check-fix)
- [Whisper Model Guide](#whisper-model-guide)
- [GPU Acceleration (Optional)](#gpu-acceleration-optional)
- [Output Files](#output-files)
- [How to Watch with Subtitles](#how-to-watch-with-subtitles)
- [How It Works (Pipeline)](#how-it-works-pipeline)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## What It Does

Given a YouTube URL (or a local audio/video file), the script:

1. **Downloads** the best-quality audio stream via `yt-dlp` (or reads a local file)
2. **Normalises** the audio to 16 kHz mono WAV using FFmpeg (Whisper's preferred format)
3. **Transcribes + translates** Chinese speech to English using Whisper (`task="translate"`)
4. **Post-processes** segments (merges short blocks, fixes timestamps, wraps long lines)
5. **Writes** a UTF-8 `.srt` subtitle file to `./subtitles_output/`

Optionally it can also download the full MP4 video, keep the extracted audio, and save metadata as JSON.

---

## Project Files

| File | Purpose |
|---|---|
| `chinese_video_subtitle_generator.py` | Main script — run this |
| `requirements_srt_generator.txt` | Python package dependencies |
| `README_srt_generator.md` | This documentation |
| `subtitles_output/` | Default output folder (created automatically) |

---

## Requirements

| Requirement | Notes |
|---|---|
| **Python 3.8+** | Python 3.10+ recommended |
| **FFmpeg** | System binary — not installable via pip |
| **Internet** | Needed to download YouTube audio (unless using `--local-audio`) |
| **~5 GB RAM** | For the default `medium` Whisper model |
| **NVIDIA GPU** | Optional — makes transcription much faster |

**Python packages** (installed via pip):

- `yt-dlp` — YouTube downloader
- `openai-whisper` — local speech-to-text + translation
- `torch` — PyTorch (Whisper backend)
- `tqdm`, `colorama` — progress bars and coloured output
- `bgutil-ytdlp-pot-provider` — optional, helps with YouTube bot checks

---

## Installation

### 1. Clone or download the project

```bash
cd video-sub-genrator
```

### 2. Create a virtual environment (recommended)

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate

# Windows (Command Prompt)
python -m venv .venv
.venv\Scripts\activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

### 3. Install Python dependencies

```bash
pip install -r requirements_srt_generator.txt
```

### 4. Install FFmpeg

```bash
# Ubuntu / Debian
sudo apt update && sudo apt install ffmpeg

# macOS (Homebrew)
brew install ffmpeg

# Windows
# Download from https://ffmpeg.org/download.html
# Extract and add the bin/ folder to your system PATH
```

### 5. Verify installation

```bash
python chinese_video_subtitle_generator.py --version
ffmpeg -version
```

You should see `chinese_video_subtitle_generator 2.0.0` and FFmpeg version info.

---

## Quick Start

```bash
# Activate venv if not already active
source .venv/bin/activate

# Generate English subtitles for one YouTube video
# (balanced resource mode is ON by default — other apps stay responsive)
python chinese_video_subtitle_generator.py \
  --cookies-from-browser chrome \
  "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"
```

**Output:** `./subtitles_output/Video_Title.en.srt`

If YouTube shows a bot/login error, see [YouTube Login / Bot Check Fix](#youtube-login--bot-check-fix).

For local files or fine-grained resource control, see [Recommended Commands](#recommended-commands-resource-limits).

---

## Recommended Commands (Resource Limits)

Whisper and PyTorch can use **all CPU cores and GPU memory** if left unchecked, which may freeze browsers and other apps. The script now caps resources automatically.

**Default mode is `balanced`** — you do not need extra flags for everyday use. On startup the script prints the active limits (CPU threads, core pinning, nice level, GPU VRAM cap).

### Recommended — default (multitasking on your PC)

Use this when you want subtitles generated **while still using Chrome, VS Code, etc.**

```bash
source .venv/bin/activate

# YouTube video
python chinese_video_subtitle_generator.py \
  --cookies-from-browser chrome \
  "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"

# Local video/audio file
python chinese_video_subtitle_generator.py \
  --local-audio /path/to/my_video.mp4 \
  --local-title My_Video
```

What `balanced` does (automatic):

| Limit | Typical value | Purpose |
|---|---|---|
| CPU threads | Half your cores (max 4) | Caps PyTorch / BLAS / Numba |
| CPU core pinning | First N cores only | Leaves other cores for OS & apps |
| Process priority | `nice +10` | Lower priority vs other programs |
| GPU VRAM cap | 75% | Leaves VRAM for desktop / GPU apps |
| FFmpeg threads | Matches CPU limit | Lighter audio conversion |

### Recommended — gentlest (keep machine fully responsive)

Use when you are **actively working** and want almost zero impact on the rest of the system.

```bash
python chinese_video_subtitle_generator.py \
  --resource-mode background \
  --local-audio /path/to/my_video.mp4
```

Or for YouTube:

```bash
python chinese_video_subtitle_generator.py \
  --resource-mode background \
  --cookies-from-browser chrome \
  "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"
```

### Recommended — max speed (nothing else important running)

Use when the machine is **dedicated to this job** and you want the fastest transcription.

```bash
python chinese_video_subtitle_generator.py \
  --resource-mode full \
  --cookies-from-browser chrome \
  "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"
```

### Recommended — leave GPU completely free

Use CPU-only Whisper so **games, video editors, or other GPU apps** are unaffected.

```bash
python chinese_video_subtitle_generator.py \
  --device cpu \
  --local-audio /path/to/my_video.mp4
```

Slower than GPU, but the graphics card stays 100% available to other software.

### Recommended — manual fine-tuning

Override individual limits when you know your hardware:

```bash
python chinese_video_subtitle_generator.py \
  --cpu-threads 2 \
  --cpu-cores 2 \
  --nice 15 \
  --gpu-memory-fraction 0.5 \
  --local-audio /path/to/my_video.mp4
```

| Flag | Description |
|---|---|
| `--resource-mode {balanced,background,full}` | Preset bundle (default: `balanced`) |
| `--cpu-threads N` | Max threads for PyTorch / BLAS / Numba (`0` = auto) |
| `--ffmpeg-threads N` | FFmpeg encoder threads (`0` = match CPU threads) |
| `--cpu-cores N` | Pin process to first N CPU cores (`0` = auto) |
| `--nice N` | Lower CPU priority `0–19` (higher = gentler) |
| `--gpu-memory-fraction F` | Cap GPU VRAM `0.1–1.0` |
| `--device {auto,cuda,cpu}` | Whisper device (`auto` uses GPU if available) |

---

## Step-by-Step Usage Guide

### Example 1 — Single video (default settings)

```bash
python chinese_video_subtitle_generator.py \
  "https://www.youtube.com/watch?v=2KH0Cba5IVw"
```

- Uses the `medium` Whisper model (good balance of speed and accuracy)
- Saves subtitles to `./subtitles_output/`
- Detects Chinese (`zh`) as the source language

### Example 2 — Download video + subtitles together

```bash
python chinese_video_subtitle_generator.py \
  --download-video \
  --cookies-from-browser chrome \
  "https://www.youtube.com/watch?v=2KH0Cba5IVw"
```

Produces both:
- `Video_Title.en.srt` — English subtitles
- `Video_Title.mp4` — full video file

### Example 3 — Process a local file (no YouTube needed)

If you already have the video or audio on disk:

```bash
python chinese_video_subtitle_generator.py \
  --local-audio /path/to/my_video.mp4 \
  --local-title My_Video \
  --model medium
```

Supported formats: any audio/video FFmpeg can read (`.mp3`, `.mp4`, `.mkv`, `.wav`, etc.)

### Example 4 — Batch process many videos

Create a text file `urls.txt`:

```text
# Chinese lesson videos — one URL per line
https://www.youtube.com/watch?v=VIDEO_ID_1
https://www.youtube.com/watch?v=VIDEO_ID_2
https://youtu.be/VIDEO_ID_3
```

Run:

```bash
python chinese_video_subtitle_generator.py \
  --url-file urls.txt \
  --cookies-from-browser chrome \
  --skip-existing \
  --output-dir ./my_subtitles
```

- `--skip-existing` skips videos that already have an `.srt` in the output folder
- Useful for resuming interrupted batch jobs

### Example 5 — Fast test run (small model)

```bash
python chinese_video_subtitle_generator.py \
  --model tiny \
  --cookies-from-browser chrome \
  "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"
```

Good for checking that everything works before running a long job with `medium` or `large-v3`.

---

## All Command-Line Options

Run `python chinese_video_subtitle_generator.py --help` for the full list.

### Input

| Option | Short | Default | Description |
|---|---|---|---|
| `URL` | — | — | One or more YouTube URLs (positional arguments) |
| `--url-file FILE` | `-f` | — | Text file with one URL per line (`#` = comment) |
| `--local-audio FILE` | — | — | Process a local audio/video file instead of YouTube |
| `--local-title TITLE` | — | filename | Custom output name when using `--local-audio` |

> `--local-audio` cannot be combined with URL inputs.

### YouTube Download

| Option | Default | Description |
|---|---|---|
| `--cookies FILE` | — | Path to a Netscape `cookies.txt` exported while logged into YouTube |
| `--cookies-from-browser BROWSER` | — | Read cookies from browser: `chrome`, `firefox`, `edge`, `brave`, etc. |
| `--proxy URL` | — | Proxy for yt-dlp, e.g. `socks5://127.0.0.1:1080` |

### Whisper Model

| Option | Short | Default | Description |
|---|---|---|---|
| `--model MODEL` | `-m` | `medium` | Whisper model: `tiny`, `base`, `small`, `medium`, `large`, `large-v2`, `large-v3` |
| `--source-lang LANG` | `-l` | `zh` | Source language hint. Use `zh` for Chinese. Use `auto` to let Whisper detect. |

### Output

| Option | Short | Default | Description |
|---|---|---|---|
| `--output-dir DIR` | `-o` | `./subtitles_output` | Folder for `.srt`, `.mp4`, and `.json` files |
| `--download-video` | — | off | Also download the full MP4 video |
| `--keep-audio` | — | off | Keep the extracted WAV audio after processing |
| `--no-json` | — | off | Skip writing companion `.meta.json` files |

### Processing

| Option | Short | Default | Description |
|---|---|---|---|
| `--skip-existing` | — | off | Skip URLs that already have an `.en.srt` in the output dir |
| `--log-file FILE` | — | — | Write full log to a file in addition to terminal output |
| `--verbose` | `-v` | off | Enable debug logging (includes Whisper decode details) |
| `--version` | — | — | Print version and exit |

### Resource limits (prevent system freeze)

| Option | Default | Description |
|---|---|---|
| `--resource-mode MODE` | `balanced` | Preset: `balanced` (default), `background` (gentlest), or `full` (max speed) |
| `--cpu-threads N` | auto | Max CPU threads for PyTorch / BLAS / Numba (`0` = from mode) |
| `--ffmpeg-threads N` | auto | FFmpeg encoder threads (`0` = match CPU threads) |
| `--cpu-cores N` | auto | Pin process to first N CPU cores (`0` = from mode) |
| `--nice N` | auto | Process nice level `0–19` (higher = lower CPU priority) |
| `--gpu-memory-fraction F` | auto | Cap GPU VRAM `0.1–1.0` (from mode if omitted) |
| `--device {auto,cuda,cpu}` | `auto` | Whisper device; `cpu` leaves GPU free for other apps |

See [Recommended Commands](#recommended-commands-resource-limits) for copy-paste examples.

---

## Common Workflows

### Workflow A — Best quality subtitles

```bash
python chinese_video_subtitle_generator.py \
  --model large-v3 \
  --cookies-from-browser chrome \
  --output-dir ./subtitles \
  "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"
```

Use when accuracy matters and you have enough RAM/VRAM (~10 GB).

### Workflow B — Subtitles + video for offline viewing

```bash
python chinese_video_subtitle_generator.py \
  --download-video \
  --cookies-from-browser chrome \
  --model medium \
  "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"
```

Then open the `.mp4` in VLC and load the `.en.srt` file (see [How to Watch](#how-to-watch-with-subtitles)).

### Workflow C — Large batch with resume support

```bash
python chinese_video_subtitle_generator.py \
  --url-file urls.txt \
  --skip-existing \
  --cookies-from-browser chrome \
  --log-file batch.log \
  --model medium
```

If the job stops halfway, re-run the same command — already-finished videos are skipped.

### Workflow D — Local file only (no internet)

```bash
python chinese_video_subtitle_generator.py \
  --local-audio downloaded_video.mp4 \
  --local-title My_Chinese_Lesson \
  --model medium \
  --output-dir ./subtitles
```

### Workflow E — Multitasking (recommended while using other apps)

```bash
python chinese_video_subtitle_generator.py \
  --resource-mode balanced \
  --cookies-from-browser chrome \
  --model medium \
  "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"
```

Default mode — caps CPU/GPU so browsers and IDE stay smooth. Same as omitting `--resource-mode`.

### Workflow F — Background / low impact

```bash
python chinese_video_subtitle_generator.py \
  --resource-mode background \
  --local-audio downloaded_video.mp4 \
  --model medium
```

Gentlest preset — use when you need the machine fully responsive during transcription.

### Workflow G — Cantonese or mixed Chinese

```bash
python chinese_video_subtitle_generator.py \
  --source-lang zh \
  --model medium \
  --cookies-from-browser chrome \
  "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"
```

Whisper handles Mandarin and Cantonese under the `zh` language code.

---

## YouTube Login / Bot Check Fix

If you see:

```
Sign in to confirm you're not a bot
```

YouTube is blocking anonymous downloads from your IP. This is common on VPNs, cloud servers, and some home networks. **Fix it by passing browser cookies.**

### Running on a VPS / cloud server (your case)

On a VPS like `hostasia-vps`, **`--cookies-from-browser chrome` will NOT work** — there is no browser logged into YouTube on the server.

You must **export cookies on your PC** and **upload them to the VPS**:

**Step 1 — On your PC (Windows/Mac/Linux with a browser):**

1. Install the browser extension **[Get cookies.txt LOCALLY](https://chromewebstore.google.com/detail/get-cookiestxt-locally/cclelndahbckbenkjhflpdbgdldlbecc)**
2. Open Chrome/Firefox and **log into YouTube**
3. Go to `https://www.youtube.com` (homepage)
4. Click the extension icon → **Export** → save as `cookies.txt`

**Step 2 — Upload cookies.txt to your VPS:**

```bash
# Run this on your PC (replace with your VPS IP/hostname)
scp cookies.txt root@YOUR_VPS_IP:~/Desktop/video-sub-genrator/cookies.txt
```

**Step 3 — Run the script on the VPS with cookies:**

```bash
cd ~/Desktop/video-sub-genrator
source .venv/bin/activate

python chinese_video_subtitle_generator.py \
  --cookies cookies.txt \
  --download-video \
  --model medium \
  "https://www.youtube.com/watch?v=2KH0Cba5IVw"
```

> Cookies expire after a few hours/days. If downloads fail again, re-export fresh cookies from your PC.

**Alternative for VPS — download locally, process on server:**

```bash
# On your PC — download the video
yt-dlp -o video.mp4 "https://www.youtube.com/watch?v=2KH0Cba5IVw"

# Upload to VPS
scp video.mp4 root@YOUR_VPS_IP:~/Desktop/video-sub-genrator/

# On VPS — generate subtitles from local file (no YouTube needed)
python chinese_video_subtitle_generator.py \
  --local-audio video.mp4 \
  --local-title My_Video \
  --model medium
```

---

### Method 1 — Read cookies from browser (local PC only)

Make sure you are **logged into YouTube** in your browser, then:

```bash
python chinese_video_subtitle_generator.py \
  --cookies-from-browser chrome \
  "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"
```

Supported browsers: `chrome`, `firefox`, `edge`, `brave`, `chromium`, `opera`, `safari`.

**Windows tip:** Close Chrome completely before running if you get a cookie database lock error.

### Method 2 — Export cookies.txt manually

1. Install the browser extension **[Get cookies.txt LOCALLY](https://chromewebstore.google.com/detail/get-cookiestxt-locally/cclelndahbckbenkjhflpdbgdldlbecc)** (Chrome/Firefox)
2. Log into **YouTube** in your browser
3. Go to `https://www.youtube.com`
4. Click the extension → **Export** → save as `cookies.txt`
5. Run:

```bash
python chinese_video_subtitle_generator.py \
  --cookies cookies.txt \
  "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"
```

> **Important:** Export cookies while on the YouTube homepage. Cookies expire quickly — re-export if downloads start failing again.

### Method 3 — PO Token server (optional, advanced)

For stubborn bot checks, run the [bgutil PO Token provider](https://github.com/Brainicism/bgutil-ytdlp-pot-provider):

```bash
docker run -d -p 4416:4416 brainicism/bgutil-ytdlp-pot-provider
```

Then run the script normally (with cookies if still needed):

```bash
python chinese_video_subtitle_generator.py \
  --cookies-from-browser chrome \
  "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"
```

---

## Whisper Model Guide

| Model | Size | RAM needed | Speed (CPU) | Accuracy | Recommended for |
|---|---|---|---|---|---|
| `tiny` | 39 MB | ~1 GB | Very fast | Low | Quick tests only |
| `base` | 74 MB | ~1 GB | Fast | Moderate | Low-resource machines |
| `small` | 244 MB | ~2 GB | Medium | Good | Faster production runs |
| **`medium`** ✅ | 769 MB | ~5 GB | Slow | **Great** | **Default — best balance** |
| `large-v2` | 1.5 GB | ~10 GB | Very slow | Excellent | High accuracy |
| `large-v3` | 1.5 GB | ~10 GB | Very slow | **Best** | Best quality (use with GPU) |

**Recommendation for Chinese content:**

- Everyday use → `--model medium`
- Best accuracy → `--model large-v3` (ideally with GPU)
- Quick test → `--model tiny` or `--model small`

---

## GPU Acceleration (Optional)

Whisper automatically uses NVIDIA CUDA if available. No extra flags needed.

To install the GPU version of PyTorch:

```bash
pip uninstall torch -y
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Replace `cu121` with your CUDA version if different. Check [PyTorch install guide](https://pytorch.org/get-started/locally/) for details.

When GPU is detected, the script prints:

```
GPU detected: NVIDIA GeForce RTX ... — using CUDA
```

---

## Output Files

For a video titled *"学中文 - Learn Chinese"*, running with default settings produces:

```
subtitles_output/
├── 学中文_-_Learn_Chinese.en.srt       ← Subtitle file (open in VLC)
└── 学中文_-_Learn_Chinese.meta.json    ← Video metadata + stats
```

With `--download-video`:

```
subtitles_output/
├── 学中文_-_Learn_Chinese.en.srt
├── 学中文_-_Learn_Chinese.meta.json
└── 学中文_-_Learn_Chinese.mp4          ← Full video
```

With `--keep-audio`:

```
subtitles_output/
├── 学中文_-_Learn_Chinese.en.srt
├── 学中文_-_Learn_Chinese.meta.json
└── 学中文_-_Learn_Chinese.wav          ← Extracted audio
```

### Sample SRT output

```srt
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

### Metadata JSON (`.meta.json`)

Contains video title, URL, upload info, and subtitle statistics (block count, average duration). Useful for automation pipelines.

---

## How to Watch with Subtitles

### VLC Media Player (recommended)

1. Open the downloaded `.mp4` in VLC (or stream the YouTube video separately)
2. Go to **Subtitle → Add Subtitle File…**
3. Select the `.en.srt` file from `subtitles_output/`
4. Subtitles appear automatically

**Tip:** Rename the `.srt` to match the video filename exactly and place both in the same folder — VLC loads them automatically.

### Other players

| Player | How to load subtitles |
|---|---|
| **mpv** | Place `.srt` next to video with the same name, or drag `.srt` onto window |
| **MPC-HC / MPC-BE** | Drag `.srt` onto the video window |
| **PotPlayer** | Drag and drop `.srt` while playing |
| **Windows Media Player** | Right-click → **Lyrics, captions, and subtitles → On** if named correctly |

---

## How It Works (Pipeline)

```
YouTube URL  (or local audio/video file)
    │
    ▼  [yt-dlp]
Best-quality audio stream (WAV)
    │
    ▼  [FFmpeg]
Normalised 16-kHz mono WAV
    │
    ▼  [OpenAI Whisper — task="translate"]
Chinese speech → English text with timestamps
    │
    ▼  [Post-processor]
  • Remove empty segments
  • Merge ultra-short segments (< 0.5 s)
  • Fix overlapping timestamps
  • Clean Whisper artefacts
  • Word-wrap long lines (max 80 chars, 2 lines)
    │
    ▼  [SRT Writer]
Professional .srt file (UTF-8 with BOM)
    │
    ▼
Done — open in any media player
```

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `ffmpeg not found` | Install FFmpeg and ensure it is on your PATH. Run `ffmpeg -version` to verify. |
| `yt-dlp` fails / 403 error | Update: `pip install -U yt-dlp`. Then add `--cookies-from-browser chrome`. |
| **Sign in to confirm you're not a bot** | Pass cookies: `--cookies-from-browser chrome` or `--cookies cookies.txt`. See [YouTube Login / Bot Check Fix](#youtube-login--bot-check-fix). |
| Cookie database locked (Windows) | Close all browser windows completely, then retry. |
| Cookies expire quickly | Re-export `cookies.txt` from YouTube homepage while logged in. |
| Very slow transcription | Use `--model small` or enable GPU. CPU with `medium` can take several minutes per video. |
| **PC lags / other apps freeze** | Use default `--resource-mode balanced`, or `--resource-mode background`. For zero GPU impact add `--device cpu`. See [Recommended Commands](#recommended-commands-resource-limits). |
| Out of memory | Switch to `--model base` or `--model small`. Close other applications. Lower `--gpu-memory-fraction` (e.g. `0.5`). |
| Wrong language detected | Force Chinese: `--source-lang zh`. Or use `--source-lang auto` to auto-detect. |
| Subtitles out of sync | Use `--model medium` or `--model large-v3` for better timestamp accuracy. |
| Empty / no subtitles | Video may have no speech, or audio is too quiet. Check with `--verbose`. |
| Test without YouTube | Use `--local-audio /path/to/file.mp3` on a file you already have. |
| `No module named whisper` | Run `pip install -r requirements_srt_generator.txt` inside your activated venv. |

### Getting help

Run with `--verbose` and `--log-file debug.log` to capture full output:

```bash
python chinese_video_subtitle_generator.py \
  --verbose \
  --log-file debug.log \
  --cookies-from-browser chrome \
  "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"
```

Share `debug.log` when reporting issues.

---

## License

This script is open-source. The underlying tools:

- **yt-dlp** — Unlicense / Public Domain
- **OpenAI Whisper** — MIT License
- **FFmpeg** — LGPL / GPL

---

*Chinese SRT Generator v2.0.0*
