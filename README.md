# Agentic Audiobook Studio (v1.0)
![CI](https://github.com/zealmangaba-prog/audiobook-agent/actions/workflows/ci.yml/badge.svg)

## Live Demo

- **App:** https://audiobook-agent.onrender.com
- **API Docs:** https://audiobook-agent.onrender.com/docs
- **Health Check:** https://audiobook-agent.onrender.com/health

> **Note on the Free tier:** Hosted on Render Free (`0.1 CPU`, `512 MB RAM`, `$0 / month`). Services typically spin down after ~15 minutes of inactivity, so the first request after a break may take ~30–60 seconds to wake up. Generated MP3 and timing files live on ephemeral container disk (`/app/output`)—download anything you want to keep right after rendering.

## Features
- **Zero-friction Paste Text modal** with an optional title, live word/character counter (`5,000` words / `30,000` chars), and a one-click **Load Sample Story** button so visitors without a file handy can test immediately.

- **Chat-directed studio UI** supporting `.txt`, `.pdf`, `.epub`, and `.docx` uploads across **Auto**, **Read-Along (Free)**, and **Multi-Voice Cast** modes.
- **Word-by-word synced read-along** using `edge-tts` `WordBoundary` timing events and interactive playback controls.
- **Multi-voice script casting** powered by `google-genai` (Gemini Flash) with automatic fallback across configured models on rate-limit or transient errors (`429` / `503`).
- **Regional voice discovery & live edits** directly in chat (for example, switching narrators, assigning British or South African voices, or requesting chapter summaries).
- **Defense-in-depth ingestion guardrails** with multi-stage ZIP/archive validation and configurable upload, page, word, and character limits.

## Architecture & Disk-Streaming `ffmpeg` Pipeline

Running audio synthesis on a **512 MB RAM** container creates a classic memory bottleneck: uncompressed 24 kHz, 16-bit mono PCM takes **~2.88 MB/min** (`~173 MB/hour`). Collecting synthesized chunks in memory and calling `b"".join()` briefly holds **~2× the PCM buffer at once** (~192 MB peak for ~5,000 words, ~384 MB for ~10,000 words, and ~576 MB for ~15,000 words), pushing longer chapters toward out-of-memory restarts on 512 MB instances.

To keep peak memory usage roughly flat regardless of chapter length, both synthesis pipelines stream audio straight to disk instead of buffering full chapters in RAM:

1. **Incremental PCM writes:** Each normalized 24 kHz, 16-bit mono clip (`48 bytes/ms`) and inter-line silence (`b"\x00"` bytes) is appended directly to a temporary `.pcm` file created with `tempfile.mkstemp`.
2. **Direct `ffmpeg` encoding from disk:**
   - **Read-Along (`app/readalong.py`):** `encode_pcm_to_mp3()` encodes the temp `.pcm` file directly via `ffmpeg` (`-f s16le -ar 24000 -ac 1`, `libmp3lame`, `64k` bitrate).
   - **Multi-Voice (`app/audio.py`):** `_stitch_clips()` tracks peak sample amplitude during streaming and passes it to `_encode_pcm_to_mp3()`, applying single-pass `ffmpeg` `volume` normalization (matching `-1.0 dBFS` headroom), ID3 metadata tags (`title`, `artist`), and `libmp3lame` encoding at `128k`.
3. **Byte-derived timing & cleanup:** Timing JSON payloads compute `duration_ms` from `total_pcm_bytes // BYTES_PER_MS` rather than holding an `AudioSegment` in memory, and `finally:` blocks delete temporary `.pcm` files on both success and failure.

**Trade-off:** Memory stays flat, while longer jobs trade RAM for temporary disk usage (~2.88 MB per minute of audio during rendering) and sequential synthesis time on shared `0.1 CPU`.

## Environment Variables & Guardrails

| Variable | Code Default | Render Free Setting | Purpose |
| :--- | :--- | :--- | :--- |
| `GEMINI_API_KEY` | — | Set in Render | Required for Multi-Voice Cast and open-ended chat Q&A |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | `gemini-3.5-flash-lite` | Primary Gemini model |
| `GEMINI_FALLBACK_MODELS` | Configured chain | `gemini-3.5-flash,gemini-3.1-flash-lite,gemini-2.5-flash,gemini-2.5-flash-lite` | Failover sequence on `429` / `503` responses |
| `GEMINI_CHUNK_PAUSE` | `0.75` | `0.75` | Delay (seconds) between scriptwriter calls |
| `GEMINI_MAX_ATTEMPTS` | `2` | `2` | Retries per model before falling back |
| `MAX_UPLOAD_MB` | `10` | `10` | Maximum uploaded file size |
| `MAX_TEXT_WORDS` | `10000` | `5000` | Keeps Free-tier demo jobs responsive |
| `MAX_TEXT_CHARS` | `90000` | `30000` | Caps input text length |
| `MAX_EXTRACTED_CHARS` | `90000` | `30000` | Stops PDF/EPUB/DOCX parsing early |
| `MAX_PDF_PAGES` | `60` | `30`–`40` | Bounds PDF CPU parsing time |

## Deployment & Testing

- **Test suite:** **52 automated `pytest` tests** — 42 backend, ingestion-guardrail, and chat-command tests; 4 offline `ffmpeg`/`ffprobe` stitching regression tests in `tests/test_audio_stitching.py`; and 6 Paste Text modal tests in `tests/test_paste_modal.py` (4 Python/FastAPI HTML, DOM ID, CSS, and route checks, plus 2 Node.js syntax and mocked-DOM behavior checks). Locally, the 2 Node.js checks are skipped if `node` is not installed; GitHub Actions CI installs both `ffmpeg` and Node.js to execute all 52 tests.

- **Container:** Built from `Dockerfile` with `ffmpeg`, non-root `appuser` execution, and `--workers 1` (keeping in-memory job status consistent across `/generate`, `/chat`, and `/status/{job_id}`).
- **Render setup:** GitHub-connected Docker Web Service with **Health Check Path** set to `/health` (Render injects `PORT` automatically).
- **Test suite:** **46 automated `pytest` tests**—42 covering ingestion guardrails, API limits, and chat commands, plus 4 offline `ffmpeg`/`ffprobe` regression tests in `tests/test_audio_stitching.py` verifying Multi-Voice stitching, duration/ID3 metadata accuracy, empty-clip rejection, and temp `.pcm` cleanup on both success and failure.

```bash
python -m pytest -v
```

## Known Production Considerations

- **Unofficial `edge-tts` endpoint:** Free prototyping works well on `edge-tts`, though shared cloud IPs can occasionally be throttled by Microsoft. Swapping in a licensed TTS provider (such as Azure AI Speech) behind a provider adapter is the recommended path for commercial workloads.
- **Persistent storage:** Moving generated audio and job metadata from local `/app/output` disk and in-
