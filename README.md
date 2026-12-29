# Agentic Audiobook Studio (v1.0)

Turn `.txt`, `.pdf`, `.epub`, and `.docx` chapters into **synchronized read-along audiobooks**—complete with word-by-word highlighting, click-to-seek playback, multi-voice AI casting, and a chat-directed studio UI.

Built to validate an end-to-end agentic audio workflow locally at **$0 / R0 API cost**, with security guardrails and an offline `pytest` suite covering both document extraction and FastAPI endpoints.

---

## Key Features

- **Read-Along Mode (zero LLM calls):** Extracts chapters, synthesizes neural speech via `edge-tts` (`WordBoundary`), aligns spoken events back to punctuated tokens, and exports an MP3 alongside a millisecond-level `.timing.json` map.
- **Multi-Voice Cast Pipeline:** Two-agent Gemini workflow (`app/agents.py`) featuring a **Casting Director** (builds a Character Bible and locks in the Narrator voice) and a chunked **Scriptwriter** (preserves dialogue verbatim with rolling speaker context and pacing cues), paired with automatic retry/backoff and multi-model failover.
- **Chat-Directed Editing:** Drop files directly into a conversational composer and steer production with plain-English commands (*"What South African voices do you have?"*, *"Switch Maya to Sonia"*, *"Convert this to multi-voice mode"*). Common commands resolve locally without hitting Gemini.
- **Instant Post-Generation Voice Swaps:** Caches extracted text and generated `script.json` to disk so changing a narrator or character only re-synthesizes audio—no re-upload and no extra LLM call.
- **Synchronized Browser Reader:** Smooth `requestAnimationFrame` + binary-search word highlighting, delegated click-to-seek, `0.75x–2x` playback speed, auto-scroll pause on manual scroll, speaker pills in Multi-Voice mode, dark/light theme toggle, `A−` / `A+` font-size controls (`13px–26px`), and a warm sepia reading mode.
- **Upload & Archive Guardrails:** Chunked upload capping, two-stage ZIP header + streaming decompression checks (against oversized or spoofed EPUB/DOCX archives), PDF page-count limits, and early character cutoffs before text joins.

---

## Architecture

```mermaid
flowchart LR
    U[Browser Chat UI<br/>static/index.html] -->|Upload or command| API[FastAPI Backend<br/>app/main.py]
    API --> EX[Guarded Extractors<br/>app/extractors.py]
    EX -->|Read-Along| RA[Read-Along Engine<br/>app/readalong.py]
    EX -->|Multi-Voice| AG[Casting + Script Agents<br/>app/agents.py]
    AG -->|ChapterScript JSON| AU[Multi-Voice Audio + Timings<br/>app/audio.py]
    RA --> OUT[(output/<br/>.mp3 + .timing.json)]
    AU --> OUT
    API <--> CH[Director Router<br/>app/chat.py]
    OUT -->|Stream + highlight| U
```

---

## Tech Stack

| Layer | Tools |
| :--- | :--- |
| **Backend** | Python 3.12, FastAPI, Uvicorn, Pydantic |
| **AI / Orchestration** | `google-genai` (`gemini-3.5-flash-lite` primary with Flash failover chain) |
| **Speech & Audio** | `edge-tts` (`WordBoundary`, 24 kHz mono), `pydub` (linear PCM byte-join), `ffmpeg` |
| **Document Parsing** | `pypdf`, `EbookLib`, `beautifulsoup4`, `python-docx`, stdlib `zipfile`/`zlib` |
| **Frontend** | Single-page HTML/CSS/JS (`requestAnimationFrame`, delegated DOM events, `localStorage`) |
| **Testing** | `pytest`, `httpx` (`TestClient`) — offline unit & API test suite |

---

## Quickstart

### Prerequisites

- **Python 3.12** *(on Python 3.13+, `pydub` requires `audioop-lts`)*
- **`ffmpeg`** on `PATH`:
  - macOS: `brew install ffmpeg`
  - Ubuntu/Debian: `sudo apt-get install ffmpeg`
- A **Gemini API key** (only required for **Multi-Voice Cast** mode and open-ended chapter Q&A)

### Local Setup

```bash
cd audiobook-agent
python3.12 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Add your GEMINI_API_KEY inside .env

uvicorn app.main:app --reload
```

Open **`http://127.0.0.1:8000/`** for the studio UI, or **`http://127.0.0.1:8000/docs`** for interactive OpenAPI docs.

---

## API Endpoints

| Method | Route | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Serves `static/index.html` (`Cache-Control: no-store`) |
| `GET` | `/health` | App status, supported formats, modes, and active upload limits |
| `GET` | `/voices` | Lists available `edge-tts` voices (filterable via `locale_prefix`) |
| `POST` | `/generate` | Uploads a chapter and queues a `readalong` or `multivoice` job |
| `POST` | `/chat` | Handles chat uploads, voice/mode commands, cast queries, and Q&A |
| `POST` | `/jobs/{job_id}/voice` | Swaps the narrator or a character voice from cached text/script |
| `GET` | `/status/{job_id}` | Polls job state, cast, progress counts, and asset URLs |
| `GET` | `/audio/{job_id}` | Streams generated MP3 (`64k` Read-Along / `128k` Multi-Voice) |
| `GET` | `/timing/{job_id}` | Serves word-level `.timing.json` for synchronized highlighting |

---

## Configurable Guardrails (`.env`)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `MAX_UPLOAD_MB` | `10` | Max raw upload size (stream-checked in 1 MiB chunks) |
| `MAX_TEXT_WORDS` | `15000` | Max extracted words per job |
| `MAX_TEXT_CHARS` | `90000` | Max extracted characters per job |
| `MAX_PDF_PAGES` | `60` | Rejects PDFs before parsing pages past the limit |
| `MAX_EXTRACTED_CHARS` | `90000` | Stops PDF/EPUB/DOCX parsing early when exceeded |
| `MAX_ARCHIVE_ENTRIES` | `500` | Max files allowed inside EPUB/DOCX ZIP containers |
| `MAX_ARCHIVE_ENTRY_MB` | `10` | Max uncompressed size of a single archive entry |
| `MAX_ARCHIVE_UNCOMPRESSED_MB` | `40` | Max combined uncompressed size of an archive |
| `MAX_COMPRESSION_RATIO` | `100` | Blocks high-ratio entries larger than 1 MiB |

---

## Running Tests

The test suite runs offline using temporary directories, fake background task recorders, and blocked LLM calls (42 tests covering extractor guardrails, FastAPI limits, and chat command routing):

```bash
pip install -r requirements-dev.txt
python -m pytest -v
```

---

## Project Structure

- `app/main.py` — FastAPI server, upload guardrails, background jobs, and JSON persistence
- `app/extractors.py` — `.txt`, `.pdf`, `.epub`, `.docx` parsing with ZIP and page-limit checks
- `app/readalong.py` — Single-narrator `edge-tts` `WordBoundary` synthesis and linear PCM stitching
- `app/agents.py` — Gemini Casting Director, chunked Scriptwriter, failover chain, and voice catalog
- `app/audio.py` — Multi-voice `edge-tts` synthesis, emotion prosody shifts, and timing alignment
- `app/chat.py` — Deterministic chat command router with Gemini structured-output fallback
- `app/models.py` — Shared Pydantic schemas (`ChapterScript`, `CharacterVoice`, `ScriptLine`)
- `static/index.html` — Chatbot studio UI, word-synced reader, dark/light & sepia themes
- `tests/test_extractors.py` — 24 archive, spoofed-header, PDF limit, and char-cutoff tests
- `tests/test_main.py` — 18 endpoint, `413`/`400` guardrail, and `/chat` command tests

---

## Licensing & Commercial Note

This `v1.0` prototype uses Microsoft's unofficial **`edge-tts`** interface for **$0 local development and testing**; it should not be used to sell commercial audio masters. Before monetizing, swap the TTS transport in `app/readalong.py` and `app/audio.py` to a commercially licensed provider such as **Azure AI Speech Standard (S0)**, which exposes compatible Neural voices and `WordBoundary` timestamps under the same timing schema, and include an AI-voice disclosure in the player UI.

---

## Roadmap

- Automatic chapter splitting for full-book `.epub` and `.pdf` uploads
- Commercial **Azure AI Speech (S0)** provider adapter alongside `edge-tts`
- Persistent database + object storage (replacing local JSON/MP3 files for multi-user hosting)
- Optional EPUB 3 Media Overlays (`.smil`) export
