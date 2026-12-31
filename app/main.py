import asyncio
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
from .azure_tts import is_azure_provider, list_voices_azure_async
import edge_tts
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from dotenv import load_dotenv

load_dotenv()

from app.agents import (
    VOICE_CATALOG,
    override_character_voice,
    run_casting_and_script_agents,
)
from app.audio import synthesize_and_stitch
from app.chat import (
    decide_chat_action,
    filter_voices,
    match_voice,
    parse_upload_intent,
)
from app.extractors import SUPPORTED_EXTENSIONS, extract_text_from_upload
from app.models import ChapterScript
from app.readalong import DEFAULT_VOICE, synthesize_readalong_chapter

app = FastAPI(title="Agentic Audiobook Studio")

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "output"
STATIC_DIR = BASE_DIR / "static"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

JOB_ID_RE = re.compile(r"^[a-f0-9]{8,32}$")
PREFERRED_LOCALES = ("en-ZA", "en-GB", "en-US", "en-AU", "en-CA")

# Upload guardrails (override anytime via environment variables)
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
MAX_TEXT_WORDS = int(os.getenv("MAX_TEXT_WORDS", "15000"))
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", "90000"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:5501",
        "http://localhost:5501",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

jobs: Dict[str, Dict[str, Any]] = {}
_voice_cache: Dict[str, List[Dict[str, str]]] = {}


class VoiceSwitchRequest(BaseModel):
    voice: str
    character: str = "Narrator"


class _FileTooLargeError(ValueError):
    pass


async def _read_upload_bounded(
    upload: UploadFile, max_bytes: Optional[int] = None
) -> bytes:
    """Reads an UploadFile in 1 MiB chunks and aborts once max_bytes is exceeded."""
    limit = MAX_UPLOAD_BYTES if max_bytes is None else max_bytes
    chunks: List[bytes] = []
    total = 0
    chunk_size = 1024 * 1024
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise _FileTooLargeError(
                f"File exceeds the {MAX_UPLOAD_MB:g} MB upload limit. "
                "Please upload one chapter or a smaller excerpt."
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _validate_text_length(raw_text: str) -> str:
    """Enforces character and word limits for single-chapter synthesis."""
    char_count = len(raw_text)
    if char_count > MAX_TEXT_CHARS:
        raise ValueError(
            f"Extracted text is too long ({char_count:,} chars; max {MAX_TEXT_CHARS:,}). "
            "Please upload one chapter at a time."
        )
    word_count = len(raw_text.split())
    if word_count > MAX_TEXT_WORDS:
        raise ValueError(
            f"Extracted text has {word_count:,} words (max {MAX_TEXT_WORDS:,} per job). "
            "Please split the document into chapters and upload one at a time."
        )
    return raw_text


def _validate_job_id(job_id: str) -> str:
    if not JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID format.")
    return job_id


def _save_job(job: Dict[str, Any]) -> None:
    job_id = job["job_id"]
    jobs[job_id] = job
    meta_path = OUTPUT_DIR / f"{job_id}.meta.json"
    meta_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_job(job_id: str) -> Dict[str, Any]:
    _validate_job_id(job_id)
    if job_id in jobs:
        return jobs[job_id]
    meta_path = OUTPUT_DIR / f"{job_id}.meta.json"
    if meta_path.exists():
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        jobs[job_id] = data
        return data
    raise HTTPException(status_code=404, detail="Job not found.")


def _locale_sort_key(locale: str, voice_id: str) -> Any:
    rank = PREFERRED_LOCALES.index(locale) if locale in PREFERRED_LOCALES else len(PREFERRED_LOCALES)
    return (rank, locale, voice_id)


def _fallback_voices() -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    for vid, meta in VOICE_CATALOG.items():
        parts = vid.split("-")
        locale = f"{parts[0]}-{parts[1]}" if len(parts) >= 3 else "en-US"
        gender = meta.get("gender", "").capitalize()
        friendly = vid.replace("Neural", "").replace(f"{locale}-", "")
        items.append(
            {
                "id": vid,
                "locale": locale,
                "gender": gender,
                "label": f"{friendly} — {locale} ({gender})",
            }
        )
    items.sort(key=lambda item: _locale_sort_key(item["locale"], item["id"]))
    return items


async def _get_voices(locale_prefix: str = "en-") -> List[Dict[str, str]]:
    provider = "azure" if is_azure_provider() else "edge"
    cache_key = locale_prefix if provider == "edge" else f"azure:{locale_prefix}"

    if cache_key in _voice_cache and _voice_cache[cache_key]:
        return _voice_cache[cache_key]

    try:
        voices = (
            await list_voices_azure_async()
            if provider == "azure"
            else await edge_tts.list_voices()
        )
        filtered: List[Dict[str, str]] = []
        for v in voices:
            locale = v.get("Locale", "")
            if locale_prefix and not locale.startswith(locale_prefix):
                continue
            short_name = v.get("ShortName", "")
            gender = v.get("Gender", "")
            friendly = short_name.replace("Neural", "").replace(f"{locale}-", "")
            filtered.append(
                {
                    "id": short_name,
                    "locale": locale,
                    "gender": gender,
                    "label": f"{friendly} — {locale} ({gender})",
                }
            )
        filtered.sort(key=lambda item: _locale_sort_key(item["locale"], item["id"]))
        if filtered:
            _voice_cache[cache_key] = filtered
            return filtered
    except Exception:
        pass

    return _fallback_voices()



def process_readalong_job(job_id: str, raw_text: str, narrator_voice: str) -> None:
    job = jobs[job_id]
    try:
        job["mode"] = "readalong"
        job["status"] = "synthesizing_audio"
        job["narrator_voice"] = narrator_voice
        job["progress_done"] = 0
        job["progress_total"] = 0
        job["error"] = None
        job["cast"] = [
            {
                "name": "Narrator",
                "voice_id": narrator_voice,
                "voice": narrator_voice,
                "role": "Read-Along Voice (edge-tts)",
            }
        ]
        _save_job(job)

        def on_progress(done: int, total: int) -> None:
            job["progress_done"] = done
            job["progress_total"] = total
            _save_job(job)

        audio_path = OUTPUT_DIR / f"{job_id}.mp3"
        timing_path = OUTPUT_DIR / f"{job_id}.timing.json"
        title = Path(job.get("filename", "Chapter")).stem.replace("_", " ").replace("-", " ")

        timing = asyncio.run(
            synthesize_readalong_chapter(
                raw_text=raw_text,
                voice=narrator_voice,
                audio_out_path=audio_path,
                timing_out_path=timing_path,
                title=title,
                on_progress=on_progress,
            )
        )

        version = int(job.get("version", 0)) + 1
        job["version"] = version
        job["chapter_title"] = timing["title"]
        job["word_count"] = timing["word_count"]
        job["line_count"] = timing["paragraph_count"]
        job["duration_ms"] = timing["duration_ms"]
        job["audio_url"] = f"/audio/{job_id}?v={version}"
        job["timing_url"] = f"/timing/{job_id}?v={version}"
        job["status"] = "completed"
        _save_job(job)
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
        _save_job(job)


def _finish_multivoice_render(job: Dict[str, Any], script: ChapterScript) -> None:
    job_id = job["job_id"]
    script_path = OUTPUT_DIR / f"{job_id}.script.json"
    script_path.write_text(script.model_dump_json(indent=2), encoding="utf-8")

    narrator = next(
        (c.voice_id for c in script.characters if c.name.casefold() == "narrator"),
        None,
    )
    job["mode"] = "multivoice"
    job["chapter_title"] = script.chapter_title
    job["cast"] = [c.model_dump() for c in script.characters]
    job["line_count"] = len(script.lines)
    job["narrator_voice"] = narrator
    job["progress_done"] = 0
    job["progress_total"] = 0
    job["status"] = "synthesizing_audio"
    _save_job(job)

    audio_path = OUTPUT_DIR / f"{job_id}.mp3"
    timing_path = OUTPUT_DIR / f"{job_id}.timing.json"
    synthesize_and_stitch(script, audio_path, timing_output_path=timing_path)

    timing = json.loads(timing_path.read_text(encoding="utf-8"))
    version = int(job.get("version", 0)) + 1
    job["version"] = version
    job["word_count"] = timing["word_count"]
    job["duration_ms"] = timing["duration_ms"]
    job["audio_url"] = f"/audio/{job_id}?v={version}"
    job["timing_url"] = f"/timing/{job_id}?v={version}"
    job["status"] = "completed"
    _save_job(job)


def process_multivoice_job(
    job_id: str,
    raw_text: str,
    narrator_voice: Optional[str] = None,
) -> None:
    job = jobs[job_id]
    try:
        job["mode"] = "multivoice"
        job["status"] = "casting_and_scripting"
        job["cast"] = []
        job["progress_done"] = 0
        job["progress_total"] = 0
        job["error"] = None
        _save_job(job)

        script = run_casting_and_script_agents(
            raw_text, narrator_voice=narrator_voice
        )
        _finish_multivoice_render(job, script)
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
        _save_job(job)


def process_multivoice_resynth_job(job_id: str, script: ChapterScript) -> None:
    job = jobs[job_id]
    try:
        job["error"] = None
        _finish_multivoice_render(job, script)
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
        _save_job(job)


def _create_job_from_upload(
    filename: str,
    raw_text: str,
    mode: str,
    narrator_voice: Optional[str],
    background_tasks: BackgroundTasks,
) -> Dict[str, Any]:
    job_id = uuid.uuid4().hex[:8]
    (OUTPUT_DIR / f"{job_id}.source.txt").write_text(raw_text, encoding="utf-8")

    selected_voice = (
        (narrator_voice.strip() if narrator_voice else "") or DEFAULT_VOICE
        if mode == "readalong"
        else (narrator_voice.strip() if narrator_voice and narrator_voice.strip() not in {"", "auto"} else None)
    )

    job: Dict[str, Any] = {
        "job_id": job_id,
        "filename": filename,
        "mode": mode,
        "narrator_voice": selected_voice,
        "status": "queued",
        "version": 0,
        "cast": [],
        "error": None,
    }
    _save_job(job)

    if mode == "readalong":
        background_tasks.add_task(
            process_readalong_job, job_id, raw_text, selected_voice or DEFAULT_VOICE
        )
    else:
        background_tasks.add_task(
            process_multivoice_job, job_id, raw_text, selected_voice
        )
    return job


def _queue_voice_change(
    job: Dict[str, Any],
    character: str,
    new_voice: str,
    background_tasks: BackgroundTasks,
) -> Dict[str, Any]:
    job_id = job["job_id"]
    if job.get("mode") == "multivoice":
        script_path = OUTPUT_DIR / f"{job_id}.script.json"
        if not script_path.exists():
            raise HTTPException(
                status_code=404, detail="Cached script not found for this job."
            )
        script = ChapterScript.model_validate_json(
            script_path.read_text(encoding="utf-8")
        )
        try:
            updated_script = override_character_voice(script, character, new_voice)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        job["status"] = "queued"
        job["error"] = None
        _save_job(job)
        background_tasks.add_task(
            process_multivoice_resynth_job, job_id, updated_script
        )
        return job

    source_path = OUTPUT_DIR / f"{job_id}.source.txt"
    if not source_path.exists():
        raise HTTPException(
            status_code=404, detail="Cached source text not found for this job."
        )
    raw_text = source_path.read_text(encoding="utf-8")
    job["status"] = "queued"
    job["narrator_voice"] = new_voice
    job["error"] = None
    _save_job(job)
    background_tasks.add_task(process_readalong_job, job_id, raw_text, new_voice)
    return job


def _is_job_busy(job: Dict[str, Any]) -> bool:
    return job.get("status") in {
        "queued",
        "casting_and_scripting",
        "synthesizing_audio",
    }


def _format_cast_reply(job: Dict[str, Any]) -> str:
    cast = job.get("cast", [])
    if not cast:
        return "No voices are assigned yet."
    lines = [
        f"• {c.get('name', 'Role')}: {c.get('voice_id') or c.get('voice', '')}"
        for c in cast
    ]
    return "Current cast:\n" + "\n".join(lines)


@app.get("/")
def serve_frontend() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found.")
    return FileResponse(
        path=str(index_path),
        media_type="text/html",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "app": "Agentic Audiobook Studio",
        "status": "ok",
        "docs": "/docs",
        "supported_formats": sorted(SUPPORTED_EXTENSIONS),
        "modes": ["readalong", "multivoice"],
        "limits": {
            "max_upload_mb": MAX_UPLOAD_MB,
            "max_text_words": MAX_TEXT_WORDS,
            "max_text_chars": MAX_TEXT_CHARS,
        },
    }


@app.get("/voices")
async def list_voices(locale_prefix: str = "en-") -> Dict[str, Any]:
    voices = await _get_voices(locale_prefix)
    return {"voices": voices, "default_voice": DEFAULT_VOICE}


@app.post("/generate")
async def generate_audiobook(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    mode: str = Form("readalong"),
    narrator_voice: str = Form(DEFAULT_VOICE),
) -> Dict[str, str]:
    clean_mode = mode.strip().lower()
    if clean_mode not in {"readalong", "multivoice"}:
        raise HTTPException(
            status_code=400, detail="Mode must be 'readalong' or 'multivoice'."
        )

    filename = file.filename or "chapter.txt"
    try:
        raw_bytes = await _read_upload_bounded(file)
        raw_text = extract_text_from_upload(filename, raw_bytes)
        raw_text = _validate_text_length(raw_text)
    except _FileTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job = _create_job_from_upload(
        filename=filename,
        raw_text=raw_text,
        mode=clean_mode,
        narrator_voice=narrator_voice,
        background_tasks=background_tasks,
    )
    return {"job_id": job["job_id"], "status": "queued", "mode": clean_mode}


@app.post("/chat")
async def chat_studio(
    background_tasks: BackgroundTasks,
    message: str = Form(""),
    job_id: str = Form(""),
    mode: str = Form("auto"),
    file: Optional[UploadFile] = File(None),
) -> Dict[str, Any]:
    user_message = message.strip()
    voices = await _get_voices("en-")

    # 1. File uploaded in chat -> extract and kick off a new audiobook job
    if file is not None and file.filename:
        filename = file.filename
        try:
            raw_bytes = await _read_upload_bounded(file)
            raw_text = extract_text_from_upload(filename, raw_bytes)
            raw_text = _validate_text_length(raw_text)
        except ValueError as exc:
            return {
                "reply": f"I couldn't read '{filename}': {exc}",
                "action": "error",
                "job_id": job_id.strip() or None,
                "job": None,
                "voices": [],
            }

        chosen_mode, requested_voice = parse_upload_intent(user_message, mode, voices)
        job = _create_job_from_upload(
            filename=filename,
            raw_text=raw_text,
            mode=chosen_mode,
            narrator_voice=requested_voice,
            background_tasks=background_tasks,
        )

        mode_label = (
            "Multi-Voice Cast" if chosen_mode == "multivoice" else "Read-Along"
        )
        voice_note = ""
        if job.get("narrator_voice"):
            match = match_voice(job["narrator_voice"], voices)
            voice_note = f" using {match['label'] if match else job['narrator_voice']}"
        elif chosen_mode == "multivoice":
            voice_note = " with auto-cast character voices"

        return {
            "reply": f"Got **{filename}**! Building a **{mode_label}** edition{voice_note}. I'll update the studio card below as it renders.",
            "action": "start_job",
            "job_id": job["job_id"],
            "job": job,
            "voices": [],
        }

    # 2. Text-only message
    if not user_message:
        raise HTTPException(
            status_code=400, detail="Please enter a message or attach a chapter file."
        )

    active_job: Optional[Dict[str, Any]] = None
    source_excerpt = ""
    clean_job_id = job_id.strip()
    if clean_job_id:
        active_job = _load_job(clean_job_id)
        source_path = OUTPUT_DIR / f"{clean_job_id}.source.txt"
        if source_path.exists():
            source_excerpt = source_path.read_text(encoding="utf-8")[:8000]

    decision = decide_chat_action(
        message=user_message,
        job=active_job,
        source_excerpt=source_excerpt,
        voices=voices,
    )

    if decision.action == "list_voices":
        matches = filter_voices(voices, query=decision.voice_query or user_message, limit=14)
        reply = (
            f"Here are {len(matches)} matching voices—click any chip to use it:"
            if matches
            else "I didn't find voices matching that exact filter. Here are a few popular options:"
        )
        if not matches:
            matches = voices[:10]
        return {
            "reply": reply,
            "action": "list_voices",
            "job_id": active_job["job_id"] if active_job else None,
            "job": None,
            "voices": matches,
        }

    if decision.action == "help":
        return {
            "reply": decision.reply,
            "action": "help",
            "job_id": active_job["job_id"] if active_job else None,
            "job": None,
            "voices": [],
        }

    if decision.action == "show_cast":
        if not active_job:
            return {
                "reply": "Upload a chapter first and I'll show you the voice cast.",
                "action": "info",
                "job_id": None,
                "job": None,
                "voices": [],
            }
        return {
            "reply": _format_cast_reply(active_job),
            "action": "show_cast",
            "job_id": active_job["job_id"],
            "job": None,
            "voices": [],
        }

    if decision.action in {"change_voice", "switch_to_multivoice", "switch_to_readalong"}:
        if not active_job:
            return {
                "reply": "Attach a chapter first (`.txt`, `.pdf`, `.epub`, or `.docx`), then I can switch voices or modes for it.",
                "action": "info",
                "job_id": None,
                "job": None,
                "voices": [],
            }
        if _is_job_busy(active_job):
            return {
                "reply": "I'm still finishing the current render. Give it a few seconds and send that again once it shows **Ready**.",
                "action": "busy",
                "job_id": active_job["job_id"],
                "job": active_job,
                "voices": [],
            }

        if decision.action == "change_voice":
            target_char = decision.character.strip() or "Narrator"
            matched_voice = match_voice(
                decision.voice_query or user_message,
                voices,
                exclude_voice_id=active_job.get("narrator_voice"),
            )
            if not matched_voice:
                return {
                    "reply": "Which voice would you like to use? Pick one below or ask for an accent (like \"British female\" or \"South African male\"):",
                    "action": "list_voices",
                    "job_id": active_job["job_id"],
                    "job": None,
                    "voices": filter_voices(voices, query=user_message, limit=10) or voices[:10],
                }
            try:
                updated_job = _queue_voice_change(
                    active_job, target_char, matched_voice["id"], background_tasks
                )
            except HTTPException as exc:
                return {
                    "reply": f"Couldn't switch voice: {exc.detail}",
                    "action": "error",
                    "job_id": active_job["job_id"],
                    "job": None,
                    "voices": [],
                }
            note = (
                "Re-synthesizing from the cached script (no Gemini call needed)!"
                if updated_job.get("mode") == "multivoice"
                else "Re-generating audio and word timings now."
            )
            return {
                "reply": f"Switching **{target_char}** to **{matched_voice['label']}**. {note}",
                "action": "change_voice",
                "job_id": updated_job["job_id"],
                "job": updated_job,
                "voices": [],
            }

        source_path = OUTPUT_DIR / f"{active_job['job_id']}.source.txt"
        if not source_path.exists():
            return {
                "reply": "I couldn't find the cached text for this job—please re-upload the chapter file.",
                "action": "error",
                "job_id": active_job["job_id"],
                "job": None,
                "voices": [],
            }
        raw_text = source_path.read_text(encoding="utf-8")
        requested_voice = match_voice(decision.voice_query or user_message, voices)

        if decision.action == "switch_to_multivoice":
            active_job["status"] = "queued"
            active_job["mode"] = "multivoice"
            active_job["error"] = None
            active_job["cast"] = []
            _save_job(active_job)
            background_tasks.add_task(
                process_multivoice_job,
                active_job["job_id"],
                raw_text,
                requested_voice["id"] if requested_voice else None,
            )
            return {
                "reply": "Converting this chapter into a **Multi-Voice Cast** with synced word highlighting. Casting characters now...",
                "action": "switch_to_multivoice",
                "job_id": active_job["job_id"],
                "job": active_job,
                "voices": [],
            }

        # switch_to_readalong
        new_voice = (
            requested_voice["id"]
            if requested_voice
            else (active_job.get("narrator_voice") or DEFAULT_VOICE)
        )
        active_job["status"] = "queued"
        active_job["mode"] = "readalong"
        active_job["narrator_voice"] = new_voice
        active_job["error"] = None
        _save_job(active_job)
        background_tasks.add_task(
            process_readalong_job,
            active_job["job_id"],
            raw_text,
            new_voice,
        )
        return {
            "reply": f"Switching this chapter to **Read-Along** mode with **{new_voice}**. Re-rendering now...",
            "action": "switch_to_readalong",
            "job_id": active_job["job_id"],
            "job": active_job,
            "voices": [],
        }

    # answer_question (conversational reply)
    return {
        "reply": decision.reply,
        "action": "answer_question",
        "job_id": active_job["job_id"] if active_job else None,
        "job": None,
        "voices": [],
    }


@app.post("/jobs/{job_id}/voice")
def switch_narrator_voice(
    job_id: str,
    payload: VoiceSwitchRequest,
    background_tasks: BackgroundTasks,
) -> Dict[str, Any]:
    job = _load_job(job_id)
    new_voice = payload.voice.strip()
    if not new_voice:
        raise HTTPException(status_code=400, detail="Please select a valid voice.")
    if _is_job_busy(job):
        raise HTTPException(
            status_code=409,
            detail="Job is still rendering. Please wait until it completes.",
        )
    updated_job = _queue_voice_change(job, payload.character, new_voice, background_tasks)
    return {
        "job_id": updated_job["job_id"],
        "status": updated_job["status"],
        "character": payload.character,
        "voice": new_voice,
    }


@app.get("/status/{job_id}")
def get_status(job_id: str) -> Dict[str, Any]:
    return _load_job(job_id)


@app.get("/timing/{job_id}")
def get_timing(job_id: str) -> FileResponse:
    _load_job(job_id)
    timing_path = OUTPUT_DIR / f"{job_id}.timing.json"
    if not timing_path.exists():
        raise HTTPException(
            status_code=404, detail="Timing map not available for this job."
        )
    return FileResponse(
        path=str(timing_path),
        media_type="application/json",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/audio/{job_id}")
def get_audio(job_id: str) -> FileResponse:
    job = _load_job(job_id)
    if job["status"] == "failed":
        raise HTTPException(
            status_code=409,
            detail=f"Job failed: {job.get('error', 'Unknown error')}",
        )
    if job["status"] != "completed":
        raise HTTPException(
            status_code=409,
            detail=f"Audio is not ready yet (current status: {job['status']}).",
        )

    output_path = OUTPUT_DIR / f"{job_id}.mp3"
    if not output_path.exists():
        raise HTTPException(status_code=404, detail="Generated MP3 file not found.")

    return FileResponse(
        path=str(output_path),
        media_type="audio/mpeg",
        filename=f"chapter_{job_id}.mp3",
        headers={"Cache-Control": "no-store"},
    )
