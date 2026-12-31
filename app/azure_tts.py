"""Azure AI Speech TTS adapter.

Supports exact WordBoundary timestamps via the optional
`azure-cognitiveservices-speech` SDK when installed locally, with an automatic
fallback to the lightweight REST API (no SDK required) for lean deployments.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

import requests

DEFAULT_VOICE = "en-ZA-LeahNeural"
OUTPUT_FORMAT = "audio-24khz-160kbitrate-mono-mp3"
_F0_INTERVAL_S = 3.2  # Keeps Free F0 safely under 20 requests / 60s

# Thread-safe pacer so concurrent semaphore tasks and background threads
# cannot burst past Free F0's 20 req/min limit.
_f0_lock = threading.Lock()
_next_f0_slot = 0.0


def is_azure_provider() -> bool:
    return os.getenv("TTS_PROVIDER", "edge").strip().lower() == "azure"


def _get_credentials() -> Tuple[str, str]:
    key = os.getenv("AZURE_SPEECH_KEY", "").strip()
    region = os.getenv("AZURE_SPEECH_REGION", "").strip()
    if not key or not region:
        raise RuntimeError(
            "AZURE_SPEECH_KEY and AZURE_SPEECH_REGION must be set when TTS_PROVIDER=azure."
        )
    return key, region


def _wait_for_f0_slot() -> None:
    global _next_f0_slot
    with _f0_lock:
        now = time.monotonic()
        if _next_f0_slot <= now:
            _next_f0_slot = now + _F0_INTERVAL_S
            return
        wait_s = _next_f0_slot - now
        _next_f0_slot += _F0_INTERVAL_S
    time.sleep(wait_s)


def _escape_attr(value: str) -> str:
    return escape(value, {'"': "&quot;", "'": "&apos;"})


def _build_ssml(
    text: str,
    voice: str,
    rate: Optional[str] = None,
    pitch: Optional[str] = None,
    volume: Optional[str] = None,
) -> str:
    parts = voice.split("-")
    locale = "-".join(parts[:2]) if len(parts) >= 2 else "en-US"

    prosody_attrs: List[str] = []
    if rate and rate not in ("+0%", "0%", "default"):
        prosody_attrs.append(f'rate="{_escape_attr(rate)}"')
    if pitch and pitch not in ("+0Hz", "0Hz", "+0%", "0%", "default"):
        prosody_attrs.append(f'pitch="{_escape_attr(pitch)}"')
    if volume and volume not in ("+0%", "0%", "default"):
        prosody_attrs.append(f'volume="{_escape_attr(volume)}"')

    safe_text = escape(text)
    inner = (
        f"<prosody {' '.join(prosody_attrs)}>{safe_text}</prosody>"
        if prosody_attrs
        else safe_text
    )
    return (
        f'<speak version="1.0" xml:lang="{_escape_attr(locale)}">'
        f'<voice name="{_escape_attr(voice)}">{inner}</voice>'
        f"</speak>"
    )


def synthesize_azure_mp3(
    text: str,
    voice: Optional[str] = None,
    *,
    rate: Optional[str] = None,
    pitch: Optional[str] = None,
    volume: Optional[str] = None,
    max_retries: int = 2,
) -> bytes:
    """Synthesize text to MP3 bytes via the Azure Speech REST API."""
    key, region = _get_credentials()
    selected_voice = (voice or os.getenv("AZURE_TTS_VOICE", DEFAULT_VOICE)).strip()
    is_f0 = os.getenv("AZURE_SPEECH_TIER", "F0").strip().upper() == "F0"

    url = f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1"
    headers = {
        "Ocp-Apim-Subscription-Key": key,
        "Content-Type": "application/ssml+xml",
        "X-Microsoft-OutputFormat": OUTPUT_FORMAT,
        "User-Agent": "audiobook-agent",
    }
    payload = _build_ssml(
        text,
        selected_voice,
        rate=rate,
        pitch=pitch,
        volume=volume,
    ).encode("utf-8")

    for attempt in range(max(1, max_retries)):
        if is_f0:
            _wait_for_f0_slot()

        resp = requests.post(url, headers=headers, data=payload, timeout=(10, 90))
        if resp.status_code == 200:
            if not resp.content:
                raise ValueError("Azure TTS returned empty audio bytes.")
            return resp.content

        detail = resp.text[:300].strip()
        if resp.status_code in {429, 502, 503, 504} and attempt < max_retries - 1:
            retry_after = resp.headers.get("Retry-After")
            wait_s = (
                float(retry_after)
                if retry_after and retry_after.isdigit()
                else 2 ** (attempt + 1)
            )
            time.sleep(wait_s)
            continue

        # Fail fast on 400/401/403/404 so bad keys or invalid voice IDs surface clearly
        raise RuntimeError(f"Azure TTS HTTP {resp.status_code}: {detail}")

    raise RuntimeError("Azure TTS failed without returning audio.")


async def synthesize_azure_mp3_async(
    text: str,
    voice: Optional[str] = None,
    *,
    rate: Optional[str] = None,
    pitch: Optional[str] = None,
    volume: Optional[str] = None,
    max_retries: int = 2,
) -> bytes:
    """Async wrapper keeping FastAPI's event loop non-blocking."""
    return await asyncio.to_thread(
        synthesize_azure_mp3,
        text,
        voice,
        rate=rate,
        pitch=pitch,
        volume=volume,
        max_retries=max_retries,
    )


def synthesize_azure_with_words(
    text: str,
    voice: Optional[str] = None,
    *,
    rate: Optional[str] = None,
    pitch: Optional[str] = None,
    volume: Optional[str] = None,
    max_retries: int = 2,
) -> Tuple[bytes, List[Dict[str, Any]]]:
    """Synthesize MP3 bytes and WordBoundary timestamps via the Azure Speech SDK
    when installed, falling back to the REST API (empty word list) otherwise.
    """
    try:
        import azure.cognitiveservices.speech as speechsdk
    except ImportError:
        audio = synthesize_azure_mp3(
            text,
            voice,
            rate=rate,
            pitch=pitch,
            volume=volume,
            max_retries=max_retries,
        )
        return audio, []

    key, region = _get_credentials()
    selected_voice = (voice or os.getenv("AZURE_TTS_VOICE", DEFAULT_VOICE)).strip()
    is_f0 = os.getenv("AZURE_SPEECH_TIER", "F0").strip().upper() == "F0"
    ssml = _build_ssml(text, selected_voice, rate=rate, pitch=pitch, volume=volume)

    for attempt in range(max(1, max_retries)):
        if is_f0:
            _wait_for_f0_slot()

        speech_config = speechsdk.SpeechConfig(subscription=key, region=region)
        speech_config.speech_synthesis_voice_name = selected_voice
        speech_config.set_speech_synthesis_output_format(
            speechsdk.SpeechSynthesisOutputFormat.Audio24Khz160KBitRateMonoMp3
        )
        synthesizer = speechsdk.SpeechSynthesizer(
            speech_config=speech_config,
            audio_config=None,
        )

        word_events: List[Dict[str, Any]] = []

        def _on_word_boundary(evt: Any) -> None:
            boundary_type = getattr(evt, "boundary_type", None)
            if (
                boundary_type is not None
                and boundary_type != speechsdk.SpeechSynthesisBoundaryType.Word
            ):
                return
            ev_text = str(getattr(evt, "text", "") or "").strip()
            if not ev_text:
                return
            start_ms = int(getattr(evt, "audio_offset", 0)) // 10_000
            raw_dur = getattr(evt, "duration", 0) or 0
            duration_ms = (
                int(raw_dur.total_seconds() * 1000)
                if hasattr(raw_dur, "total_seconds")
                else int(raw_dur) // 10_000
            )
            word_events.append(
                {
                    "text": ev_text,
                    "start_ms": start_ms,
                    "end_ms": start_ms + max(0, duration_ms),
                }
            )

        synthesizer.synthesis_word_boundary.connect(_on_word_boundary)
        result = synthesizer.speak_ssml_async(ssml).get()

        if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
            audio_bytes = bytes(result.audio_data or b"")
            if not audio_bytes:
                raise ValueError("Azure Speech SDK returned empty audio bytes.")
            return audio_bytes, word_events

        cancellation = getattr(result, "cancellation_details", None)
        reason = getattr(cancellation, "reason", result.reason)
        details = str(getattr(cancellation, "error_details", "") or "").strip()
        is_transient = any(
            token in details.lower()
            for token in ("429", "too many", "timeout", "temporarily", "connection")
        )
        if is_transient and attempt < max_retries - 1:
            time.sleep(2 ** (attempt + 1))
            continue

        raise RuntimeError(f"Azure Speech SDK failed ({reason}): {details}")

    raise RuntimeError("Azure Speech SDK failed without returning audio.")


async def synthesize_azure_with_words_async(
    text: str,
    voice: Optional[str] = None,
    *,
    rate: Optional[str] = None,
    pitch: Optional[str] = None,
    volume: Optional[str] = None,
    max_retries: int = 2,
) -> Tuple[bytes, List[Dict[str, Any]]]:
    """Async wrapper keeping FastAPI's event loop non-blocking."""
    return await asyncio.to_thread(
        synthesize_azure_with_words,
        text,
        voice,
        rate=rate,
        pitch=pitch,
        volume=volume,
        max_retries=max_retries,
    )


def list_voices_azure() -> List[Dict[str, Any]]:
    """Fetch voices supported in the configured Azure Speech region."""
    key, region = _get_credentials()
    url = f"https://{region}.tts.speech.microsoft.com/cognitiveservices/voices/list"
    resp = requests.get(
        url,
        headers={"Ocp-Apim-Subscription-Key": key},
        timeout=(10, 30),
    )
    resp.raise_for_status()
    return resp.json()


async def list_voices_azure_async() -> List[Dict[str, Any]]:
    return await asyncio.to_thread(list_voices_azure)
