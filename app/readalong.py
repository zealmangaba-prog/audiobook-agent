import asyncio
import os
import subprocess
import tempfile
import io
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import edge_tts
from pydub import AudioSegment
from .azure_tts import is_azure_provider, synthesize_azure_with_words_async

WORD_CHAR_RE = re.compile(r"[A-Za-z0-9]")
NORM_RE = re.compile(r"[^\w']")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

PARAGRAPH_PAUSE_MS = 420
MID_PARAGRAPH_PAUSE_MS = 180
MAX_CHUNK_CHARS = 900
DEFAULT_VOICE = "en-US-AvaNeural"

# Native Edge-TTS PCM format (matches app/audio.py for linear byte joining)
TARGET_SAMPLE_RATE = 24000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH = 2  # 16-bit PCM
BYTES_PER_MS = (TARGET_SAMPLE_RATE * TARGET_CHANNELS * TARGET_SAMPLE_WIDTH) // 1000

def encode_pcm_to_mp3(
    pcm_path: str,
    output_path: str,
    bitrate: str = "64k",
    sample_rate: int = TARGET_SAMPLE_RATE,
    channels: int = TARGET_CHANNELS,
) -> None:
    """Encodes a raw s16le PCM file on disk directly to MP3 using ffmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-i",
        pcm_path,
        "-vn",
        "-c:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        output_path,
    ]
    try:
        subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("ffmpeg encoding timed out after 300s.") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or str(exc)).strip()
        raise RuntimeError(f"ffmpeg encoding failed: {detail}") from exc


def _norm(text: str) -> str:
    cleaned = text.replace("\u2019", "'").replace("\u2018", "'").lower()
    return NORM_RE.sub("", cleaned)


def split_into_chunks(raw_text: str, max_chars: int = MAX_CHUNK_CHARS) -> List[Dict[str, Any]]:
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    raw_paragraphs = re.split(r"\n\s*\n+", normalized)
    chunks: List[Dict[str, Any]] = []

    for raw_para in raw_paragraphs:
        para = " ".join(raw_para.split()).strip()
        if not para or not WORD_CHAR_RE.search(para):
            continue

        if len(para) <= max_chars:
            chunks.append({"text": para, "pause_after_ms": PARAGRAPH_PAUSE_MS})
            continue

        # Split oversized PDF/DOCX blocks cleanly on sentence boundaries
        sentences = SENTENCE_SPLIT_RE.split(para)
        current = ""
        sub_chunks: List[str] = []
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            if not current:
                current = sentence
            elif len(current) + 1 + len(sentence) <= max_chars:
                current = f"{current} {sentence}"
            else:
                sub_chunks.append(current)
                current = sentence
        if current:
            sub_chunks.append(current)

        for idx, sub in enumerate(sub_chunks):
            if not WORD_CHAR_RE.search(sub):
                continue
            is_last = idx == len(sub_chunks) - 1
            chunks.append(
                {
                    "text": sub,
                    "pause_after_ms": PARAGRAPH_PAUSE_MS if is_last else MID_PARAGRAPH_PAUSE_MS,
                }
            )

    return chunks


async def synthesize_chunk_with_words(
    text: str,
    voice: str,
    max_retries: int = 3,
) -> Tuple[AudioSegment, List[Dict[str, Any]]]:
    """Reusable helper for both Read-Along Mode and future Multi-Voice Cast mode."""
    last_error: Optional[Exception] = None

    for attempt in range(max_retries):
        try:
            audio_bytes = bytearray()
            events: List[Dict[str, Any]] = []

            if is_azure_provider():
                az_audio, events = await synthesize_azure_with_words_async(
                    text=text,
                    voice=voice,
                    max_retries=1,
                )
                audio_bytes.extend(az_audio)

            else:
                communicate = edge_tts.Communicate(
                    text=text,
                    voice=voice,
                    boundary="WordBoundary",
                )
                async for chunk in communicate.stream():
                    chunk_type = chunk.get("type")
                    if chunk_type == "audio":
                        audio_bytes.extend(chunk["data"])
                    elif chunk_type == "WordBoundary":
                        start_ms = int(chunk["offset"]) // 10_000
                        duration_ms = int(chunk["duration"]) // 10_000
                        events.append(
                            {
                                "text": str(chunk.get("text", "")),
                                "start_ms": start_ms,
                                "end_ms": start_ms + duration_ms,
                            }
                        )

            if not audio_bytes:
                provider_label = "azure-tts" if is_azure_provider() else "edge-tts"
                raise RuntimeError(f"No audio bytes received from {provider_label}.")

            segment = AudioSegment.from_file(io.BytesIO(bytes(audio_bytes)), format="mp3")
            return segment, events
        except Exception as exc:
            last_error = exc
            if attempt < max_retries - 1:
                delay = 1.2 * (2 ** attempt) + random.uniform(0.0, 0.5)
                await asyncio.sleep(delay)

    provider_label = "azure-tts" if is_azure_provider() else "edge-tts"
    raise RuntimeError(f"{provider_label} synthesis failed after {max_retries} attempts: {last_error}") from last_error



def _interpolate_range(
    tokens: List[Dict[str, Any]],
    indices: List[int],
    start_ms: int,
    end_ms: int,
) -> None:
    if not indices:
        return
    span = max(0, end_ms - start_ms)
    weights = [max(1, len(_norm(tokens[i]["text"]))) for i in indices]
    total = sum(weights)
    cursor = float(start_ms)

    for idx, w in zip(indices, weights):
        dur = (span * w / total) if total > 0 else 0.0
        t_start = int(round(cursor))
        cursor += dur
        t_end = int(round(cursor))
        tokens[idx]["start_ms"] = t_start
        tokens[idx]["end_ms"] = max(t_start, t_end)


def align_tokens_with_events(
    text: str,
    events: List[Dict[str, Any]],
    segment_len_ms: int,
) -> List[Dict[str, Any]]:
    """Map edge-tts WordBoundary events back onto original punctuated display tokens."""
    raw_tokens = text.split()
    tokens: List[Dict[str, Any]] = [
        {
            "text": tok,
            "spoken": bool(_norm(tok)),
            "start_ms": -1,
            "end_ms": -1,
        }
        for tok in raw_tokens
    ]
    spoken_indices = [i for i, t in enumerate(tokens) if t["spoken"]]
    if not spoken_indices:
        return tokens

    if not events:
        _interpolate_range(tokens, spoken_indices, 0, segment_len_ms)
        return tokens

    norm_disp = [_norm(tokens[i]["text"]) for i in spoken_indices]
    norm_ev = [_norm(ev["text"]) for ev in events]

    d = 0
    e = 0
    n_d = len(spoken_indices)
    n_e = len(events)
    prev_end_ms = 0

    while d < n_d and e < n_e:
        target = norm_disp[d]

        # 1. Exact token match
        if target == norm_ev[e]:
            start_ms = max(0, min(segment_len_ms, events[e]["start_ms"]))
            end_ms = max(start_ms, min(segment_len_ms, events[e]["end_ms"]))
            tokens[spoken_indices[d]]["start_ms"] = start_ms
            tokens[spoken_indices[d]]["end_ms"] = end_ms
            prev_end_ms = end_ms
            d += 1
            e += 1
            continue

        # 2. Compound display token split across 2-4 TTS events (e.g. "10:30" -> "10", "30")
        merged_count = 0
        combined = ""
        for k in range(1, min(5, n_e - e + 1)):
            combined += norm_ev[e + k - 1]
            if combined == target:
                merged_count = k
                break
            if len(combined) > len(target):
                break
        if merged_count > 0:
            start_ms = max(0, min(segment_len_ms, events[e]["start_ms"]))
            end_ms = max(start_ms, min(segment_len_ms, events[e + merged_count - 1]["end_ms"]))
            tokens[spoken_indices[d]]["start_ms"] = start_ms
            tokens[spoken_indices[d]]["end_ms"] = end_ms
            prev_end_ms = end_ms
            d += 1
            e += merged_count
            continue

        # 3. Lookahead re-sync (handles abbreviations/number expansions like "Dr." -> "Doctor")
        best_pair: Optional[Tuple[int, int]] = None
        best_cost = 999
        max_ahead = 6
        for d_off in range(max_ahead):
            d2 = d + d_off
            if d2 >= n_d:
                break
            for e_off in range(max_ahead):
                if d_off == 0 and e_off == 0:
                    continue
                e2 = e + e_off
                if e2 >= n_e:
                    break
                if norm_disp[d2] and norm_disp[d2] == norm_ev[e2]:
                    cost = d_off + e_off
                    if cost < best_cost:
                        best_cost = cost
                        best_pair = (d2, e2)

        if best_pair is not None:
            d2, e2 = best_pair
            anchor_start = max(prev_end_ms, min(segment_len_ms, events[e2]["start_ms"]))
            gap_indices = spoken_indices[d:d2]
            _interpolate_range(tokens, gap_indices, prev_end_ms, anchor_start)
            d = d2
            e = e2
        else:
            # Consume one display token and event proportionally if nothing nearby matches
            e_start = max(prev_end_ms, min(segment_len_ms, events[e]["start_ms"]))
            e_end = max(e_start, min(segment_len_ms, events[e]["end_ms"]))
            tokens[spoken_indices[d]]["start_ms"] = e_start
            tokens[spoken_indices[d]]["end_ms"] = e_end
            prev_end_ms = e_end
            d += 1
            e += 1

    # Interpolate any trailing unmatched display tokens
    if d < n_d:
        _interpolate_range(tokens, spoken_indices[d:], prev_end_ms, segment_len_ms)

    return tokens


async def synthesize_readalong_chapter(
    raw_text: str,
    voice: str,
    audio_out_path: Path,
    timing_out_path: Path,
    title: str = "Chapter",
    on_progress: Optional[Any] = None,
) -> Dict[str, Any]:
    chunks = split_into_chunks(raw_text)
    if not chunks:
        raise ValueError("No speakable text found in the uploaded file.")

    total_pcm_bytes = 0
    paragraphs: List[Dict[str, Any]] = []
    offset_ms = 0
    total_spoken_words = 0

    fd, pcm_path = tempfile.mkstemp(prefix="readalong_", suffix=".pcm")
    os.close(fd)
    try:
        with open(pcm_path, "wb") as pcm_file:
            for idx, chunk in enumerate(chunks):
                segment, events = await synthesize_chunk_with_words(chunk["text"], voice)
                segment = (
                    segment.set_frame_rate(TARGET_SAMPLE_RATE)
                    .set_channels(TARGET_CHANNELS)
                    .set_sample_width(TARGET_SAMPLE_WIDTH)
                )
                seg_len_ms = len(segment)
                aligned_tokens = align_tokens_with_events(chunk["text"], events, seg_len_ms)

                shifted_tokens: List[Dict[str, Any]] = []
                for tok in aligned_tokens:
                    if tok["spoken"] and tok["start_ms"] >= 0:
                        total_spoken_words += 1
                        shifted_tokens.append(
                            {
                                "t": tok["text"],
                                "s": tok["start_ms"] + offset_ms,
                                "e": tok["end_ms"] + offset_ms,
                            }
                        )
                    else:
                        shifted_tokens.append({"t": tok["text"]})

                paragraphs.append(
                    {
                        "index": idx,
                        "speaker": "Narrator",
                        "voice": voice,
                        "tokens": shifted_tokens,
                    }
                )

                pause_ms = chunk["pause_after_ms"] if idx < len(chunks) - 1 else 0
                seg_pcm = segment.raw_data
                pcm_file.write(seg_pcm)
                total_pcm_bytes += len(seg_pcm)
                if pause_ms > 0:
                    silence_pcm = b"\x00" * (pause_ms * BYTES_PER_MS)
                    pcm_file.write(silence_pcm)
                    total_pcm_bytes += len(silence_pcm)
                offset_ms = total_pcm_bytes // BYTES_PER_MS

                if on_progress is not None:
                    on_progress(idx + 1, len(chunks))

                await asyncio.sleep(0.05)

        if not total_pcm_bytes:
            raise ValueError("No audio samples were generated from the uploaded file.")

        encode_pcm_to_mp3(pcm_path, str(audio_out_path), bitrate="64k")
    finally:
        if os.path.exists(pcm_path):
            os.remove(pcm_path)

    timing_payload: Dict[str, Any] = {
        "title": title,
        "voice": voice,
        "duration_ms": total_pcm_bytes // BYTES_PER_MS,
        "paragraph_count": len(paragraphs),
        "word_count": total_spoken_words,
        "paragraphs": paragraphs,
    }
    timing_out_path.write_text(json.dumps(timing_payload, ensure_ascii=False), encoding="utf-8")
    return timing_payload
