import asyncio
import json
import random
import re
import os
import subprocess
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Coroutine, Dict, List, Optional, Tuple, TypeVar
from .azure_tts import is_azure_provider, synthesize_azure_with_words_async
import edge_tts
from pydub import AudioSegment
from pydub.effects import normalize

from app.models import ChapterScript, CharacterVoice, ScriptLine

T = TypeVar("T")

# Audio output configuration (matches Edge-TTS native 24kHz mono output)
TARGET_SAMPLE_RATE = 24000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH = 2  # 16-bit PCM
MP3_BITRATE = "128k"
BYTES_PER_MS = (TARGET_SAMPLE_RATE * TARGET_CHANNELS * TARGET_SAMPLE_WIDTH) // 1000

# Pacing & smoothing defaults (milliseconds)
INTRO_SILENCE_MS = 250
OUTRO_SILENCE_MS = 800
FADE_MS = 10
MAX_PAUSE_MS = 5000

# Concurrency & retry guardrails for Microsoft Edge-TTS
MAX_CONCURRENCY = 4
MAX_RETRIES = 3
DEFAULT_FALLBACK_VOICE = "en-GB-RyanNeural"

NORM_RE = re.compile(r"[^\w']")


@dataclass(frozen=True)
class Prosody:
    rate: str = "+0%"
    pitch: str = "+0Hz"
    volume: str = "+0%"


@dataclass
class SynthesizedClip:
    index: int
    clip_path: Optional[Path]
    pause_ms: int
    word_events: List[Dict[str, Any]]
    speaker: str
    voice_id: str
    text: str
    emotion: str


# Subtle keyword-matched prosody shifts so emotion cues sound natural, not robotic
EMOTION_PROSODY: List[Tuple[Tuple[str, ...], Prosody]] = [
    (("whisper", "hushed", "murmur"), Prosody(rate="-8%", pitch="-2Hz", volume="-22%")),
    (("shout", "yell", "furious", "angry"), Prosody(rate="+8%", pitch="+3Hz", volume="+12%")),
    (("excited", "eager", "urgent", "panic", "frantic"), Prosody(rate="+10%", pitch="+3Hz", volume="+5%")),
    (("cheerful", "happy", "warm", "playful", "smile"), Prosody(rate="+4%", pitch="+2Hz", volume="+0%")),
    (("tense", "nervous", "anxious", "fear", "scared"), Prosody(rate="+5%", pitch="+2Hz", volume="-4%")),
    (("sad", "somber", "grief", "melancholy", "weary", "tired"), Prosody(rate="-10%", pitch="-3Hz", volume="-10%")),
    (("calm", "gentle", "soft", "quiet", "tender"), Prosody(rate="-6%", pitch="-1Hz", volume="-10%")),
    (("wry", "dry", "sarcastic", "ironic", "deadpan"), Prosody(rate="-4%", pitch="-2Hz", volume="+0%")),
    (("serious", "grave", "authoritative", "firm", "stern"), Prosody(rate="-5%", pitch="-3Hz", volume="+4%")),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_ffmpeg() -> None:
    """Fails fast with an actionable message if ffmpeg is missing."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg is not installed or not on PATH. "
            "On macOS, install it with: brew install ffmpeg"
        )


def _clean_spoken_text(text: str) -> str:
    """Removes control characters and collapses stray whitespace without changing words."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _is_speakable(text: str) -> bool:
    """Prevents Edge-TTS errors on punctuation-only or empty lines."""
    return any(ch.isalnum() for ch in text)


def _norm(text: str) -> str:
    """Normalizes tokens for alignment while keeping internal apostrophes."""
    cleaned = text.replace("\u2019", "'").replace("\u2018", "'").lower()
    return NORM_RE.sub("", cleaned).strip("'")


def _resolve_prosody(emotion: str) -> Prosody:
    cue = (emotion or "").strip().lower()
    if not cue or cue == "neutral":
        return Prosody()

    for keywords, prosody in EMOTION_PROSODY:
        if any(word in cue for word in keywords):
            return prosody
    return Prosody()


def _build_voice_map(script: ChapterScript) -> Tuple[Dict[str, str], str]:
    voice_map: Dict[str, str] = {}
    for char in script.characters:
        name = char.name.strip().casefold()
        vid = char.voice_id.strip()
        if name and vid:
            voice_map[name] = vid

    narrator_voice = voice_map.get("narrator", DEFAULT_FALLBACK_VOICE)
    return voice_map, narrator_voice


def _make_silence(duration_ms: int) -> AudioSegment:
    return (
        AudioSegment.silent(duration=duration_ms, frame_rate=TARGET_SAMPLE_RATE)
        .set_channels(TARGET_CHANNELS)
        .set_sample_width(TARGET_SAMPLE_WIDTH)
    )


def _run_coro_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Runs an async coroutine safely whether or not an event loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


# ---------------------------------------------------------------------------
# Word-timestamp alignment (matches static/index.html timing schema)
# ---------------------------------------------------------------------------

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
    """Maps Edge-TTS WordBoundary events onto original punctuated tokens monotonically."""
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
            start_ms = max(prev_end_ms, min(segment_len_ms, events[e]["start_ms"]))
            end_ms = max(start_ms, min(segment_len_ms, events[e]["end_ms"]))
            tokens[spoken_indices[d]]["start_ms"] = start_ms
            tokens[spoken_indices[d]]["end_ms"] = end_ms
            prev_end_ms = end_ms
            d += 1
            e += 1
            continue

        # 2. Compound display token split across 2-4 TTS events (e.g. "10:30" -> "10", "30")
        merged_count = 0
        for k in range(2, min(5, n_e - e + 1)):
            combined = "".join(norm_ev[e : e + k])
            if combined == target:
                merged_count = k
                break
            if len(combined) > len(target):
                break
        if merged_count > 0:
            start_ms = max(prev_end_ms, min(segment_len_ms, events[e]["start_ms"]))
            end_ms = max(
                start_ms,
                min(segment_len_ms, events[e + merged_count - 1]["end_ms"]),
            )
            tokens[spoken_indices[d]]["start_ms"] = start_ms
            tokens[spoken_indices[d]]["end_ms"] = end_ms
            prev_end_ms = end_ms
            d += 1
            e += merged_count
            continue

        # 3. Lookahead re-sync (handles expansions like "Dr." -> "Doctor")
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
            if d2 > d:
                _interpolate_range(tokens, spoken_indices[d:d2], prev_end_ms, anchor_start)
                prev_end_ms = anchor_start
            d = d2
            e = e2
        else:
            e_start = max(prev_end_ms, min(segment_len_ms, events[e]["start_ms"]))
            e_end = max(e_start, min(segment_len_ms, events[e]["end_ms"]))
            tokens[spoken_indices[d]]["start_ms"] = e_start
            tokens[spoken_indices[d]]["end_ms"] = e_end
            prev_end_ms = e_end
            d += 1
            e += 1

    if d < n_d:
        _interpolate_range(tokens, spoken_indices[d:], prev_end_ms, segment_len_ms)

    return tokens


# ---------------------------------------------------------------------------
# Edge-TTS synthesis (audio + WordBoundary events)
# ---------------------------------------------------------------------------

async def _synthesize_single_line(
    *,
    index: int,
    line: ScriptLine,
    voice_id: str,
    temp_dir: Path,
    semaphore: asyncio.Semaphore,
) -> SynthesizedClip:
    """Synthesizes one ScriptLine to a temp MP3 and captures WordBoundary timestamps."""
    pause_ms = max(0, min(MAX_PAUSE_MS, int(line.pause_after_ms)))
    text = _clean_spoken_text(line.text)

    if not _is_speakable(text):
        return SynthesizedClip(
            index=index,
            clip_path=None,
            pause_ms=pause_ms,
            word_events=[],
            speaker=line.speaker,
            voice_id=voice_id,
            text=text,
            emotion=line.emotion,
        )

    prosody = _resolve_prosody(line.emotion)
    clip_path = temp_dir / f"{index:05d}.mp3"
    last_error: Optional[Exception] = None

    async with semaphore:
        for attempt in range(MAX_RETRIES + 1):
            try:
                audio_bytes = bytearray()
                word_events: List[Dict[str, Any]] = []

                if is_azure_provider():
                    az_audio, word_events = await synthesize_azure_with_words_async(
                        text=text,
                        voice=voice_id,
                        rate=prosody.rate,
                        pitch=prosody.pitch,
                        volume=prosody.volume,
                        max_retries=1,
                    )
                    audio_bytes.extend(az_audio)

                else:
                    communicate = edge_tts.Communicate(
                        text=text,
                        voice=voice_id,
                        rate=prosody.rate,
                        pitch=prosody.pitch,
                        volume=prosody.volume,
                        boundary="WordBoundary",
                    )
                    async for chunk in communicate.stream():
                        chunk_type = chunk.get("type")
                        if chunk_type == "audio":
                            audio_bytes.extend(chunk["data"])
                        elif chunk_type == "WordBoundary":
                            ev_text = str(chunk.get("text", ""))
                            if not _norm(ev_text):
                                continue
                            start_ms = int(chunk["offset"]) // 10_000
                            duration_ms = int(chunk["duration"]) // 10_000
                            word_events.append(
                                {
                                    "text": ev_text,
                                    "start_ms": start_ms,
                                    "end_ms": start_ms + duration_ms,
                                }
                            )

                if not audio_bytes:
                    provider_label = "Azure TTS" if is_azure_provider() else "Edge-TTS"
                    raise ValueError(f"{provider_label} returned empty audio bytes.")


                clip_path.write_bytes(bytes(audio_bytes))
                return SynthesizedClip(
                    index=index,
                    clip_path=clip_path,
                    pause_ms=pause_ms,
                    word_events=word_events,
                    speaker=line.speaker,
                    voice_id=voice_id,
                    text=text,
                    emotion=line.emotion,
                )
            except Exception as exc:
                last_error = exc
                if clip_path.exists():
                    clip_path.unlink(missing_ok=True)
                if attempt < MAX_RETRIES:
                    delay = 1.0 * (2**attempt) + random.uniform(0.0, 0.4)
                    await asyncio.sleep(delay)
                    continue

    raise RuntimeError(
        f"Failed to synthesize line {index} ({line.speaker}, voice={voice_id}): {last_error}"
    ) from last_error


async def _generate_all_clips(
    script: ChapterScript,
    temp_dir: Path,
) -> Tuple[List[SynthesizedClip], str]:
    voice_map, narrator_voice = _build_voice_map(script)
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)

    tasks = []
    for idx, line in enumerate(script.lines):
        speaker_key = line.speaker.strip().casefold()
        voice_id = voice_map.get(speaker_key, narrator_voice)
        tasks.append(
            _synthesize_single_line(
                index=idx,
                line=line,
                voice_id=voice_id,
                temp_dir=temp_dir,
                semaphore=semaphore,
            )
        )

    results = await asyncio.gather(*tasks)
    results.sort(key=lambda item: item.index)
    return results, narrator_voice


# ---------------------------------------------------------------------------
# Stitching & export (MP3 + optional timing.json)
# ---------------------------------------------------------------------------

def _encode_pcm_to_mp3(
    pcm_path: str,
    output_path: str,
    bitrate: str = MP3_BITRATE,
    gain: Optional[float] = None,
    tags: Optional[Dict[str, str]] = None,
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
        str(TARGET_SAMPLE_RATE),
        "-ac",
        str(TARGET_CHANNELS),
        "-i",
        pcm_path,
        "-vn",
    ]
    if gain is not None:
        cmd.extend(["-af", f"volume={gain:.6f}"])
    cmd.extend(["-c:a", "libmp3lame", "-b:a", bitrate, "-f", "mp3"])
    if tags:
        for key, value in tags.items():
            cmd.extend(["-metadata", f"{key}={value}"])
    cmd.append(output_path)

    try:
        subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=600,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("ffmpeg encoding timed out after 600s.") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or str(exc)).strip()
        raise RuntimeError(f"ffmpeg encoding failed: {detail}") from exc


def _stitch_clips(
    clip_results: List[SynthesizedClip],
    output_path: Path,
    chapter_title: str,
    narrator_voice: str,
    timing_output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Streams normalized PCM clips to disk, shifts word timings, and encodes MP3 via ffmpeg."""
    valid_clips = [item for item in clip_results if item.clip_path is not None]
    if not valid_clips:
        raise ValueError("No speakable audio clips were generated from the script.")

    paragraphs: List[Dict[str, Any]] = []
    offset_ms = INTRO_SILENCE_MS
    total_spoken_words = 0
    total_pcm_bytes = 0
    peak_amp = 0
    last_pos = len(valid_clips) - 1

    fd, pcm_path = tempfile.mkstemp(prefix="multivoice_", suffix=".pcm")
    os.close(fd)
    try:
        with open(pcm_path, "wb") as pcm_file:
            if INTRO_SILENCE_MS > 0:
                intro_bytes = b"\x00" * (INTRO_SILENCE_MS * BYTES_PER_MS)
                pcm_file.write(intro_bytes)
                total_pcm_bytes += len(intro_bytes)

            for pos, item in enumerate(valid_clips):
                clip = (
                    AudioSegment.from_file(str(item.clip_path), format="mp3")
                    .set_frame_rate(TARGET_SAMPLE_RATE)
                    .set_channels(TARGET_CHANNELS)
                    .set_sample_width(TARGET_SAMPLE_WIDTH)
                )
                clip_len_ms = len(clip)

                # Tiny fade prevents audible clicks without changing clip length
                if clip_len_ms > FADE_MS * 3:
                    clip = clip.fade_in(FADE_MS).fade_out(FADE_MS)

                if timing_output_path is not None:
                    aligned_tokens = align_tokens_with_events(
                        item.text, item.word_events, clip_len_ms
                    )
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
                            "index": pos,
                            "speaker": item.speaker,
                            "voice": item.voice_id,
                            "emotion": item.emotion,
                            "tokens": shifted_tokens,
                        }
                    )

                seg_pcm = clip.raw_data
                if seg_pcm:
                    peak_amp = max(peak_amp, clip.max)
                    pcm_file.write(seg_pcm)
                    total_pcm_bytes += len(seg_pcm)
                offset_ms += clip_len_ms

                if pos < last_pos and item.pause_ms > 0:
                    pause_bytes = b"\x00" * (item.pause_ms * BYTES_PER_MS)
                    pcm_file.write(pause_bytes)
                    total_pcm_bytes += len(pause_bytes)
                    offset_ms += item.pause_ms
                elif pos == last_pos:
                    outro_ms = max(item.pause_ms, OUTRO_SILENCE_MS)
                    if outro_ms > 0:
                        outro_bytes = b"\x00" * (outro_ms * BYTES_PER_MS)
                        pcm_file.write(outro_bytes)
                        total_pcm_bytes += len(outro_bytes)

        if not total_pcm_bytes:
            raise ValueError("No speakable audio clips were generated from the script.")

        # Match pydub normalize(..., headroom=1.0) in a single ffmpeg pass
        gain: Optional[float] = None
        if peak_amp > 0:
            max_possible = float(1 << (8 * TARGET_SAMPLE_WIDTH - 1))
            target_peak = max_possible * (10.0 ** (-1.0 / 20.0))
            gain = target_peak / float(peak_amp)

        clean_title = chapter_title.strip() or "Untitled Chapter"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        _encode_pcm_to_mp3(
            pcm_path,
            str(output_path),
            bitrate=MP3_BITRATE,
            gain=gain,
            tags={
                "title": clean_title,
                "artist": "Agentic Audiobook Studio",
            },
        )
    finally:
        if os.path.exists(pcm_path):
            os.remove(pcm_path)

    timing_payload: Dict[str, Any] = {
        "title": clean_title,
        "voice": narrator_voice,
        "mode": "multivoice",
        "duration_ms": total_pcm_bytes // BYTES_PER_MS,
        "paragraph_count": len(paragraphs),
        "word_count": total_spoken_words,
        "paragraphs": paragraphs,
    }

    if timing_output_path is not None:
        timing_output_path.parent.mkdir(parents=True, exist_ok=True)
        timing_output_path.write_text(
            json.dumps(timing_payload, ensure_ascii=False), encoding="utf-8"
        )

    return timing_payload


# ---------------------------------------------------------------------------
# Public API called by app/main.py
# ---------------------------------------------------------------------------

async def synthesize_and_stitch_async(
    script: ChapterScript,
    output_path: str | Path,
    timing_output_path: Optional[str | Path] = None,
) -> str:
    """Async entrypoint for generating a multi-voice MP3 (+ optional word timings)."""
    if not script.lines:
        raise ValueError("ChapterScript contains no lines to synthesize.")

    _ensure_ffmpeg()
    out_file = Path(output_path)
    timing_file = Path(timing_output_path) if timing_output_path is not None else None

    with tempfile.TemporaryDirectory(prefix="audiobook_clips_") as tmp:
        clip_results, narrator_voice = await _generate_all_clips(script, Path(tmp))
        _stitch_clips(
            clip_results,
            out_file,
            script.chapter_title,
            narrator_voice,
            timing_output_path=timing_file,
        )

    return str(out_file)


def synthesize_and_stitch(
    script: ChapterScript,
    output_path: str | Path,
    timing_output_path: Optional[str | Path] = None,
) -> str:
    """Sync wrapper called inside FastAPI BackgroundTasks in app/main.py."""
    return _run_coro_sync(
        synthesize_and_stitch_async(
            script, output_path, timing_output_path=timing_output_path
        )
    )


# ---------------------------------------------------------------------------
# Quick standalone smoke test: python -m app.audio
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sample_script = ChapterScript(
        chapter_title="The Brass Key",
        characters=[
            CharacterVoice(
                name="Narrator",
                gender="male",
                tone="warm, steady British narrator",
                voice_id="en-GB-RyanNeural",
            ),
            CharacterVoice(
                name="Elias",
                gender="male",
                tone="calm, cautious older mentor",
                voice_id="en-US-ChristopherNeural",
            ),
            CharacterVoice(
                name="Maya",
                gender="female",
                tone="expressive, quick-thinking lead",
                voice_id="en-US-AriaNeural",
            ),
        ],
        lines=[
            ScriptLine(
                speaker="Narrator",
                text="Rain hammered against the arched window of the study. Elias wiped his spectacles and glanced toward the hallway.",
                emotion="tense",
                pause_after_ms=650,
            ),
            ScriptLine(
                speaker="Elias",
                text="You're certain nobody followed you?",
                emotion="whispering",
                pause_after_ms=300,
            ),
            ScriptLine(
                speaker="Narrator",
                text="he asked softly.",
                emotion="neutral",
                pause_after_ms=550,
            ),
            ScriptLine(
                speaker="Maya",
                text="Positive. I took the canal road and cut through the market.",
                emotion="serious",
                pause_after_ms=400,
            ),
            ScriptLine(
                speaker="Elias",
                text="That market's been closed since Tuesday.",
                emotion="tense",
                pause_after_ms=350,
            ),
            ScriptLine(
                speaker="Maya",
                text="Which is precisely why nobody was watching it.",
                emotion="wry",
                pause_after_ms=1000,
            ),
        ],
    )

    out = synthesize_and_stitch(
        sample_script,
        "output/smoke_test.mp3",
        timing_output_path="output/smoke_test.timing.json",
    )
    print(f"Generated multi-voice preview: {out}")
