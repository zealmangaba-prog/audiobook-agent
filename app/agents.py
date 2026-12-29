import json
import os
import random
import re
import time
from functools import lru_cache
from typing import Dict, List, Literal, Optional, Tuple, Type, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from dotenv import load_dotenv

load_dotenv()

from app.models import ChapterScript, CharacterVoice, ScriptLine

T = TypeVar("T", bound=BaseModel)

# Default model chain (override anytime via GEMINI_MODEL / GEMINI_FALLBACK_MODELS)
DEFAULT_PRIMARY_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODELS = (
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
)

# Chunking, pacing & retry settings
CHUNK_MAX_CHARS = 3500
CASTING_MAX_CHARS = 60000
ROLLING_CONTEXT_LINES = 5
CHUNK_PAUSE_SECONDS = float(os.getenv("GEMINI_CHUNK_PAUSE", "0.75"))
MAX_ATTEMPTS_PER_MODEL = max(1, int(os.getenv("GEMINI_MAX_ATTEMPTS", "2")))
BASE_RETRY_DELAY = 2.0

TRANSIENT_CODES = {429, 500, 502, 503, 504}
RETRY_MARKERS = (
    "503",
    "UNAVAILABLE",
    "429",
    "RESOURCE_EXHAUSTED",
    "500",
    "502",
    "504",
    "OVERLOADED",
    "DEADLINE_EXCEEDED",
    "TIMED OUT",
    "TIMEOUT",
)

DEFAULT_NARRATOR_VOICE = "en-GB-RyanNeural"

# Curated Microsoft Edge-TTS neural voices for distinct character archetypes
VOICE_CATALOG: Dict[str, Dict[str, str]] = {
    # Male voices
    "en-GB-RyanNeural": {
        "gender": "male",
        "style": "Warm, articulate British narrator (ideal default Narrator)",
    },
    "en-ZA-LukeNeural": {
        "gender": "male",
        "style": "Clear, natural South African male; grounded narrator or lead",
    },
    "en-US-ChristopherNeural": {
        "gender": "male",
        "style": "Calm, authoritative American male; mature or mentor tone",
    },
    "en-US-GuyNeural": {
        "gender": "male",
        "style": "Casual, expressive American male; everyday protagonist",
    },
    "en-US-EricNeural": {
        "gender": "male",
        "style": "Grounded, slightly deeper American male; serious or stoic",
    },
    "en-AU-WilliamNeural": {
        "gender": "male",
        "style": "Clear, relaxed Australian male; distinctive side character",
    },
    # Female voices
    "en-GB-SoniaNeural": {
        "gender": "female",
        "style": "Polished, composed British female; strong narrator or lead",
    },
    "en-ZA-LeahNeural": {
        "gender": "female",
        "style": "Warm, natural South African female; engaging narrator or lead",
    },
    "en-GB-LibbyNeural": {
        "gender": "female",
        "style": "Bright, youthful British female; energetic or young lead",
    },
    "en-US-AriaNeural": {
        "gender": "female",
        "style": "Expressive, dynamic American female; dramatic dialogue",
    },
    "en-US-JennyNeural": {
        "gender": "female",
        "style": "Warm, approachable American female; conversational tone",
    },
    "en-AU-NatashaNeural": {
        "gender": "female",
        "style": "Natural, crisp Australian female; distinctive side character",
    },
}


# ---------------------------------------------------------------------------
# Internal Gemini response schemas
# (Kept without default values so Gemini structured-output conversion is clean)
# ---------------------------------------------------------------------------

class CastingOutput(BaseModel):
    chapter_title: str = Field(
        description="Short title for this chapter or excerpt."
    )
    characters: List[CharacterVoice] = Field(
        description="All speaking characters plus a 'Narrator' entry."
    )


class RawScriptLine(BaseModel):
    speaker: str = Field(
        description="Exact name from the Character Bible, or 'Narrator'."
    )
    text: str = Field(
        description="Spoken dialogue or narration text with no speaker label prefix."
    )
    emotion: str = Field(
        description="Short delivery cue such as neutral, whispering, tense, cheerful, or wry."
    )
    pause_after_ms: int = Field(
        description="Pause after this line in ms (250-500 dialogue, 600-900 beat, 1200-1800 scene break)."
    )


class ScriptChunkOutput(BaseModel):
    lines: List[RawScriptLine]


# ---------------------------------------------------------------------------
# Client, model chain & structured-output helper
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Export it in your terminal before running generation."
        )
    return genai.Client(api_key=api_key)


def _get_model_chain() -> List[str]:
    primary = (
        os.getenv("GEMINI_MODEL", DEFAULT_PRIMARY_MODEL).strip()
        or DEFAULT_PRIMARY_MODEL
    )
    raw_fallbacks = os.getenv("GEMINI_FALLBACK_MODELS")
    if raw_fallbacks is None:
        fallbacks = list(DEFAULT_FALLBACK_MODELS)
    else:
        # Setting GEMINI_FALLBACK_MODELS="" disables fallbacks intentionally
        fallbacks = [m.strip() for m in raw_fallbacks.split(",") if m.strip()]
    return list(dict.fromkeys([primary, *fallbacks]))


def _is_model_not_found(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code == 404:
        return True
    msg = str(exc).upper()
    return "404" in msg and "NOT_FOUND" in msg


def _is_transient_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code in TRANSIENT_CODES:
        return True
    msg = str(exc).upper()
    return any(marker in msg for marker in RETRY_MARKERS)


def _generate_structured(
    *,
    prompt: str,
    system_instruction: str,
    schema: Type[T],
    temperature: float = 0.2,
) -> T:
    client = _get_client()
    models = _get_model_chain()
    last_error: Optional[Exception] = None

    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        response_mime_type="application/json",
        response_schema=schema,
        temperature=temperature,
    )

    for model_name in models:
        for attempt in range(MAX_ATTEMPTS_PER_MODEL):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                if isinstance(response.parsed, schema):
                    return response.parsed
                if isinstance(response.parsed, dict):
                    return schema.model_validate(response.parsed)
                if response.text:
                    return schema.model_validate_json(response.text)
                raise ValueError("Gemini returned an empty structured response.")
            except Exception as exc:
                last_error = exc

                if _is_model_not_found(exc):
                    print(
                        f"[Gemini] {model_name} unavailable (404), trying next fallback..."
                    )
                    break

                if not _is_transient_error(exc):
                    raise RuntimeError(
                        f"Structured Gemini call failed for {schema.__name__}: {exc}"
                    ) from exc

                if attempt < MAX_ATTEMPTS_PER_MODEL - 1:
                    delay = BASE_RETRY_DELAY * (2 ** attempt) + random.uniform(0.0, 0.75)
                    print(
                        f"[Gemini] {model_name} hit transient error for {schema.__name__} "
                        f"(attempt {attempt + 1}/{MAX_ATTEMPTS_PER_MODEL}), retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
                else:
                    print(
                        f"[Gemini] {model_name} exhausted attempts for {schema.__name__}, "
                        "switching to next fallback model..."
                    )

    raise RuntimeError(
        f"Structured Gemini call failed for {schema.__name__}: {last_error}"
    ) from last_error


# ---------------------------------------------------------------------------
# Text chunking & voice guardrails
# ---------------------------------------------------------------------------

def _split_into_chunks(text: str, max_chars: int = CHUNK_MAX_CHARS) -> List[str]:
    """Splits text along paragraph boundaries without cutting mid-sentence where avoidable."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append("\n\n".join(current))
                current, current_len = [], 0
            sentences = re.split(r"(?<=[.!?])\s+", para)
            sub_buf: List[str] = []
            sub_len = 0
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                added = len(sent) + (1 if sub_buf else 0)
                if sub_buf and sub_len + added > max_chars:
                    chunks.append(" ".join(sub_buf))
                    sub_buf, sub_len = [sent], len(sent)
                else:
                    sub_buf.append(sent)
                    sub_len += added
            if sub_buf:
                chunks.append(" ".join(sub_buf))
            continue

        added_len = len(para) + (2 if current else 0)
        if current and current_len + added_len > max_chars:
            chunks.append("\n\n".join(current))
            current = [para]
            current_len = len(para)
        else:
            current.append(para)
            current_len += added_len

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _pick_fallback_voice(
    gender: Literal["male", "female", "neutral"],
    used_voices: set[str],
) -> str:
    """Chooses an unused matching-gender voice, falling back to any matching voice."""
    if gender == "neutral":
        if DEFAULT_NARRATOR_VOICE not in used_voices:
            return DEFAULT_NARRATOR_VOICE
        candidates = list(VOICE_CATALOG.keys())
    else:
        candidates = [
            vid for vid, meta in VOICE_CATALOG.items() if meta["gender"] == gender
        ]

    for vid in candidates:
        if vid not in used_voices:
            return vid
    return candidates[0] if candidates else DEFAULT_NARRATOR_VOICE


def _validate_cast(
    casting: CastingOutput,
    narrator_voice: Optional[str] = None,
) -> Tuple[str, List[CharacterVoice]]:
    """Ensures Narrator exists, claims its voice first, deduplicates names, and enforces valid voices."""
    preferred_narrator = (
        narrator_voice.strip()
        if narrator_voice and narrator_voice.strip()
        else None
    )

    seen_names: set[str] = set()
    narrator_raw: Optional[CharacterVoice] = None
    others_raw: List[CharacterVoice] = []

    for char in casting.characters:
        raw_name = char.name.strip()
        if not raw_name:
            continue
        key = raw_name.casefold()
        if key in seen_names:
            continue
        seen_names.add(key)

        if key == "narrator":
            narrator_raw = char
        else:
            others_raw.append(char)

    used_voices: set[str] = set()
    validated: List[CharacterVoice] = []

    # 1. Lock in Narrator first so no other character steals the Narrator voice
    if narrator_raw is not None:
        raw_voice = narrator_raw.voice_id.strip()
        if preferred_narrator:
            n_voice = preferred_narrator
        elif raw_voice in VOICE_CATALOG:
            n_voice = raw_voice
        else:
            n_voice = DEFAULT_NARRATOR_VOICE

        n_gender: Literal["male", "female", "neutral"] = narrator_raw.gender
        if n_voice in VOICE_CATALOG:
            n_gender = VOICE_CATALOG[n_voice]["gender"]  # type: ignore[assignment]

        n_tone = narrator_raw.tone.strip() or "warm, steady third-person narrator"
    else:
        n_voice = preferred_narrator or DEFAULT_NARRATOR_VOICE
        n_gender = (
            VOICE_CATALOG[n_voice]["gender"]  # type: ignore[assignment]
            if n_voice in VOICE_CATALOG
            else "neutral"
        )
        n_tone = "warm, steady third-person narrator"

    used_voices.add(n_voice)
    validated.append(
        CharacterVoice(
            name="Narrator",
            gender=n_gender,
            tone=n_tone,
            voice_id=n_voice,
        )
    )

    # 2. Assign distinct voices to remaining speaking characters
    for char in others_raw:
        voice_id = char.voice_id.strip()
        if voice_id not in VOICE_CATALOG or voice_id in used_voices:
            voice_id = _pick_fallback_voice(char.gender, used_voices)

        used_voices.add(voice_id)
        validated.append(
            CharacterVoice(
                name=char.name.strip(),
                gender=char.gender,
                tone=char.tone.strip() or "natural narrative delivery",
                voice_id=voice_id,
            )
        )

    chapter_title = casting.chapter_title.strip() or "Untitled Chapter"
    return chapter_title, validated


def override_character_voice(
    script: ChapterScript,
    character_name: str,
    new_voice_id: str,
) -> ChapterScript:
    """Returns a copy of ChapterScript with one character's (or Narrator's) voice updated."""
    target_key = character_name.strip().casefold()
    clean_voice = new_voice_id.strip()
    if not target_key or not clean_voice:
        raise ValueError("Both character_name and new_voice_id are required.")

    updated_chars: List[CharacterVoice] = []
    matched = False
    for char in script.characters:
        if char.name.strip().casefold() == target_key:
            gender = char.gender
            if clean_voice in VOICE_CATALOG:
                gender = VOICE_CATALOG[clean_voice]["gender"]  # type: ignore[assignment]
            updated_chars.append(
                char.model_copy(update={"voice_id": clean_voice, "gender": gender})
            )
            matched = True
        else:
            updated_chars.append(char)

    if not matched:
        raise ValueError(f"Character '{character_name}' was not found in this script.")

    return script.model_copy(update={"characters": updated_chars})


def _normalize_script_lines(
    raw_lines: List[RawScriptLine],
    cast: List[CharacterVoice],
) -> List[ScriptLine]:
    """Maps speakers strictly to the Character Bible and clamps pause timing."""
    name_map = {c.name.casefold(): c.name for c in cast}
    cleaned_lines: List[ScriptLine] = []

    for item in raw_lines:
        text = item.text.strip()
        if not text:
            continue

        speaker_key = item.speaker.strip().casefold()
        speaker = name_map.get(speaker_key, "Narrator")
        emotion = item.emotion.strip().lower() or "neutral"
        pause_ms = max(100, min(2500, int(item.pause_after_ms)))

        cleaned_lines.append(
            ScriptLine(
                speaker=speaker,
                text=text,
                emotion=emotion,
                pause_after_ms=pause_ms,
            )
        )

    return cleaned_lines


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------

def run_casting_director(
    raw_text: str,
    narrator_voice: Optional[str] = None,
) -> Tuple[str, List[CharacterVoice]]:
    """Agent 1: Identifies characters and assigns distinct voices from VOICE_CATALOG."""
    sample_text = raw_text[:CASTING_MAX_CHARS]
    voice_menu = "\n".join(
        f"- {vid} ({meta['gender']}): {meta['style']}"
        for vid, meta in VOICE_CATALOG.items()
    )

    narrator_rule = ""
    if narrator_voice and narrator_voice.strip():
        narrator_rule = (
            f"\n5. The user selected '{narrator_voice.strip()}' for the Narrator. "
            "Use it for 'Narrator' and do not assign it to other characters."
        )

    system_instruction = (
        "You are an expert audiobook Casting Director. "
        "Analyze the chapter text and produce a concise Character Bible for multi-voice narration.\n"
        "Rules:\n"
        "1. Always include an entry named exactly 'Narrator'.\n"
        "2. Include every character who actually speaks dialogue.\n"
        "3. Assign each character a distinct voice_id ONLY from the provided voice catalog.\n"
        "4. Match gender and tone carefully (avoid giving the Narrator's voice to a main character "
        "unless there are more characters of that gender than voices available)."
        f"{narrator_rule}"
    )

    prompt = (
        f"Available Voice Catalog:\n{voice_menu}\n\n"
        f"Chapter Text:\n\"\"\"\n{sample_text}\n\"\"\""
    )

    raw_cast = _generate_structured(
        prompt=prompt,
        system_instruction=system_instruction,
        schema=CastingOutput,
        temperature=0.1,
    )
    return _validate_cast(raw_cast, narrator_voice=narrator_voice)


def run_scriptwriter_chunk(
    chunk_text: str,
    cast: List[CharacterVoice],
    previous_lines: List[ScriptLine],
) -> List[ScriptLine]:
    """Agent 2: Converts prose into attributed dialogue/narration lines with pacing cues."""
    cast_json = json.dumps([c.model_dump() for c in cast], indent=2)

    if previous_lines:
        recent_context = json.dumps(
            [
                {"speaker": line.speaker, "text": line.text}
                for line in previous_lines[-ROLLING_CONTEXT_LINES:]
            ],
            indent=2,
        )
    else:
        recent_context = "None (this is the start of the chapter)."

    system_instruction = (
        "You are an audiobook Scriptwriter preparing prose for multi-voice recording.\n"
        "Rules:\n"
        "1. Preserve every meaningful sentence and line of dialogue verbatim—do NOT summarize or skip text.\n"
        "2. Split narration and spoken dialogue into separate lines. Keep dialogue tags like "
        "'he whispered' or 'she asked' on the Narrator line, and the spoken quote on the character line.\n"
        "3. Strip outer quotation marks from spoken dialogue lines (keep the words intact).\n"
        "4. Every speaker MUST match an exact name from the Character Bible (or 'Narrator').\n"
        "5. Use the Previous Lines Context to resolve unattributed back-and-forth dialogue accurately.\n"
        "6. Set pause_after_ms thoughtfully: 250-500ms between normal lines, 600-900ms for dramatic beats, "
        "1200-1800ms for scene or paragraph breaks."
    )

    prompt = (
        f"Character Bible:\n{cast_json}\n\n"
        f"Previous Lines Context (for speaker continuity only—do NOT repeat these lines):\n"
        f"{recent_context}\n\n"
        f"Current Passage to Convert:\n\"\"\"\n{chunk_text}\n\"\"\""
    )

    output = _generate_structured(
        prompt=prompt,
        system_instruction=system_instruction,
        schema=ScriptChunkOutput,
        temperature=0.1,
    )
    return _normalize_script_lines(output.lines, cast)


# ---------------------------------------------------------------------------
# Public orchestrator called by app/main.py
# ---------------------------------------------------------------------------

def run_casting_and_script_agents(
    raw_text: str,
    narrator_voice: Optional[str] = None,
) -> ChapterScript:
    """Runs the Casting Director, Scriptwriter (chunked), and QA normalizers end-to-end."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Uploaded text is empty.")

    chapter_title, cast = run_casting_director(raw_text, narrator_voice=narrator_voice)
    chunks = _split_into_chunks(raw_text, max_chars=CHUNK_MAX_CHARS)

    all_lines: List[ScriptLine] = []
    for idx, chunk in enumerate(chunks):
        if idx > 0 and CHUNK_PAUSE_SECONDS > 0:
            time.sleep(CHUNK_PAUSE_SECONDS)
        chunk_lines = run_scriptwriter_chunk(
            chunk_text=chunk,
            cast=cast,
            previous_lines=all_lines,
        )
        all_lines.extend(chunk_lines)

    return ChapterScript(
        chapter_title=chapter_title,
        characters=cast,
        lines=all_lines,
    )


# ---------------------------------------------------------------------------
# Quick standalone smoke test: python -m app.agents
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sample_excerpt = '''
    Rain hammered against the arched window of the study. Elias wiped his spectacles
    and glanced toward the hallway.

    "You're certain nobody followed you?" he asked softly.

    Maya shook out her coat and dropped a brass key onto the desk. "Positive. I took
    the canal road and cut through the market."

    "That market's been closed since Tuesday."

    "Which is precisely why nobody was watching it." She smiled, though her hands
    were shaking.
    '''

    result = run_casting_and_script_agents(sample_excerpt)
    print(result.model_dump_json(indent=2))
