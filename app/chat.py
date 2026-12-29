import re
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from app.agents import VOICE_CATALOG, _generate_structured

# Locale keyword -> edge-tts Locale prefix
LOCALE_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("en-ZA", re.compile(r"\b(south\s+african?|en-za|za)\b|\bSA\b", re.IGNORECASE)),
    ("en-GB", re.compile(r"\b(british|uk|u\.k\.|england|english\s+uk|scottish|welsh|en-gb)\b", re.IGNORECASE)),
    ("en-US", re.compile(r"\b(american|usa|u\.s\.a\.?|en-us)\b|\bUS\b")),
    ("en-AU", re.compile(r"\b(australian?|aussie|aus|en-au)\b", re.IGNORECASE)),
    ("en-CA", re.compile(r"\b(canadian?|canada|en-ca)\b", re.IGNORECASE)),
    ("en-IE", re.compile(r"\b(irish|ireland|en-ie)\b", re.IGNORECASE)),
    ("en-NG", re.compile(r"\b(nigerian?|nigeria|en-ng)\b", re.IGNORECASE)),
    ("en-KE", re.compile(r"\b(kenyan?|kenya|en-ke)\b", re.IGNORECASE)),
    ("en-IN", re.compile(r"\b(indian?|india|en-in)\b", re.IGNORECASE)),
]

MALE_RE = re.compile(r"\b(male|man|guy|boy|masculine|deep(?:er)?|baritone)\b", re.IGNORECASE)
FEMALE_RE = re.compile(r"\b(female|woman|lady|girl|feminine)\b", re.IGNORECASE)

MULTIVOICE_RE = re.compile(
    r"\b(multi[\s-]?voice|full\s+cast|radio\s+play|character\s+voices|dramati[sz]ed|cast\s+mode)\b",
    re.IGNORECASE,
)
READALONG_RE = re.compile(
    r"\b(read[\s-]?along|single\s+(?:voice|narrator)|solo\s+narrator|karaoke)\b",
    re.IGNORECASE,
)
LIST_VOICES_RE = re.compile(
    r"\b(list|show|what|which|available|browse|see|find)\b.*\b(voices?|accents?|narrators?)\b"
    r"|\b(voices?|accents?)\s+(do\s+you\s+have|are\s+available)\b",
    re.IGNORECASE,
)
SHOW_CAST_RE = re.compile(
    r"\b(who(?:'s|\s+is)\s+in\s+the\s+cast|show\s+(?:the\s+)?cast|list\s+(?:the\s+)?characters|current\s+cast|current\s+voice)\b",
    re.IGNORECASE,
)
HELP_RE = re.compile(r"^\s*(help|\?|commands|what\s+can\s+you\s+do)\b", re.IGNORECASE)
CHANGE_VERB_RE = re.compile(
    r"\b(switch|change|set|make|use|give|try|swap|assign|pick|choose|update)\b",
    re.IGNORECASE,
)
ANOTHER_VOICE_RE = re.compile(
    r"\b(another|different|new|other)\b",
    re.IGNORECASE,
)
MODE_SWITCH_RE = re.compile(
    r"\b(switch|convert|turn|change|redo|regenerate|make)\b",
    re.IGNORECASE,
)


class ChatDirectorAction(BaseModel):
    """Gemini structured output schema (kept free of defaults for clean conversion)."""

    action: Literal[
        "change_voice",
        "list_voices",
        "switch_to_multivoice",
        "switch_to_readalong",
        "show_cast",
        "answer_question",
        "help",
    ] = Field(description="Single best action matching the user's request.")
    character: str = Field(
        description="Exact character name from the cast (or 'Narrator') when action is change_voice; else empty string."
    )
    voice_query: str = Field(
        description="Voice name, ID, accent, or gender preference (e.g. 'Luke', 'en-ZA-LeahNeural', 'British female'); else empty string."
    )
    reply: str = Field(
        description="Concise, helpful reply to display in chat. Answer chapter/cast questions directly here."
    )


def _friendly_name(voice_id: str, locale: str) -> str:
    base = voice_id.replace("Neural", "")
    if locale and base.startswith(f"{locale}-"):
        base = base[len(locale) + 1 :]
    return base.replace("Multilingual", "").strip() or base


def _detect_locale_hint(text: str) -> Optional[str]:
    for locale, pattern in LOCALE_PATTERNS:
        if pattern.search(text):
            return locale
    return None


def _detect_gender_hint(text: str) -> Optional[str]:
    has_female = bool(FEMALE_RE.search(text))
    has_male = bool(MALE_RE.search(text))
    if has_female and not has_male:
        return "Female"
    if has_male and not has_female:
        return "Male"
    return None


def filter_voices(
    voices: List[Dict[str, str]],
    query: str = "",
    limit: int = 12,
) -> List[Dict[str, str]]:
    """Filters available voices by optional locale, gender, or name hints."""
    locale_hint = _detect_locale_hint(query)
    gender_hint = _detect_gender_hint(query)
    q_lower = query.strip().lower()

    results: List[Dict[str, str]] = []
    for v in voices:
        vid = v.get("id", "")
        locale = v.get("locale", "")
        gender = v.get("gender", "")
        friendly = _friendly_name(vid, locale).lower()

        if locale_hint and locale.lower() != locale_hint.lower():
            continue
        if gender_hint and gender.lower() != gender_hint.lower():
            continue
        if not locale_hint and not gender_hint and q_lower:
            tokens = [t for t in re.split(r"[^a-z0-9-]+", q_lower) if len(t) >= 3]
            stop = {"list", "show", "what", "which", "voices", "voice", "available", "have", "you", "give", "some", "all", "accent", "accents"}
            meaningful = [t for t in tokens if t not in stop]
            if meaningful and not any(t in vid.lower() or t in locale.lower() or t in friendly for t in meaningful):
                continue
        results.append(v)

    return results[:limit]


def match_voice(
    query: str,
    voices: List[Dict[str, str]],
    exclude_voice_id: Optional[str] = None,
) -> Optional[Dict[str, str]]:
    """Scores real edge-tts voices against natural text. Returns None if no voice hint exists."""
    text = (query or "").strip()
    if not text or not voices:
        return None

    text_lower = text.lower()
    locale_hint = _detect_locale_hint(text)
    gender_hint = _detect_gender_hint(text)
    avoid_current = bool(exclude_voice_id and ANOTHER_VOICE_RE.search(text))

    best_score = 0
    best_voice: Optional[Dict[str, str]] = None

    for v in voices:
        vid = v.get("id", "")
        locale = v.get("locale", "")
        gender = v.get("gender", "")
        friendly = _friendly_name(vid, locale)

        score = 0
        # Exact full voice ID match (e.g. en-ZA-LukeNeural)
        if vid.lower() in text_lower:
            score += 100
        # Friendly name match (e.g. "luke", "leah", "ryan", "sonia")
        elif friendly and re.search(rf"\b{re.escape(friendly.lower())}\b", text_lower):
            score += 45

        if locale_hint and locale.lower() == locale_hint.lower():
            score += 15
        if gender_hint and gender.lower() == gender_hint.lower():
            score += 8

        # Small nudge for curated catalog voices when only accent/gender is specified
        if score > 0 and vid in VOICE_CATALOG:
            score += 2
        if score > 0 and exclude_voice_id and vid.lower() == exclude_voice_id.lower():
            if avoid_current or (locale_hint or gender_hint):
                score -= 20

        if score > best_score:
            best_score = score
            best_voice = v

    return best_voice if best_score > 0 else None


def parse_upload_intent(
    message: str,
    explicit_mode: str,
    voices: List[Dict[str, str]],
) -> Tuple[str, Optional[str]]:
    """Determines generation mode and optional narrator voice when a file is uploaded."""
    clean_explicit = (explicit_mode or "auto").strip().lower()
    if clean_explicit in {"readalong", "multivoice"}:
        mode = clean_explicit
    elif MULTIVOICE_RE.search(message or ""):
        mode = "multivoice"
    else:
        mode = "readalong"

    matched = match_voice(message or "", voices)
    narrator_voice = matched["id"] if matched else None
    return mode, narrator_voice


def _find_mentioned_character(
    message: str,
    cast: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    msg_lower = message.lower()
    # Check non-narrator characters first so "Give Maya a British voice" beats generic defaults
    sorted_cast = sorted(
        cast,
        key=lambda c: (0 if str(c.get("name", "")).lower() != "narrator" else 1, -len(str(c.get("name", "")))),
    )
    for member in sorted_cast:
        name = str(member.get("name", "")).strip()
        if not name:
            continue
        if re.search(rf"\b{re.escape(name.lower())}\b", msg_lower):
            return member
    return None


def _current_voice_for(cast: List[Dict[str, Any]], character_name: str, fallback: Optional[str]) -> Optional[str]:
    key = character_name.strip().casefold()
    for member in cast:
        if str(member.get("name", "")).strip().casefold() == key:
            return member.get("voice_id") or member.get("voice") or fallback
    return fallback


def _deterministic_action(
    message: str,
    job: Optional[Dict[str, Any]],
    voices: List[Dict[str, str]],
) -> Optional[ChatDirectorAction]:
    text = (message or "").strip()
    if not text:
        return None

    cast = job.get("cast", []) if job else []
    mode = job.get("mode", "readalong") if job else "readalong"

    if HELP_RE.search(text):
        return ChatDirectorAction(
            action="help",
            character="",
            voice_query="",
            reply=(
                "Attach a .txt, .pdf, .epub, or .docx chapter and I'll generate a synced Read-Along audiobook "
                "(or a Multi-Voice Cast if you ask). Once it's ready, try saying:\n"
                "• \"Switch the narrator to Luke\"\n"
                "• \"Give Maya a British female voice\"\n"
                "• \"What South African voices do you have?\"\n"
                "• \"Convert this to multi-voice mode\"\n"
                "• \"Summarize what happens in this chapter\""
            ),
        )

    if LIST_VOICES_RE.search(text):
        return ChatDirectorAction(
            action="list_voices",
            character="",
            voice_query=text,
            reply="",
        )

    if SHOW_CAST_RE.search(text):
        return ChatDirectorAction(
            action="show_cast",
            character="",
            voice_query="",
            reply="",
        )

    if MODE_SWITCH_RE.search(text):
        if MULTIVOICE_RE.search(text) and (not job or mode != "multivoice"):
            return ChatDirectorAction(
                action="switch_to_multivoice",
                character="",
                voice_query=text,
                reply="Switching this chapter to Multi-Voice Cast mode.",
            )
        if READALONG_RE.search(text) and (not job or mode != "readalong"):
            return ChatDirectorAction(
                action="switch_to_readalong",
                character="",
                voice_query=text,
                reply="Switching this chapter to Read-Along mode.",
            )

    if not job and CHANGE_VERB_RE.search(text):
        matched = match_voice(text, voices)
        if matched and (
            re.search(r"\b(narrator|voice|accent|character)\b", text, re.IGNORECASE)
            or matched["id"].lower() in text.lower()
            or re.search(
                rf"\b{re.escape(_friendly_name(matched['id'], matched['locale']).lower())}\b",
                text,
                re.IGNORECASE,
            )
        ):
            return ChatDirectorAction(
                action="change_voice",
                character="Narrator",
                voice_query=matched["id"],
                reply="",
            )

    if job and CHANGE_VERB_RE.search(text):
        mentioned_char = _find_mentioned_character(text, cast)
        target_name = mentioned_char["name"] if mentioned_char else "Narrator"
        current_vid = _current_voice_for(cast, target_name, job.get("narrator_voice"))
        matched = match_voice(text, voices, exclude_voice_id=current_vid)
        if matched:
            return ChatDirectorAction(
                action="change_voice",
                character=target_name,
                voice_query=matched["id"],
                reply=f"Switching {target_name} to {matched['label']}.",
            )

    # Also allow bare voice name mentions when user asks casually (e.g. "Luke please")
    if job and len(text.split()) <= 4:
        matched = match_voice(text, voices, exclude_voice_id=job.get("narrator_voice"))
        if matched:
            return ChatDirectorAction(
                action="change_voice",
                character="Narrator",
                voice_query=matched["id"],
                reply=f"Switching Narrator to {matched['label']}.",
            )

    return None


def decide_chat_action(
    message: str,
    job: Optional[Dict[str, Any]],
    source_excerpt: str,
    voices: List[Dict[str, str]],
) -> ChatDirectorAction:
    """Routes a user chat message using fast local rules first, falling back to Gemini."""
    fast = _deterministic_action(message, job, voices)
    if fast is not None:
        return fast

    # Gemini fallback for open-ended commands, tone descriptions, and chapter Q&A
    cast_summary = "None loaded yet."
    job_context = "No chapter is currently loaded."
    if job:
        cast_items = [
            f"- {c.get('name', 'Role')}: {c.get('voice_id') or c.get('voice', '')} ({c.get('tone') or c.get('role', '')})"
            for c in job.get("cast", [])
        ]
        cast_summary = "\n".join(cast_items) if cast_items else "Not cast yet."
        job_context = (
            f"Active job: {job.get('filename', 'chapter')} | "
            f"mode={job.get('mode', 'readalong')} | "
            f"status={job.get('status', 'unknown')} | "
            f"narrator_voice={job.get('narrator_voice') or 'auto'}"
        )

    voice_sample = "\n".join(f"- {v['id']}: {v['label']}" for v in voices[:35])
    excerpt_block = source_excerpt[:6000].strip() if source_excerpt else "(No chapter text loaded.)"

    system_instruction = (
        "You are the Studio Director assistant inside Agentic Audiobook Studio. "
        "Decide the best action for the user's message and write a concise, friendly reply.\n"
        "Actions:\n"
        "- change_voice: user wants to change the narrator or a character's voice.\n"
        "- list_voices: user wants to browse/filter available voices or accents.\n"
        "- switch_to_multivoice: user wants to convert the active chapter to multi-voice cast mode.\n"
        "- switch_to_readalong: user wants to convert the active chapter to single-narrator read-along mode.\n"
        "- show_cast: user asks who is in the cast or which voices are assigned.\n"
        "- answer_question: user asks a question about the chapter text, audiobook workflow, or anything conversational.\n"
        "- help: user asks how to use the app.\n"
        "Only choose change_voice/switch_to_multivoice/switch_to_readalong/show_cast if an active chapter is loaded. "
        "When replying about the chapter, stay grounded strictly in the provided Chapter Excerpt."
    )

    prompt = (
        f"{job_context}\n\n"
        f"Current Cast:\n{cast_summary}\n\n"
        f"Sample Available Voices:\n{voice_sample}\n\n"
        f"Chapter Excerpt:\n\"\"\"\n{excerpt_block}\n\"\"\"\n\n"
        f"User Message:\n{message}"
    )

    try:
        return _generate_structured(
            prompt=prompt,
            system_instruction=system_instruction,
            schema=ChatDirectorAction,
            temperature=0.2,
        )
    except Exception:
        return ChatDirectorAction(
            action="help",
            character="",
            voice_query="",
            reply=(
                "I couldn't reach the Gemini director right now, though direct commands still work offline. "
                "Try attaching a chapter, saying \"What South African voices do you have?\", or typing "
                "\"Switch narrator to Luke\"."
            ),
        )
