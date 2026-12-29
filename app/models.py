from typing import List, Literal
from pydantic import BaseModel, Field


class CharacterVoice(BaseModel):
    name: str
    gender: Literal["male", "female", "neutral"]
    tone: str = Field(description="e.g. gravelly older mentor, upbeat young woman")
    voice_id: str = Field(description="Assigned TTS voice ID")


class ScriptLine(BaseModel):
    speaker: str = Field(description="Character name or 'Narrator'")
    text: str
    emotion: str = Field(default="neutral", description="e.g. whispering, tense, cheerful")
    pause_after_ms: int = Field(default=350, description="Pause after line in milliseconds")


class ChapterScript(BaseModel):
    chapter_title: str
    characters: List[CharacterVoice]
    lines: List[ScriptLine]
