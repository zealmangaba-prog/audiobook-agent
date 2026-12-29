from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest
from fastapi.testclient import TestClient

from app import chat, main
from app.chat import ChatDirectorAction
from app.models import ChapterScript, CharacterVoice, ScriptLine

TEST_VOICES: List[Dict[str, str]] = [
    {
        "id": "en-ZA-LeahNeural",
        "locale": "en-ZA",
        "gender": "Female",
        "label": "Leah — en-ZA (Female)",
    },
    {
        "id": "en-ZA-LukeNeural",
        "locale": "en-ZA",
        "gender": "Male",
        "label": "Luke — en-ZA (Male)",
    },
    {
        "id": "en-GB-LibbyNeural",
        "locale": "en-GB",
        "gender": "Female",
        "label": "Libby — en-GB (Female)",
    },
    {
        "id": "en-GB-RyanNeural",
        "locale": "en-GB",
        "gender": "Male",
        "label": "Ryan — en-GB (Male)",
    },
    {
        "id": "en-GB-SoniaNeural",
        "locale": "en-GB",
        "gender": "Female",
        "label": "Sonia — en-GB (Female)",
    },
    {
        "id": "en-US-AriaNeural",
        "locale": "en-US",
        "gender": "Female",
        "label": "Aria — en-US (Female)",
    },
    {
        "id": "en-US-AvaNeural",
        "locale": "en-US",
        "gender": "Female",
        "label": "Ava — en-US (Female)",
    },
    {
        "id": "en-US-ChristopherNeural",
        "locale": "en-US",
        "gender": "Male",
        "label": "Christopher — en-US (Male)",
    },
]


# ---------------------------------------------------------------------------
# Fixtures & seed helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def recorded_tasks(monkeypatch: pytest.MonkeyPatch) -> List[Tuple[Any, ...]]:
    """Captures queued background tasks without calling edge-tts or Gemini."""
    tasks: List[Tuple[Any, ...]] = []

    def _fake_readalong(job_id: str, raw_text: str, narrator_voice: str) -> None:
        tasks.append(("readalong", job_id, raw_text, narrator_voice))

    def _fake_multivoice(
        job_id: str, raw_text: str, narrator_voice: Optional[str] = None
    ) -> None:
        tasks.append(("multivoice", job_id, raw_text, narrator_voice))

    def _fake_resynth(job_id: str, script: ChapterScript) -> None:
        tasks.append(("multivoice_resynth", job_id, script))

    monkeypatch.setattr(main, "process_readalong_job", _fake_readalong)
    monkeypatch.setattr(main, "process_multivoice_job", _fake_multivoice)
    monkeypatch.setattr(main, "process_multivoice_resynth_job", _fake_resynth)
    return tasks


@pytest.fixture(autouse=True)
def isolated_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recorded_tasks: List[Tuple[Any, ...]],
) -> None:
    """Isolates disk output, in-memory state, and blocks accidental live LLM calls."""
    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(main, "jobs", {})
    monkeypatch.setattr(main, "_voice_cache", {"en-": list(TEST_VOICES)})

    def _block_llm(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Unexpected Gemini call during offline unit test.")

    monkeypatch.setattr(chat, "_generate_structured", _block_llm)


@pytest.fixture
def client() -> TestClient:
    with TestClient(main.app) as test_client:
        yield test_client


def _seed_readalong_job(
    job_id: str = "a1b2c3d4",
    status: str = "completed",
    text: str = "Sample chapter text.",
    narrator_voice: str = "en-GB-RyanNeural",
) -> Dict[str, Any]:
    (main.OUTPUT_DIR / f"{job_id}.source.txt").write_text(text, encoding="utf-8")
    job: Dict[str, Any] = {
        "job_id": job_id,
        "filename": "chapter_01.txt",
        "mode": "readalong",
        "narrator_voice": narrator_voice,
        "status": status,
        "version": 1,
        "cast": [
            {
                "name": "Narrator",
                "voice_id": narrator_voice,
                "voice": narrator_voice,
                "role": "Read-Along Voice (edge-tts)",
            }
        ],
        "error": None,
    }
    main._save_job(job)
    return job


def _seed_multivoice_job(
    job_id: str = "b2c3d4e5",
    status: str = "completed",
    text: str = "Rain hammered against the window.",
) -> Dict[str, Any]:
    script = ChapterScript(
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
                tone="calm mentor",
                voice_id="en-US-ChristopherNeural",
            ),
            CharacterVoice(
                name="Maya",
                gender="female",
                tone="expressive lead",
                voice_id="en-US-AriaNeural",
            ),
        ],
        lines=[
            ScriptLine(
                speaker="Narrator",
                text=text,
                emotion="tense",
                pause_after_ms=500,
            ),
            ScriptLine(
                speaker="Maya",
                text="Positive.",
                emotion="serious",
                pause_after_ms=350,
            ),
        ],
    )
    (main.OUTPUT_DIR / f"{job_id}.source.txt").write_text(text, encoding="utf-8")
    (main.OUTPUT_DIR / f"{job_id}.script.json").write_text(
        script.model_dump_json(indent=2), encoding="utf-8"
    )
    job: Dict[str, Any] = {
        "job_id": job_id,
        "filename": "brass_key.txt",
        "mode": "multivoice",
        "chapter_title": script.chapter_title,
        "narrator_voice": "en-GB-RyanNeural",
        "status": status,
        "version": 1,
        "cast": [c.model_dump() for c in script.characters],
        "error": None,
    }
    main._save_job(job)
    return job


# ---------------------------------------------------------------------------
# 1. /health limits
# ---------------------------------------------------------------------------

def test_health_reports_limits_and_formats(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()

    assert body["status"] == "ok"
    assert body["supported_formats"] == [".docx", ".epub", ".pdf", ".txt"]
    assert body["modes"] == ["readalong", "multivoice"]
    assert body["limits"] == {
        "max_upload_mb": main.MAX_UPLOAD_MB,
        "max_text_words": main.MAX_TEXT_WORDS,
        "max_text_chars": main.MAX_TEXT_CHARS,
    }


def test_health_reflects_overridden_limits(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "MAX_UPLOAD_MB", 2.5)
    monkeypatch.setattr(main, "MAX_TEXT_WORDS", 500)
    monkeypatch.setattr(main, "MAX_TEXT_CHARS", 4000)

    body = client.get("/health").json()
    assert body["limits"] == {
        "max_upload_mb": 2.5,
        "max_text_words": 500,
        "max_text_chars": 4000,
    }


# ---------------------------------------------------------------------------
# 2. 413 oversized uploads & 400 excessive word/char counts (/generate & /chat)
# ---------------------------------------------------------------------------

def test_generate_413_oversized_upload(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    recorded_tasks: List[Tuple[Any, ...]],
) -> None:
    monkeypatch.setattr(main, "MAX_UPLOAD_MB", 0.001)
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 1024)

    resp = client.post(
        "/generate",
        files={"file": ("big.txt", b"a" * 1025, "text/plain")},
    )
    assert resp.status_code == 413
    assert "upload limit" in resp.json()["detail"]
    assert recorded_tasks == []


def test_generate_exact_upload_byte_limit_allowed(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    recorded_tasks: List[Tuple[Any, ...]],
) -> None:
    monkeypatch.setattr(main, "MAX_UPLOAD_MB", 0.001)
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 1024)

    resp = client.post(
        "/generate",
        files={"file": ("exact.txt", b"a" * 1024, "text/plain")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "queued"
    assert body["mode"] == "readalong"
    assert len(recorded_tasks) == 1
    assert recorded_tasks[0][0] == "readalong"


def test_generate_400_excessive_word_count(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    recorded_tasks: List[Tuple[Any, ...]],
) -> None:
    monkeypatch.setattr(main, "MAX_TEXT_WORDS", 10)
    monkeypatch.setattr(main, "MAX_TEXT_CHARS", 500)

    payload = " ".join(["word"] * 11).encode("utf-8")
    resp = client.post(
        "/generate",
        files={"file": ("many_words.txt", payload, "text/plain")},
    )
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert "11 words" in detail
    assert "max 10" in detail
    assert recorded_tasks == []


def test_generate_400_excessive_char_count(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    recorded_tasks: List[Tuple[Any, ...]],
) -> None:
    monkeypatch.setattr(main, "MAX_TEXT_WORDS", 500)
    monkeypatch.setattr(main, "MAX_TEXT_CHARS", 50)

    resp = client.post(
        "/generate",
        files={"file": ("many_chars.txt", b"a" * 51, "text/plain")},
    )
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert "51 chars" in detail
    assert "max 50" in detail
    assert recorded_tasks == []


def test_generate_exact_word_and_char_boundary_allowed(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    recorded_tasks: List[Tuple[Any, ...]],
) -> None:
    monkeypatch.setattr(main, "MAX_TEXT_WORDS", 5)
    monkeypatch.setattr(main, "MAX_TEXT_CHARS", 20)

    # 14 chars, 5 words -> right on word limit and under char limit
    resp = client.post(
        "/generate",
        files={"file": ("ok.txt", b"aa bb cc dd ee", "text/plain")},
    )
    assert resp.status_code == 200
    assert len(recorded_tasks) == 1


def test_chat_upload_guardrails_return_error_action(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    recorded_tasks: List[Tuple[Any, ...]],
) -> None:
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 100)
    monkeypatch.setattr(main, "MAX_TEXT_WORDS", 5)
    monkeypatch.setattr(main, "MAX_TEXT_CHARS", 200)

    too_big = client.post(
        "/chat",
        data={"message": "Read this"},
        files={"file": ("huge.txt", b"x" * 101, "text/plain")},
    )
    assert too_big.status_code == 200
    big_body = too_big.json()
    assert big_body["action"] == "error"
    assert big_body["job"] is None
    assert "upload limit" in big_body["reply"]

    too_many_words = client.post(
        "/chat",
        data={"message": "Read this"},
        files={"file": ("wordy.txt", b"one two three four five six", "text/plain")},
    )
    assert too_many_words.status_code == 200
    word_body = too_many_words.json()
    assert word_body["action"] == "error"
    assert word_body["job"] is None
    assert "max 5" in word_body["reply"]
    assert recorded_tasks == []


# ---------------------------------------------------------------------------
# 3. /chat voice commands, uploads & mode switching
# ---------------------------------------------------------------------------

def test_chat_empty_message_without_file_returns_400(client: TestClient) -> None:
    resp = client.post("/chat", data={"message": "   "})
    assert resp.status_code == 400
    assert "attach a chapter file" in resp.json()["detail"]


def test_chat_upload_parses_mode_and_narrator_voice(
    client: TestClient,
    recorded_tasks: List[Tuple[Any, ...]],
) -> None:
    r1 = client.post(
        "/chat",
        data={"message": "Use Luke as narrator", "mode": "auto"},
        files={"file": ("ch1.txt", b"Hello from chapter one.", "text/plain")},
    )
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["action"] == "start_job"
    assert b1["job"]["mode"] == "readalong"
    assert b1["job"]["narrator_voice"] == "en-ZA-LukeNeural"
    assert recorded_tasks[-1] == (
        "readalong",
        b1["job_id"],
        "Hello from chapter one.",
        "en-ZA-LukeNeural",
    )

    r2 = client.post(
        "/chat",
        data={"message": "Make this a multi-voice cast with Leah", "mode": "auto"},
        files={"file": ("ch2.txt", b"Dialogue scene.", "text/plain")},
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["action"] == "start_job"
    assert b2["job"]["mode"] == "multivoice"
    assert b2["job"]["narrator_voice"] == "en-ZA-LeahNeural"
    assert recorded_tasks[-1] == (
        "multivoice",
        b2["job_id"],
        "Dialogue scene.",
        "en-ZA-LeahNeural",
    )


def test_chat_list_voices_filters_south_african(client: TestClient) -> None:
    resp = client.post(
        "/chat", data={"message": "What South African voices do you have?"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["action"] == "list_voices"
    assert [v["id"] for v in body["voices"]] == [
        "en-ZA-LeahNeural",
        "en-ZA-LukeNeural",
    ]


def test_chat_change_voice_without_job_prompts_upload(
    client: TestClient,
    recorded_tasks: List[Tuple[Any, ...]],
) -> None:
    resp = client.post("/chat", data={"message": "Switch narrator to Luke"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["action"] == "info"
    assert "Attach a chapter" in body["reply"]
    assert recorded_tasks == []


def test_chat_change_voice_busy_job_returns_busy(
    client: TestClient,
    recorded_tasks: List[Tuple[Any, ...]],
) -> None:
    _seed_readalong_job(job_id="a1b2c3d4", status="synthesizing_audio")

    resp = client.post(
        "/chat",
        data={"message": "Switch narrator to Luke", "job_id": "a1b2c3d4"},
    )
    assert resp.status_code == 200
    assert resp.json()["action"] == "busy"
    assert recorded_tasks == []


def test_chat_change_voice_readalong_queues_resynth(
    client: TestClient,
    recorded_tasks: List[Tuple[Any, ...]],
) -> None:
    _seed_readalong_job(job_id="a1b2c3d4", narrator_voice="en-GB-RyanNeural")

    resp = client.post(
        "/chat",
        data={"message": "Switch narrator to Luke", "job_id": "a1b2c3d4"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["action"] == "change_voice"
    assert body["job"]["status"] == "queued"
    assert body["job"]["narrator_voice"] == "en-ZA-LukeNeural"
    assert recorded_tasks == [
        ("readalong", "a1b2c3d4", "Sample chapter text.", "en-ZA-LukeNeural")
    ]


def test_chat_change_voice_multivoice_updates_named_character(
    client: TestClient,
    recorded_tasks: List[Tuple[Any, ...]],
) -> None:
    _seed_multivoice_job(job_id="b2c3d4e5")

    resp = client.post(
        "/chat",
        data={"message": "Switch Maya to Sonia", "job_id": "b2c3d4e5"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["action"] == "change_voice"
    assert len(recorded_tasks) == 1

    kind, jid, updated_script = recorded_tasks[0]
    assert kind == "multivoice_resynth"
    assert jid == "b2c3d4e5"
    voice_by_name = {c.name: c.voice_id for c in updated_script.characters}
    assert voice_by_name == {
        "Narrator": "en-GB-RyanNeural",
        "Elias": "en-US-ChristopherNeural",
        "Maya": "en-GB-SoniaNeural",
    }


def test_chat_change_voice_multivoice_by_accent_and_gender(
    client: TestClient,
    recorded_tasks: List[Tuple[Any, ...]],
) -> None:
    _seed_multivoice_job(job_id="b2c3d4e5")

    resp = client.post(
        "/chat",
        data={"message": "Give Maya a British female voice", "job_id": "b2c3d4e5"},
    )
    assert resp.status_code == 200
    assert resp.json()["action"] == "change_voice"

    _, _, updated_script = recorded_tasks[0]
    maya = next(c for c in updated_script.characters if c.name == "Maya")
    assert maya.voice_id in {"en-GB-LibbyNeural", "en-GB-SoniaNeural"}


def test_chat_change_voice_unmatched_query_falls_back_to_voice_list(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    recorded_tasks: List[Tuple[Any, ...]],
) -> None:
    _seed_readalong_job(job_id="a1b2c3d4")

    monkeypatch.setattr(
        main,
        "decide_chat_action",
        lambda **kwargs: ChatDirectorAction(
            action="change_voice",
            character="Narrator",
            voice_query="nonexistent-voice-xyz",
            reply="",
        ),
    )

    resp = client.post(
        "/chat",
        data={"message": "Use something mysterious", "job_id": "a1b2c3d4"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["action"] == "list_voices"
    assert len(body["voices"]) > 0
    assert recorded_tasks == []


def test_chat_show_cast_and_mode_switching(
    client: TestClient,
    recorded_tasks: List[Tuple[Any, ...]],
) -> None:
    _seed_multivoice_job(job_id="b2c3d4e5")

    cast_resp = client.post(
        "/chat",
        data={"message": "Who is in the cast?", "job_id": "b2c3d4e5"},
    )
    assert cast_resp.status_code == 200
    cast_body = cast_resp.json()
    assert cast_body["action"] == "show_cast"
    assert "Maya" in cast_body["reply"]
    assert "en-US-AriaNeural" in cast_body["reply"]

    to_ra = client.post(
        "/chat",
        data={"message": "Switch to Read-Along mode with Luke", "job_id": "b2c3d4e5"},
    )
    assert to_ra.status_code == 200
    assert to_ra.json()["action"] == "switch_to_readalong"
    assert recorded_tasks[-1] == (
        "readalong",
        "b2c3d4e5",
        "Rain hammered against the window.",
        "en-ZA-LukeNeural",
    )

    _seed_readalong_job(job_id="c3d4e5f6", text="Another scene.")
    to_mv = client.post(
        "/chat",
        data={"message": "Convert this to multi-voice mode", "job_id": "c3d4e5f6"},
    )
    assert to_mv.status_code == 200
    assert to_mv.json()["action"] == "switch_to_multivoice"
    assert recorded_tasks[-1] == ("multivoice", "c3d4e5f6", "Another scene.", None)
