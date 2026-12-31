from __future__ import annotations

import asyncio
import sys
import types
from datetime import timedelta
from typing import Any, Callable, Dict, List, Optional

import pytest

from app import azure_tts


class _FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        content: bytes = b"",
        text: str = "",
        headers: Optional[Dict[str, str]] = None,
        json_data: Any = None,
    ) -> None:
        self.status_code = status_code
        self.content = content
        self.text = text
        self.headers = headers or {}
        self._json_data = json_data

    def json(self) -> Any:
        return self._json_data

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}: {self.text}")


def _set_azure_env(monkeypatch: pytest.MonkeyPatch, tier: str = "F0") -> None:
    monkeypatch.setenv("AZURE_SPEECH_KEY", "test-key")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "southafricanorth")
    monkeypatch.setenv("AZURE_SPEECH_TIER", tier)


def _install_fake_speechsdk(
    monkeypatch: pytest.MonkeyPatch,
    outcomes: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    remaining = list(outcomes)

    class ResultReason:
        SynthesizingAudioCompleted = "completed"
        Canceled = "canceled"

    class SpeechSynthesisBoundaryType:
        Word = "word"
        Punctuation = "punctuation"

    class SpeechSynthesisOutputFormat:
        Audio24Khz160KBitRateMonoMp3 = "mp3-24khz-160k"

    class SpeechConfig:
        def __init__(self, subscription: str, region: str) -> None:
            self.subscription = subscription
            self.region = region
            self.speech_synthesis_voice_name = ""
            self.output_format = ""

        def set_speech_synthesis_output_format(self, fmt: str) -> None:
            self.output_format = fmt

    class _Signal:
        def __init__(self) -> None:
            self._handlers: List[Callable[[Any], None]] = []

        def connect(self, fn: Callable[[Any], None]) -> None:
            self._handlers.append(fn)

        def emit(self, evt: Any) -> None:
            for fn in self._handlers:
                fn(evt)

    class _FutureResult:
        def __init__(self, outcome: Dict[str, Any], signal: _Signal) -> None:
            self._outcome = outcome
            self._signal = signal

        def get(self) -> Any:
            for evt in self._outcome.get("events", []):
                self._signal.emit(evt)
            cancellation = types.SimpleNamespace(
                reason=self._outcome.get("cancel_reason", "Error"),
                error_details=self._outcome.get("error_details", ""),
            )
            return types.SimpleNamespace(
                reason=self._outcome["reason"],
                audio_data=self._outcome.get("audio_data", b""),
                cancellation_details=cancellation,
            )

    class SpeechSynthesizer:
        def __init__(self, speech_config: SpeechConfig, audio_config: Any = None) -> None:
            self.speech_config = speech_config
            self.audio_config = audio_config
            self.synthesis_word_boundary = _Signal()

        def speak_ssml_async(self, ssml: str) -> _FutureResult:
            calls.append(
                {
                    "voice": self.speech_config.speech_synthesis_voice_name,
                    "format": self.speech_config.output_format,
                    "ssml": ssml,
                    "region": self.speech_config.region,
                }
            )
            outcome = remaining.pop(0)
            return _FutureResult(outcome, self.synthesis_word_boundary)

    speech_mod = types.ModuleType("azure.cognitiveservices.speech")
    speech_mod.ResultReason = ResultReason
    speech_mod.SpeechSynthesisBoundaryType = SpeechSynthesisBoundaryType
    speech_mod.SpeechSynthesisOutputFormat = SpeechSynthesisOutputFormat
    speech_mod.SpeechConfig = SpeechConfig
    speech_mod.SpeechSynthesizer = SpeechSynthesizer

    cog_mod = types.ModuleType("azure.cognitiveservices")
    cog_mod.speech = speech_mod

    azure_mod = types.ModuleType("azure")
    azure_mod.cognitiveservices = cog_mod

    monkeypatch.setitem(sys.modules, "azure", azure_mod)
    monkeypatch.setitem(sys.modules, "azure.cognitiveservices", cog_mod)
    monkeypatch.setitem(sys.modules, "azure.cognitiveservices.speech", speech_mod)
    return calls


def test_is_azure_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TTS_PROVIDER", raising=False)
    assert azure_tts.is_azure_provider() is False

    monkeypatch.setenv("TTS_PROVIDER", "edge")
    assert azure_tts.is_azure_provider() is False

    monkeypatch.setenv("TTS_PROVIDER", "  AZURE ")
    assert azure_tts.is_azure_provider() is True


def test_get_credentials_missing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_SPEECH_KEY", raising=False)
    monkeypatch.setenv("AZURE_SPEECH_REGION", "southafricanorth")
    with pytest.raises(RuntimeError, match="AZURE_SPEECH_KEY"):
        azure_tts._get_credentials()

    monkeypatch.setenv("AZURE_SPEECH_KEY", "test-key")
    monkeypatch.delenv("AZURE_SPEECH_REGION", raising=False)
    with pytest.raises(RuntimeError, match="AZURE_SPEECH_REGION"):
        azure_tts._get_credentials()


def test_build_ssml_escapes_and_omits_default_prosody() -> None:
    plain = azure_tts._build_ssml(
        text='Wait <now> & "go"',
        voice="en-ZA-LeahNeural",
        rate="+0%",
        pitch="0Hz",
        volume="default",
    )
    assert 'xml:lang="en-ZA"' in plain
    assert 'name="en-ZA-LeahNeural"' in plain
    assert "<prosody" not in plain
    assert 'Wait &lt;now&gt; &amp; "go"' in plain



    styled = azure_tts._build_ssml(
        text="Hello",
        voice="custom",
        rate="-10%",
        pitch="+2Hz",
        volume="+5%",
    )
    assert 'xml:lang="en-US"' in styled
    assert '<prosody rate="-10%" pitch="+2Hz" volume="+5%">Hello</prosody>' in styled


def test_wait_for_f0_slot_spaces_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    times = iter([100.0, 101.0])
    slept: List[float] = []
    monkeypatch.setattr(azure_tts, "_next_f0_slot", 0.0)
    monkeypatch.setattr(azure_tts.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(azure_tts.time, "sleep", lambda s: slept.append(s))

    azure_tts._wait_for_f0_slot()
    azure_tts._wait_for_f0_slot()

    assert len(slept) == 1
    assert slept[0] == pytest.approx(2.2)


def test_synthesize_azure_mp3_f0_paces_and_sends_ssml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_azure_env(monkeypatch, tier="F0")
    paced = {"count": 0}
    captured: Dict[str, Any] = {}

    monkeypatch.setattr(
        azure_tts, "_wait_for_f0_slot", lambda: paced.__setitem__("count", paced["count"] + 1)
    )

    def _fake_post(url: str, headers: Dict[str, str], data: bytes, timeout: Any) -> _FakeResponse:
        captured.update(url=url, headers=headers, data=data, timeout=timeout)
        return _FakeResponse(status_code=200, content=b"mp3-bytes")

    monkeypatch.setattr(azure_tts.requests, "post", _fake_post)

    result = azure_tts.synthesize_azure_mp3("Hello & welcome", voice="en-ZA-LukeNeural")
    assert result == b"mp3-bytes"
    assert paced["count"] == 1
    assert captured["url"] == "https://southafricanorth.tts.speech.microsoft.com/cognitiveservices/v1"
    assert captured["headers"]["Ocp-Apim-Subscription-Key"] == "test-key"
    assert captured["headers"]["Content-Type"] == "application/ssml+xml"
    assert captured["timeout"] == (10, 90)
    assert b"Hello &amp; welcome" in captured["data"]


def test_synthesize_azure_mp3_s0_skips_f0_pacing(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_azure_env(monkeypatch, tier="S0")
    paced = {"count": 0}
    monkeypatch.setattr(
        azure_tts, "_wait_for_f0_slot", lambda: paced.__setitem__("count", paced["count"] + 1)
    )
    monkeypatch.setattr(
        azure_tts.requests, "post", lambda *a, **kw: _FakeResponse(status_code=200, content=b"ok")
    )

    assert azure_tts.synthesize_azure_mp3("Hi") == b"ok"
    assert paced["count"] == 0


def test_synthesize_azure_mp3_empty_body_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_azure_env(monkeypatch, tier="S0")
    monkeypatch.setattr(
        azure_tts.requests, "post", lambda *a, **kw: _FakeResponse(status_code=200, content=b"")
    )
    with pytest.raises(ValueError, match="empty audio bytes"):
        azure_tts.synthesize_azure_mp3("Hi")


def test_synthesize_azure_mp3_retries_429_with_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_azure_env(monkeypatch, tier="S0")
    responses = iter(
        [
            _FakeResponse(status_code=429, text="rate limited", headers={"Retry-After": "5"}),
            _FakeResponse(status_code=200, content=b"recovered"),
        ]
    )
    slept: List[float] = []
    monkeypatch.setattr(azure_tts.requests, "post", lambda *a, **kw: next(responses))
    monkeypatch.setattr(azure_tts.time, "sleep", lambda s: slept.append(s))

    assert azure_tts.synthesize_azure_mp3("Hi", max_retries=2) == b"recovered"
    assert slept == [5.0]


def test_synthesize_azure_mp3_retries_503_with_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_azure_env(monkeypatch, tier="S0")
    responses = iter(
        [
            _FakeResponse(status_code=503, text="busy"),
            _FakeResponse(status_code=200, content=b"recovered"),
        ]
    )
    slept: List[float] = []
    monkeypatch.setattr(azure_tts.requests, "post", lambda *a, **kw: next(responses))
    monkeypatch.setattr(azure_tts.time, "sleep", lambda s: slept.append(s))

    assert azure_tts.synthesize_azure_mp3("Hi", max_retries=2) == b"recovered"
    assert slept == [2]


def test_synthesize_azure_mp3_fails_fast_on_401(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_azure_env(monkeypatch, tier="S0")
    calls = {"count": 0}
    slept: List[float] = []

    def _fake_post(*a: Any, **kw: Any) -> _FakeResponse:
        calls["count"] += 1
        return _FakeResponse(status_code=401, text="Unauthorized")

    monkeypatch.setattr(azure_tts.requests, "post", _fake_post)
    monkeypatch.setattr(azure_tts.time, "sleep", lambda s: slept.append(s))

    with pytest.raises(RuntimeError, match="HTTP 401"):
        azure_tts.synthesize_azure_mp3("Hi", max_retries=3)
    assert calls["count"] == 1
    assert slept == []


def test_synthesize_azure_with_words_falls_back_when_sdk_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "azure.cognitiveservices.speech", None)
    monkeypatch.setattr(azure_tts, "synthesize_azure_mp3", lambda *a, **kw: b"rest-mp3")

    audio, events = azure_tts.synthesize_azure_with_words("Hello world", voice="en-ZA-LeahNeural")
    assert audio == b"rest-mp3"
    assert events == []


def test_synthesize_azure_with_words_sdk_captures_word_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_azure_env(monkeypatch, tier="F0")
    paced = {"count": 0}
    monkeypatch.setattr(
        azure_tts, "_wait_for_f0_slot", lambda: paced.__setitem__("count", paced["count"] + 1)
    )

    events_in = [
        types.SimpleNamespace(
            boundary_type="word",
            text="The",
            audio_offset=500_000,
            duration=timedelta(milliseconds=137),
        ),
        types.SimpleNamespace(
            boundary_type="punctuation",
            text=".",
            audio_offset=1_900_000,
            duration=timedelta(milliseconds=10),
        ),
        types.SimpleNamespace(
            boundary_type="word",
            text="   ",
            audio_offset=1_950_000,
            duration=timedelta(milliseconds=10),
        ),
        types.SimpleNamespace(
            boundary_type="word",
            text="Light",
            audio_offset=2_000_000,
            duration=3_370_000,
        ),
    ]
    calls = _install_fake_speechsdk(
        monkeypatch,
        [
            {
                "reason": "completed",
                "audio_data": b"sdk-mp3",
                "events": events_in,
            }
        ],
    )

    audio, words = azure_tts.synthesize_azure_with_words("The Light", voice="en-GB-RyanNeural")
    assert audio == b"sdk-mp3"
    assert paced["count"] == 1
    assert calls[0]["voice"] == "en-GB-RyanNeural"
    assert calls[0]["format"] == "mp3-24khz-160k"
    assert words == [
        {"text": "The", "start_ms": 50, "end_ms": 187},
        {"text": "Light", "start_ms": 200, "end_ms": 537},
    ]


def test_synthesize_azure_with_words_sdk_retries_transient_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_azure_env(monkeypatch, tier="S0")
    slept: List[float] = []
    monkeypatch.setattr(azure_tts.time, "sleep", lambda s: slept.append(s))
    _install_fake_speechsdk(
        monkeypatch,
        [
            {"reason": "canceled", "error_details": "HTTP 429 Too many requests"},
            {"reason": "completed", "audio_data": b"ok-after-retry", "events": []},
        ],
    )

    audio, words = azure_tts.synthesize_azure_with_words("Retry me", max_retries=2)
    assert audio == b"ok-after-retry"
    assert words == []
    assert slept == [2]


def test_synthesize_azure_with_words_sdk_fails_fast_on_non_transient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_azure_env(monkeypatch, tier="S0")
    slept: List[float] = []
    monkeypatch.setattr(azure_tts.time, "sleep", lambda s: slept.append(s))
    calls = _install_fake_speechsdk(
        monkeypatch,
        [
            {"reason": "canceled", "error_details": "Authentication error (401)"},
        ],
    )

    with pytest.raises(RuntimeError, match="Authentication error"):
        azure_tts.synthesize_azure_with_words("Bad key", max_retries=3)
    assert len(calls) == 1
    assert slept == []


def test_synthesize_azure_with_words_sdk_empty_audio_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_azure_env(monkeypatch, tier="S0")
    _install_fake_speechsdk(
        monkeypatch,
        [{"reason": "completed", "audio_data": b"", "events": []}],
    )
    with pytest.raises(ValueError, match="empty audio bytes"):
        azure_tts.synthesize_azure_with_words("Empty")


def test_list_voices_and_async_wrappers(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_azure_env(monkeypatch, tier="S0")
    captured: Dict[str, Any] = {}
    sample_voices = [{"ShortName": "en-ZA-LeahNeural", "Locale": "en-ZA", "Gender": "Female"}]

    def _fake_get(url: str, headers: Dict[str, str], timeout: Any) -> _FakeResponse:
        captured.update(url=url, headers=headers, timeout=timeout)
        return _FakeResponse(status_code=200, json_data=sample_voices)

    monkeypatch.setattr(azure_tts.requests, "get", _fake_get)
    monkeypatch.setattr(
        azure_tts.requests, "post", lambda *a, **kw: _FakeResponse(status_code=200, content=b"async-mp3")
    )
    monkeypatch.setitem(sys.modules, "azure.cognitiveservices.speech", None)

    assert asyncio.run(azure_tts.list_voices_azure_async()) == sample_voices
    assert (
        captured["url"]
        == "https://southafricanorth.tts.speech.microsoft.com/cognitiveservices/voices/list"
    )
    assert captured["headers"] == {"Ocp-Apim-Subscription-Key": "test-key"}
    assert captured["timeout"] == (10, 30)

    assert asyncio.run(azure_tts.synthesize_azure_mp3_async("Hi")) == b"async-mp3"
    assert asyncio.run(azure_tts.synthesize_azure_with_words_async("Hi")) == (b"async-mp3", [])
