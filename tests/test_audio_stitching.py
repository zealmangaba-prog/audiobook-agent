import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.audio import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    _stitch_clips,
)
from app.readalong import BYTES_PER_MS, encode_pcm_to_mp3

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required for audio stitching tests",
)


def _make_sample_mp3(path: Path, duration_s: float = 0.4, freq_hz: int = 440) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency={freq_hz}:duration={duration_s}",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-ac",
        str(TARGET_CHANNELS),
        "-c:a",
        "libmp3lame",
        "-b:a",
        "64k",
        str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return path


def _ffprobe_info(mp3_path: Path) -> dict:
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:format_tags=title,artist",
            "-of",
            "json",
            str(mp3_path),
        ],
        text=True,
    )
    return json.loads(raw)["format"]


def _track_pcm_dir(monkeypatch: pytest.MonkeyPatch, pcm_dir: Path) -> None:
    real_mkstemp = tempfile.mkstemp

    def tracked_mkstemp(*args, **kwargs):
        kwargs.setdefault("dir", str(pcm_dir))
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr(tempfile, "mkstemp", tracked_mkstemp)


def test_multivoice_stitch_clips_disk_stream_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip_dir = tmp_path / "clips"
    pcm_dir = tmp_path / "pcm"
    clip_dir.mkdir()
    pcm_dir.mkdir()
    _track_pcm_dir(monkeypatch, pcm_dir)

    clip_1 = _make_sample_mp3(clip_dir / "line_0.mp3", duration_s=0.4, freq_hz=440)
    clip_2 = _make_sample_mp3(clip_dir / "line_1.mp3", duration_s=0.5, freq_hz=554)

    fake_clips = [
        SimpleNamespace(
            clip_path=clip_1,
            text="Rain hammered against the window.",
            word_events=[],
            speaker="Narrator",
            voice_id="en-GB-RyanNeural",
            emotion="neutral",
            pause_ms=200,
        ),
        SimpleNamespace(
            clip_path=clip_2,
            text="Did anyone follow you?",
            word_events=[],
            speaker="Maya",
            voice_id="en-US-AriaNeural",
            emotion="tense",
            pause_ms=100,
        ),
    ]

    out_mp3 = tmp_path / "out" / "chapter.mp3"
    out_timing = tmp_path / "out" / "chapter.timing.json"

    payload = _stitch_clips(
        fake_clips,
        out_mp3,
        "Test Chapter",
        "en-GB-RyanNeural",
        timing_output_path=out_timing,
    )

    assert out_mp3.exists() and out_mp3.stat().st_size > 0
    assert out_timing.exists()
    assert list(pcm_dir.glob("*.pcm")) == []

    saved_timing = json.loads(out_timing.read_text(encoding="utf-8"))
    assert saved_timing == payload
    assert payload["title"] == "Test Chapter"
    assert payload["voice"] == "en-GB-RyanNeural"
    assert payload["mode"] == "multivoice"
    assert payload["paragraph_count"] == 2
    assert len(payload["paragraphs"]) == 2
    assert payload["duration_ms"] >= 1800

    info = _ffprobe_info(out_mp3)
    duration_ms = float(info["duration"]) * 1000
    assert abs(duration_ms - payload["duration_ms"]) < 150
    tags = {k.lower(): v for k, v in info.get("tags", {}).items()}
    assert tags.get("title") == "Test Chapter"
    assert tags.get("artist") == "Agentic Audiobook Studio"


def test_multivoice_stitch_clips_cleans_pcm_on_encode_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip_dir = tmp_path / "clips"
    pcm_dir = tmp_path / "pcm"
    clip_dir.mkdir()
    pcm_dir.mkdir()
    _track_pcm_dir(monkeypatch, pcm_dir)

    def fail_encode(*args, **kwargs):
        raise RuntimeError("simulated ffmpeg failure")

    monkeypatch.setattr("app.audio._encode_pcm_to_mp3", fail_encode)

    clip_1 = _make_sample_mp3(clip_dir / "line_0.mp3", duration_s=0.3)
    fake_clip = SimpleNamespace(
        clip_path=clip_1,
        text="Short test line.",
        word_events=[],
        speaker="Narrator",
        voice_id="en-GB-RyanNeural",
        emotion="neutral",
        pause_ms=0,
    )

    with pytest.raises(RuntimeError, match="simulated ffmpeg failure"):
        _stitch_clips(
            [fake_clip],
            tmp_path / "out.mp3",
            "Failure Case",
            "en-GB-RyanNeural",
        )

    assert list(pcm_dir.glob("*.pcm")) == []


def test_multivoice_stitch_clips_rejects_empty_clips(tmp_path: Path) -> None:
    empty_clip = SimpleNamespace(
        clip_path=None,
        text="...",
        word_events=[],
        speaker="Narrator",
        voice_id="en-GB-RyanNeural",
        emotion="neutral",
        pause_ms=0,
    )
    with pytest.raises(ValueError, match="No speakable audio clips"):
        _stitch_clips(
            [empty_clip],
            tmp_path / "unused.mp3",
            "Empty Chapter",
            "en-GB-RyanNeural",
        )


def test_readalong_encode_pcm_to_mp3(tmp_path: Path) -> None:
    pcm_path = tmp_path / "sample.pcm"
    mp3_path = tmp_path / "sample.mp3"
    pcm_path.write_bytes(b"\x00" * (1200 * BYTES_PER_MS))

    encode_pcm_to_mp3(str(pcm_path), str(mp3_path), bitrate="64k")

    assert mp3_path.exists() and mp3_path.stat().st_size > 0
    info = _ffprobe_info(mp3_path)
    duration_ms = float(info["duration"]) * 1000
    assert abs(duration_ms - 1200) < 100
