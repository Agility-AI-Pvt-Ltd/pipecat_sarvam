"""The call monitor logs what a call is doing and never changes a frame."""

from __future__ import annotations

import asyncio
import math
from array import array

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    InputAudioRawFrame,
    InterruptionFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from pipecat_sarvam_vobiz import call_monitor
from pipecat_sarvam_vobiz.call_monitor import CallMonitor, CallStats, _dbfs


def _tone(amplitude: int, samples: int = 320) -> bytes:
    return array("h", [int(amplitude * math.sin(i / 3)) for i in range(samples)]).tobytes()


def test_loudness_separates_silence_from_speech() -> None:
    assert _dbfs(b"\x00\x00" * 320) == -120.0
    assert _dbfs(_tone(30)) < call_monitor.SOUND_DBFS
    assert _dbfs(_tone(8000)) > call_monitor.SOUND_DBFS


def _monitor(stage: str, stats: CallStats) -> CallMonitor:
    return CallMonitor(stats, stage=stage)


def _feed(monitor: CallMonitor, frames: list) -> None:
    async def run():  # the heartbeat task needs a running loop
        for frame in frames:
            monitor.observe(frame, FrameDirection.DOWNSTREAM)

    asyncio.run(run())


def test_the_phone_side_is_counted_and_logged(capsys) -> None:
    stats = CallStats(call_id="c1")
    monitor = _monitor("in", stats)
    _feed(
        monitor,
        [
            InputAudioRawFrame(audio=_tone(8000), sample_rate=16000, num_channels=1),
            InputAudioRawFrame(audio=_tone(10), sample_rate=16000, num_channels=1),
            VADUserStartedSpeakingFrame(),
            VADUserStoppedSpeakingFrame(),
            BotStartedSpeakingFrame(),
            InterruptionFrame(),
            TTSSpeakFrame("Namaste, main Shreya Properties se bol raha hoon"),
        ],
    )
    out = capsys.readouterr().out
    assert stats.in_frames == 2 and stats.window.loud_frames == 1
    assert stats.user_turns == 1 and stats.interruptions == 1 and stats.bot_turns == 1
    assert "caller started speaking" in out and "caller stopped speaking" in out
    assert "interruption #1" in out and "AI asked to say" in out
    assert stats.tts_requested_at is not None


def test_what_stt_heard_is_counted_right_after_stt(capsys) -> None:
    stats = CallStats(call_id="c4")
    _feed(_monitor("heard", stats), [TranscriptionFrame("यस।", "u", "2026-12-21T06:48:20")])
    _feed(_monitor("in", stats), [TranscriptionFrame("ignored here", "u", "t")])
    assert stats.transcripts == 1
    assert "heard: 'यस।'" in capsys.readouterr().out


def test_the_ai_voice_is_measured(capsys) -> None:
    stats = CallStats(call_id="c2")
    monitor = _monitor("out", stats)
    _feed(
        monitor,
        [
            TTSStartedFrame(),
            TTSAudioRawFrame(audio=b"\x01\x00" * 16000, sample_rate=16000, num_channels=1),
            TTSStoppedFrame(),
        ],
    )
    out = capsys.readouterr().out
    assert stats.tts_bytes_total == 32000
    assert "first AI audio from Sarvam" in out and "~1.0s of audio" in out


def test_heartbeat_warns_about_noise_and_a_silent_sarvam(monkeypatch, capsys) -> None:
    monkeypatch.setattr(call_monitor, "HEARTBEAT_SECS", 0.01)
    monkeypatch.setattr(call_monitor, "LONG_SPEECH_SECS", 0.0)
    monkeypatch.setattr(call_monitor, "TTS_STALL_SECS", 0.0)
    stats = CallStats(call_id="c3")
    stats.window.add(-20.0)
    stats.user_speaking_since = call_monitor.time.monotonic() - 1
    stats.tts_requested_at = call_monitor.time.monotonic() - 1

    async def run():
        task = asyncio.create_task(call_monitor._heartbeat(stats))
        await asyncio.sleep(0.05)
        task.cancel()

    asyncio.run(run())
    out = capsys.readouterr().out
    assert "phone audio 1 frames" in out and "NO phone audio" in out
    assert "WARN caller has been 'speaking'" in out
    assert "WARN no AI audio from Sarvam" in out
