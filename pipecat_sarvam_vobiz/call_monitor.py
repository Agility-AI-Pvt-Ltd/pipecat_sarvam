"""What one call is doing, in the logs: audio in, speech detection, the AI's voice out.

Without this, a call that goes silent leaves nothing to read between "greeting
sent to Sarvam" and the hangup. Two probes share one `CallStats`:

* `CallMonitor(stage="in")`, right after the transport input, sees every audio
  frame from the phone, and the events that travel *upstream* to it: the caller
  starting and stopping speaking, the AI starting and stopping speaking,
  interruptions, mute changes and errors.
* `CallMonitor(stage="heard")`, right after Sarvam STT, logs what it heard.
* `CallMonitor(stage="out")`, between Sarvam TTS and the transport output, sees
  the AI's voice as Sarvam produces it.

Every few seconds a heartbeat line summarises the call so far, so a caller who
keeps talking, a line full of noise, or a voice that never arrives shows up as a
pattern rather than as silence in the logs. Nothing here changes a frame; each
probe pushes every frame on unchanged.
"""

from __future__ import annotations

import asyncio
import math
import time
from array import array
from dataclasses import dataclass, field

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    StartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    UserMuteStartedFrame,
    UserMuteStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

#: Audio louder than this counts as "sound on the line" (speech or noise).
#: A quiet phone line sits around -60 dBFS; speech is typically -35 to -15.
SOUND_DBFS = -45.0
#: How often the heartbeat line is printed.
HEARTBEAT_SECS = 5.0
#: Caller "speaking" longer than this without a pause is reported: either a long
#: monologue or noise that the speech detector keeps reading as speech.
LONG_SPEECH_SECS = 12.0
#: The AI was asked to speak but no audio arrived from Sarvam within this time.
TTS_STALL_SECS = 4.0


def _dbfs(pcm: bytes) -> float:
    """Loudness of 16-bit little-endian PCM, in dBFS (0 = full scale)."""
    if len(pcm) < 2:
        return -120.0
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - (len(pcm) % 2)])
    if not samples:
        return -120.0
    mean_square = sum(s * s for s in samples) / len(samples)
    if mean_square <= 0:
        return -120.0
    return 20 * math.log10(math.sqrt(mean_square) / 32768.0)


@dataclass
class _Window:
    """Audio from the phone since the last heartbeat."""

    frames: int = 0
    loud_frames: int = 0
    level_sum: float = 0.0
    peak: float = -120.0

    def add(self, level: float) -> None:
        self.frames += 1
        self.level_sum += level
        self.peak = max(self.peak, level)
        if level >= SOUND_DBFS:
            self.loud_frames += 1


@dataclass
class CallStats:
    """Shared by the two probes of one call."""

    call_id: str = "none"
    started_at: float = field(default_factory=time.monotonic)
    # Audio from the phone.
    in_frames: int = 0
    last_in_at: float | None = None
    window: _Window = field(default_factory=_Window)
    # The caller.
    user_speaking_since: float | None = None
    user_turns: int = 0
    long_speech_reported: bool = False
    user_muted: bool = False
    transcripts: int = 0
    # The AI's voice.
    tts_requested_at: float | None = None
    tts_first_audio_at: float | None = None
    tts_bytes_turn: int = 0
    tts_bytes_total: int = 0
    tts_stall_reported: bool = False
    bot_speaking_since: float | None = None
    bot_turns: int = 0
    interruptions: int = 0
    errors: int = 0
    _heartbeat: asyncio.Task | None = None

    def now(self) -> float:
        return time.monotonic() - self.started_at

    def log(self, message: str) -> None:
        print(f"[call {self.call_id}] t={self.now():5.1f}s {message}", flush=True)


class CallMonitor(FrameProcessor):
    def __init__(self, stats: CallStats, *, stage: str) -> None:
        super().__init__(name=f"call-monitor-{stage}")
        self._stats = stats
        self._stage = stage

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        try:
            self.observe(frame, direction)
        except Exception as exc:  # noqa: BLE001  - logging must never break a call
            print(
                f"[call {self._stats.call_id}] monitor error {type(exc).__name__}: {exc}",
                flush=True,
            )
        await self.push_frame(frame, direction)

    def observe(self, frame: Frame, direction: FrameDirection) -> None:
        if self._stage == "in":
            self._observe_in(frame, direction)
        elif self._stage == "heard":
            # Right after STT: the only place transcripts pass.
            if isinstance(frame, TranscriptionFrame):
                self._stats.transcripts += 1
                self._stats.log(f"heard: {frame.text.strip()[:160]!r} lang={frame.language}")
        else:
            self._observe_out(frame, direction)

    # --- the phone side ---------------------------------------------------------

    def _observe_in(self, frame: Frame, direction: FrameDirection) -> None:
        s = self._stats
        if isinstance(frame, StartFrame) and s._heartbeat is None:
            s.log("pipeline started")
            s._heartbeat = asyncio.create_task(_heartbeat(s))
        elif isinstance(frame, (EndFrame, CancelFrame)):
            s.log(f"pipeline ending ({type(frame).__name__}) {_summary(s)}")
            if s._heartbeat is not None:
                s._heartbeat.cancel()
        elif isinstance(frame, InputAudioRawFrame):
            s.in_frames += 1
            if s.in_frames == 1:
                s.log(f"first audio from phone ({len(frame.audio)} bytes/frame)")
            s.last_in_at = time.monotonic()
            s.window.add(_dbfs(frame.audio))
        elif isinstance(frame, (VADUserStartedSpeakingFrame, UserStartedSpeakingFrame)):
            if s.user_speaking_since is None:
                s.user_speaking_since = time.monotonic()
                s.user_turns += 1
                s.long_speech_reported = False
                muted = " (caller muted, ignored)" if s.user_muted else ""
                s.log(f"caller started speaking, turn {s.user_turns}{muted}")
        elif isinstance(frame, (VADUserStoppedSpeakingFrame, UserStoppedSpeakingFrame)):
            if s.user_speaking_since is not None:
                s.log(
                    f"caller stopped speaking after {time.monotonic() - s.user_speaking_since:.1f}s"
                )
                s.user_speaking_since = None
        elif isinstance(frame, TTSSpeakFrame):
            # The greeting enters at the top of the pipeline, so it passes here on
            # its way to Sarvam. Marking the request now means a Sarvam that never
            # starts is still reported as a stall.
            s.tts_requested_at = s.tts_requested_at or time.monotonic()
            s.log(f"AI asked to say {len(frame.text)} chars (greeting)")
        elif isinstance(frame, UserMuteStartedFrame):
            s.user_muted = True
            s.log("caller muted (AI is protecting its greeting/reply)")
        elif isinstance(frame, UserMuteStoppedFrame):
            s.user_muted = False
            s.log("caller unmuted (caller's speech is heard again)")
        elif isinstance(frame, InterruptionFrame):
            s.interruptions += 1
            spoken = (
                f" after {time.monotonic() - s.bot_speaking_since:.1f}s of AI speech"
                if s.bot_speaking_since is not None
                else ""
            )
            s.log(f"interruption #{s.interruptions}: AI stopped{spoken}")
        elif isinstance(frame, BotStartedSpeakingFrame):
            s.bot_speaking_since = time.monotonic()
            s.bot_turns += 1
            s.log(f"AI started speaking, turn {s.bot_turns}")
        elif isinstance(frame, BotStoppedSpeakingFrame):
            if s.bot_speaking_since is not None:
                s.log(f"AI stopped speaking after {time.monotonic() - s.bot_speaking_since:.1f}s")
            s.bot_speaking_since = None
        elif isinstance(frame, ErrorFrame):
            s.errors += 1
            s.log(f"ERROR {'fatal ' if getattr(frame, 'fatal', False) else ''}{frame.error}")

    # --- the AI's voice ---------------------------------------------------------

    def _observe_out(self, frame: Frame, direction: FrameDirection) -> None:
        s = self._stats
        if isinstance(frame, TTSStartedFrame):
            s.tts_requested_at = time.monotonic()
            s.tts_first_audio_at = None
            s.tts_bytes_turn = 0
            s.tts_stall_reported = False
            s.log("AI voice requested from Sarvam")
        elif isinstance(frame, TTSAudioRawFrame):
            if s.tts_first_audio_at is None:
                s.tts_first_audio_at = time.monotonic()
                wait = (
                    f" {(s.tts_first_audio_at - s.tts_requested_at) * 1000:.0f}ms after request"
                    if s.tts_requested_at is not None
                    else ""
                )
                s.log(f"first AI audio from Sarvam{wait}")
            s.tts_bytes_turn += len(frame.audio)
            s.tts_bytes_total += len(frame.audio)
        elif isinstance(frame, TTSStoppedFrame):
            seconds = s.tts_bytes_turn / 2 / max(1, getattr(frame, "sample_rate", 0) or 16000)
            s.log(f"AI voice finished: {s.tts_bytes_turn} bytes (~{seconds:.1f}s of audio)")
            s.tts_requested_at = None
        elif isinstance(frame, ErrorFrame):
            s.errors += 1
            s.log(f"ERROR from TTS side: {frame.error}")


def _summary(s: CallStats) -> str:
    return (
        f"audio_in_frames={s.in_frames} caller_turns={s.user_turns} heard={s.transcripts} "
        f"ai_turns={s.bot_turns} ai_audio_bytes={s.tts_bytes_total} "
        f"interruptions={s.interruptions} errors={s.errors}"
    )


async def _heartbeat(s: CallStats) -> None:
    """A line every few seconds, so a silent or noisy call still leaves a trail."""
    try:
        while True:
            await asyncio.sleep(HEARTBEAT_SECS)
            now = time.monotonic()
            w, s.window = s.window, _Window()
            if w.frames:
                level = (
                    f"phone audio {w.frames} frames avg={w.level_sum / w.frames:.0f}dBFS "
                    f"peak={w.peak:.0f}dBFS sound={100 * w.loud_frames // w.frames}%"
                )
            else:
                since = f"{now - s.last_in_at:.1f}s" if s.last_in_at else "never"
                level = f"NO phone audio (last {since} ago)"
            caller = (
                f"speaking {now - s.user_speaking_since:.1f}s" if s.user_speaking_since else "quiet"
            )
            ai = f"speaking {now - s.bot_speaking_since:.1f}s" if s.bot_speaking_since else "quiet"
            s.log(
                f"{level} | caller {caller}{' muted' if s.user_muted else ''} | AI {ai} | {_summary(s)}"
            )

            if (
                s.user_speaking_since is not None
                and now - s.user_speaking_since > LONG_SPEECH_SECS
                and not s.long_speech_reported
            ):
                s.long_speech_reported = True
                s.log(
                    f"WARN caller has been 'speaking' {now - s.user_speaking_since:.0f}s without a "
                    f"pause: a long answer, or line noise read as speech (sound={100 * w.loud_frames // max(1, w.frames)}%)"
                )
            if (
                s.tts_requested_at is not None
                and s.tts_first_audio_at is None
                and now - s.tts_requested_at > TTS_STALL_SECS
                and not s.tts_stall_reported
            ):
                s.tts_stall_reported = True
                s.log(
                    f"WARN no AI audio from Sarvam {now - s.tts_requested_at:.0f}s after the request"
                )
    except asyncio.CancelledError:
        pass
