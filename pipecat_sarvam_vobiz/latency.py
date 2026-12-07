"""Per-turn timing for the browser test client.

All timestamps use one server monotonic clock. The measurements end when the
first audio frame reaches the output transport; browser playback adds its own
buffering and device delay.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from pipecat.frames.frames import (
    Frame,
    LLMTextFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


@dataclass
class _Turn:
    number: int
    speech_start: float
    speech_end: float | None = None
    stt_final: float | None = None
    llm_first: float | None = None
    audio_first: float | None = None
    transcript: str = ""


class LatencyTracker:
    """Match a response to its most recent transcribed caller turn."""

    def __init__(self, results: list[dict] | None = None) -> None:
        self._turns: list[_Turn] = []
        self._results = results

    def speech_started(self, now: float) -> None:
        self._turns.append(_Turn(number=len(self._turns) + 1, speech_start=now))

    def speech_stopped(self, now: float) -> None:
        for turn in reversed(self._turns):
            if turn.speech_end is None:
                turn.speech_end = now
                return

    def transcription(self, now: float, text: str) -> None:
        for turn in reversed(self._turns):
            if turn.stt_final is None:
                turn.stt_final = now
                turn.transcript = text
                return

    def llm_text(self, now: float) -> None:
        for turn in reversed(self._turns):
            if turn.stt_final is not None and turn.llm_first is None and turn.audio_first is None:
                turn.llm_first = now
                return

    def first_audio(self, now: float) -> dict | None:
        for turn in reversed(self._turns):
            if turn.llm_first is None or turn.audio_first is not None:
                continue
            turn.audio_first = now
            result = {
                "turn": turn.number,
                "transcript": turn.transcript,
                "speech_ms": _elapsed(turn.speech_start, turn.speech_end),
                "stt_ms": _elapsed(turn.speech_end, turn.stt_final),
                "llm_ms": _elapsed(turn.stt_final, turn.llm_first),
                "tts_ms": _elapsed(turn.llm_first, turn.audio_first),
                "response_ms": _elapsed(turn.speech_end, turn.audio_first),
            }
            if self._results is not None:
                # The CRM already stores the transcript separately. Persist only
                # timings, and bound metadata on unexpectedly long calls.
                self._results.append({key: value for key, value in result.items() if key != "transcript"})
                if len(self._results) > 100:
                    del self._results[:-100]
            return result
        return None


def _elapsed(start: float | None, end: float | None) -> int | None:
    return round((end - start) * 1000) if start is not None and end is not None else None


class TimingProbe(FrameProcessor):
    """Observe one pipeline stage without changing its audio or text frames."""

    def __init__(self, stage: str, tracker: LatencyTracker) -> None:
        super().__init__(name=f"timing-{stage}")
        self._stage = stage
        self._tracker = tracker

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if self._stage == "input" and direction == FrameDirection.UPSTREAM:
            now = time.monotonic()
            if isinstance(frame, VADUserStartedSpeakingFrame):
                self._tracker.speech_started(now)
            elif isinstance(frame, VADUserStoppedSpeakingFrame):
                self._tracker.speech_stopped(now)
        elif direction == FrameDirection.DOWNSTREAM:
            now = time.monotonic()
            if self._stage == "stt" and isinstance(frame, TranscriptionFrame):
                self._tracker.transcription(now, frame.text)
            elif self._stage == "llm" and isinstance(frame, LLMTextFrame) and frame.text:
                self._tracker.llm_text(now)
            elif self._stage == "audio" and isinstance(frame, OutputAudioRawFrame):
                result = self._tracker.first_audio(now)
                if result is not None:
                    await self.push_frame(
                        OutputTransportMessageFrame(message={"event": "turnMetrics", "metrics": result}),
                        direction,
                    )
        await self.push_frame(frame, direction)
