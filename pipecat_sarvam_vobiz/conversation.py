"""One AI conversation, whatever carries the audio.

A phone call over Vobiz and a WhatsApp call over WebRTC are the same
conversation: the CRM's script and greeting, Sarvam STT, the LLM, Sarvam TTS,
the end-call marker and the outcome report. Only the transport differs, and the
moment the audio is known to be flowing (Vobiz's `start` event, WebRTC's
"client connected"). This class is that shared part; `agent.run_vobiz_agent`
and `whatsapp_call.run_whatsapp_conversation` each build a transport and hand
it here.

Per call, like `CallSession`: nothing in this module is shared between calls.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from pipecat.frames.frames import Frame, InputAudioRawFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.sarvam.tts import SarvamTTSService
from pipecat.transports.base_transport import BaseTransport

from pipecat_sarvam_vobiz.bcrm_client import BcrmClient
from pipecat_sarvam_vobiz.call_closer import CallCloser
from pipecat_sarvam_vobiz.call_session import CallSession
from pipecat_sarvam_vobiz.language import CallerLanguageFollower
from pipecat_sarvam_vobiz.settings import Settings
from pipecat_sarvam_vobiz.transcript_logger import TerminalOpenAILogger, TerminalTranscriptLogger

AfterHangup = Callable[[], Awaitable[None]]


class MediaActivity(FrameProcessor):
    """Marks the call alive whenever caller audio arrives.

    The idle reaper in `main` closes calls whose `last_activity_at` stops moving.
    Vobiz touches the session from its serializer; a WebRTC transport has no such
    hook, so this does it from inside the pipeline. Harmless twice.
    """

    def __init__(self, session: CallSession) -> None:
        super().__init__()
        self._session = session

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            self._session.touch()
        await self.push_frame(frame, direction)


def compose_system_prompt(agent_prompt: str, *, customer_name: str | None) -> str:
    """The dealer's script, plus who is on the other end.

    The name is appended rather than substituted into the script, so a dealer who
    never mentions a placeholder still gets a call that greets the customer
    properly — and one whose CRM has no name for a number does not end up with the
    AI saying "Hello, {name}" out loud.
    """
    if not customer_name:
        return agent_prompt
    return f"{agent_prompt}\n\nThe person you are speaking with is named {customer_name}."


class CallConversation:
    """Script, greeting, pipeline and outcome for one call.

    Use in this order: `load_context()`, then `run(transport)`, and call
    `on_audio_started()` from the transport's own "audio is flowing" signal.
    """

    def __init__(
        self,
        settings: Settings,
        session: CallSession,
        *,
        channel: str = "vobiz",
        after_hangup: AfterHangup | None = None,
    ) -> None:
        self.settings = settings
        self.session = session
        self.channel = channel
        self.bcrm = BcrmClient(base_url=settings.bcrm_base_url, token=settings.internal_api_token)
        self.system_prompt = settings.system_prompt
        self.greeting: str | None = None
        #: Runs after the CRM was asked to drop the line. A WebRTC call uses it to
        #: close its own peer connection as a backstop.
        self._after_hangup = after_hangup
        self._task: PipelineTask | None = None
        #: Holds the greeting task so it is not garbage-collected mid-flight.
        self._background: set[asyncio.Task] = set()
        self._tts_ready = asyncio.Event()
        self._audio_started = False

    @property
    def tag(self) -> str:
        return f"{self.channel} call={self.session.call_id or 'none'}"

    # -- before the pipeline -------------------------------------------------

    async def load_context(self) -> None:
        """Fetch the CRM's script and greeting for this call, if it has one.

        Before the LLM is built, because the system prompt is part of the LLM's
        settings. A CRM outage leaves the default prompt: generic, never mute.
        """
        if not (self.session.call_id and self.bcrm.configured):
            return
        call_context = await asyncio.to_thread(self.bcrm.fetch_context, self.session.call_id)
        if not call_context:
            return
        self.session.customer_name = call_context.get("customer_name") or None
        # Spoken first, the moment the audio opens: the business name is the
        # first thing the customer must hear, not silence while the AI waits.
        self.greeting = (call_context.get("greeting") or "").strip() or None
        self.system_prompt = compose_system_prompt(
            call_context.get("agent_prompt") or self.settings.system_prompt,
            customer_name=self.session.customer_name,
        )
        print(
            f"[bcrm] {self.tag} using "
            f"{'campaign' if call_context.get('agent_prompt') else 'default'} script",
            flush=True,
        )

    # -- while it runs -------------------------------------------------------

    async def on_audio_started(self) -> None:
        """The customer's audio is flowing. Greet them and tell the CRM. Once only."""
        if self._audio_started:
            return
        self._audio_started = True
        self.session.note_stream()
        print(
            f"[greeting] audio ready {self.tag} "
            f"greeting={'ready' if self.greeting else 'not configured'}",
            flush=True,
        )
        if self.greeting:
            pending = asyncio.create_task(self._speak_greeting())
            self._background.add(pending)
            pending.add_done_callback(self._finish_background)
        if self.session.call_id and self.bcrm.configured:
            await asyncio.to_thread(self.bcrm.report_answered, self.session.call_id)

    def _finish_background(self, completed: asyncio.Task) -> None:
        self._background.discard(completed)
        if not completed.cancelled() and completed.exception() is not None:
            print(f"[greeting] task failed {self.tag} error={completed.exception()}", flush=True)

    async def _speak_greeting(self) -> None:
        # A beat after pickup, so the first syllable is not lost while the phone
        # is still moving to the ear.
        await asyncio.sleep(self.settings.greeting_delay_secs)
        try:
            await asyncio.wait_for(self._tts_ready.wait(), timeout=10.0)
        except TimeoutError:
            print(f"[greeting] TTS was not ready {self.tag}", flush=True)
            return
        if self._task is None or not self.greeting:
            print(f"[greeting] not queued {self.tag}", flush=True)
            return
        try:
            # append_to_context: the LLM sees its own opening line, so it continues
            # the conversation instead of greeting a second time.
            await self._task.queue_frames([TTSSpeakFrame(self.greeting, append_to_context=True)])
            self.session.record("assistant", self.greeting)
            print(f"[greeting] queued {self.tag} chars={len(self.greeting)}", flush=True)
        except Exception as exc:
            print(
                f"[greeting] queue failed {self.tag} error={type(exc).__name__}: {exc}",
                flush=True,
            )

    async def hang_up(self) -> None:
        """Ask the CRM to drop the line (it owns the provider credentials).

        Blocking urllib, so off the event loop: other calls on this replica are
        still streaming audio on it.
        """
        if self.session.call_id and self.bcrm.configured:
            await asyncio.to_thread(self.bcrm.request_hangup, self.session.call_id)
        if self._after_hangup is not None:
            try:
                await self._after_hangup()
            except Exception as exc:
                print(f"[hangup] after-hangup failed {self.tag} error={exc}", flush=True)

    async def cancel(self) -> None:
        """Stop the pipeline now, e.g. because the peer disconnected."""
        if self._task is not None:
            await self._task.cancel()

    # -- the pipeline ----------------------------------------------------------

    def build_task(self, transport: BaseTransport) -> PipelineTask:
        # Imported here: `agent` imports this module for `run_vobiz_agent`.
        from pipecat_sarvam_vobiz.agent import (
            build_context_aggregator,
            build_llm,
            build_sarvam_stt,
            build_sarvam_tts,
        )

        settings = self.settings
        session = self.session
        rate = settings.stream_sample_rate
        stt = build_sarvam_stt(settings)
        llm = build_llm(settings, system_prompt=self.system_prompt)
        closer = CallCloser(on_close=self.hang_up, session=session)
        tts = build_sarvam_tts(settings)

        @tts.event_handler("on_connected")
        async def on_tts_connected(_service: SarvamTTSService) -> None:
            self._tts_ready.set()
            print(f"[tts] Sarvam connected {self.tag}", flush=True)

        context = LLMContext()
        context_aggregator = build_context_aggregator(
            settings, context, greeting_first=bool(self.greeting)
        )
        pipeline = Pipeline(
            [
                transport.input(),
                MediaActivity(session),
                stt,
                CallerLanguageFollower(
                    initial=settings.sarvam_tts_language, tts=tts, session=session
                ),
                TerminalTranscriptLogger(source="sarvam", session=session),
                context_aggregator.user(),
                llm,
                # Before the logger and the TTS: the end-call marker is stripped
                # here, so neither the stored transcript nor the speaker sees it.
                closer,
                TerminalOpenAILogger(session=session),
                tts,
                transport.output(),
                context_aggregator.assistant(),
            ]
        )
        self._task = PipelineTask(
            pipeline,
            # No idle timeout: a customer thinking in silence is part of a call,
            # not a reason to end one. The transport ends when the line drops.
            idle_timeout_secs=None,
            params=PipelineParams(
                audio_in_sample_rate=rate,
                audio_out_sample_rate=rate,
                enable_metrics=True,
                enable_usage_metrics=True,
            ),
        )
        return self._task

    async def run(self, transport: BaseTransport) -> None:
        """Run the call to completion, then report it. The report is in a
        `finally`: a call the customer hung up mid-sentence is the normal case,
        and its transcript is worth as much as one that ended cleanly."""
        from pipecat_sarvam_vobiz.agent import report_call_outcome

        task = self.build_task(transport)
        runner = PipelineRunner(handle_sigint=False)
        try:
            await runner.run(task)
        finally:
            await report_call_outcome(self.settings, self.session)
