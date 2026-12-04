"""WhatsApp calls: a customer taps the call button in WhatsApp and the AI answers.

How a call arrives (the CRM owns everything that needs a WhatsApp token):

    customer taps Call ──► Meta ──► CRM webhook ("connect", SDP offer)
                                      │  creates the call row
                                      ▼
                     POST /whatsapp/calls/connect  (this service)
                                      │  WebRTC peer + SDP answer
                                      ▼
                     CRM: pre_accept + accept to Meta, with the answer
                                      │
    customer ◄──── audio (WebRTC, Opus) ────► this process ── CallConversation

The conversation is the same one a Vobiz phone call runs (`CallConversation`);
only the transport is different: Pipecat's SmallWebRTC instead of the Vobiz
WebSocket. The CRM call id travels with the request, so `/internal/calls/{id}/*`
(context, answered, hangup, outcome) works exactly as it does for phone calls.

Capacity is the same `CallRegistry` as phone calls: a WhatsApp call takes a slot
like any other, and a full replica refuses it (the CRM then rejects the call).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from pipecat.transports.base_transport import TransportParams

from pipecat_sarvam_vobiz.call_session import CallRegistry, CallSession
from pipecat_sarvam_vobiz.settings import Settings

#: Seconds between asking the CRM to hang up and closing the peer ourselves.
#: The CRM's terminate normally ends the call first; this is the backstop.
HANGUP_BACKSTOP_SECS = 2.0


class WebRTCConnection(Protocol):
    """What this module needs from a peer connection (SmallWebRTCConnection)."""

    async def initialize(self, sdp: str, type: str) -> None: ...

    def get_answer(self) -> dict[str, Any] | None: ...

    async def disconnect(self) -> None: ...


ConnectionFactory = Callable[[list[Any]], WebRTCConnection]
ConversationRunner = Callable[[WebRTCConnection, Settings, CallSession], Awaitable[None]]


def filter_sdp_for_whatsapp(sdp: str) -> str:
    """WhatsApp accepts only SHA-256 DTLS fingerprints; drop the others.

    aiortc offers sha-256, sha-384 and sha-512. Meta rejects an answer that
    carries more than the one it supports.
    """
    kept = [
        line
        for line in sdp.splitlines()
        if not (line.startswith("a=fingerprint:") and not line.startswith("a=fingerprint:sha-256"))
    ]
    return "\r\n".join(kept) + "\r\n"


def ice_servers(settings: Settings) -> list[Any]:
    """The ICE servers for one call, with TURN credentials on the TURN entries."""
    from pipecat.transports.smallwebrtc.connection import IceServer

    servers: list[Any] = []
    for url in settings.whatsapp_ice_servers:
        if url.startswith(("turn:", "turns:")):
            servers.append(
                IceServer(
                    urls=url,
                    username=settings.whatsapp_turn_username,
                    credential=settings.whatsapp_turn_credential,
                )
            )
        else:
            servers.append(IceServer(urls=url))
    return servers


def _default_connection(servers: list[Any]) -> WebRTCConnection:
    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    return SmallWebRTCConnection(servers)


async def run_whatsapp_conversation(
    connection: WebRTCConnection, settings: Settings, session: CallSession
) -> None:
    """Run the AI conversation over an answered WhatsApp call's WebRTC peer."""
    from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

    from pipecat_sarvam_vobiz.conversation import CallConversation

    async def close_peer() -> None:
        await asyncio.sleep(HANGUP_BACKSTOP_SECS)
        await connection.disconnect()

    conversation = CallConversation(
        settings, session, channel="whatsapp", after_hangup=close_peer
    )
    await conversation.load_context()

    rate = settings.stream_sample_rate
    transport = SmallWebRTCTransport(
        webrtc_connection=connection,  # type: ignore[arg-type]
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=rate,
            audio_out_sample_rate=rate,
        ),
    )

    @transport.event_handler("on_client_connected")
    async def on_connected(_transport: Any, _client: Any) -> None:
        print(f"[whatsapp] media connected call={session.call_id}", flush=True)
        await conversation.on_audio_started()

    @transport.event_handler("on_client_disconnected")
    async def on_disconnected(_transport: Any, _client: Any) -> None:
        print(f"[whatsapp] media disconnected call={session.call_id}", flush=True)
        await conversation.cancel()

    await conversation.run(transport)


class WhatsAppCallManager:
    """Answers WhatsApp calls the CRM forwards, and ends them when asked.

    One per process, beside the `CallRegistry` it shares with phone calls.
    """

    def __init__(
        self,
        settings: Settings,
        registry: CallRegistry,
        *,
        connection_factory: ConnectionFactory = _default_connection,
        runner: ConversationRunner = run_whatsapp_conversation,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self._connection_factory = connection_factory
        self._runner = runner
        #: Running conversations, kept so they are not garbage-collected.
        self._tasks: set[asyncio.Task] = set()

    async def connect(
        self, *, call_id: str, whatsapp_call_id: str, sdp: str, sdp_type: str = "offer"
    ) -> str:
        """Build the peer for Meta's SDP offer; return the SDP answer.

        Raises `CapacityError` when this replica is full and `ValueError` for an
        unusable offer; either way nothing is left reserved or open.
        """
        if not call_id or not whatsapp_call_id or not sdp:
            raise ValueError("call_id, whatsapp_call_id and sdp are required")
        token = self.registry.reserve(call_id)
        connection: WebRTCConnection | None = None
        try:
            connection = self._connection_factory(ice_servers(self.settings))
            await connection.initialize(sdp=sdp, type=sdp_type)
            answer = connection.get_answer() or {}
            answer_sdp = answer.get("sdp")
            if not answer_sdp:
                raise ValueError("WebRTC produced no SDP answer")
        except Exception:
            self.registry.release(token)
            if connection is not None:
                try:
                    await connection.disconnect()
                except Exception:
                    pass
            raise

        session = CallSession(
            call_id=call_id, channel="whatsapp", whatsapp_call_id=whatsapp_call_id
        )
        session.disconnect = connection.disconnect
        self.registry.activate(token, session)
        # Meta's id maps to the same slot, so a terminate by either id finds it.
        self.registry.bind_vobiz_id(token, whatsapp_call_id)
        task = asyncio.create_task(self._run(token, connection, session))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        print(
            f"[whatsapp] answering call={call_id} wa={whatsapp_call_id} "
            f"active={self.registry.snapshot()['active_calls']}",
            flush=True,
        )
        return filter_sdp_for_whatsapp(answer_sdp)

    async def _run(self, token: str, connection: WebRTCConnection, session: CallSession) -> None:
        try:
            await self._runner(connection, self.settings, session)
        except Exception as exc:
            print(f"[whatsapp] call={session.call_id} failed: {type(exc).__name__}: {exc}", flush=True)
        finally:
            self.registry.release(token)
            try:
                await connection.disconnect()
            except Exception:
                pass
            print(
                f"[whatsapp] ended call={session.call_id} "
                f"active={self.registry.snapshot()['active_calls']}",
                flush=True,
            )

    async def terminate(self, *idents: str | None) -> bool:
        """Close the call known by a CRM call id or Meta's call id. Idempotent."""
        closer = self.registry.closer_for(*idents)
        if closer is None:
            return False
        try:
            await closer()
        except Exception as exc:
            print(f"[whatsapp] terminate failed {idents}: {exc}", flush=True)
        return True
