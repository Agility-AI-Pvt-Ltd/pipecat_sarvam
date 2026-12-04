"""WhatsApp calls: SDP answer, capacity, terminate, and the CRM-facing routes."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from pipecat_sarvam_vobiz.call_session import CallRegistry, CapacityError
from pipecat_sarvam_vobiz.settings import load_settings
from pipecat_sarvam_vobiz.whatsapp_call import (
    WhatsAppCallManager,
    filter_sdp_for_whatsapp,
    ice_servers,
)
from pipecat_sarvam_vobiz.whatsapp_routes import build_whatsapp_router

OFFER = "v=0\r\no=- 1 1 IN IP4 0.0.0.0\r\ns=-\r\n"
ANSWER = (
    "v=0\r\n"
    "a=fingerprint:sha-256 AA:BB\r\n"
    "a=fingerprint:sha-384 CC:DD\r\n"
    "a=fingerprint:sha-512 EE:FF\r\n"
    "a=setup:active\r\n"
)


def settings(**overrides):
    base = replace(load_settings(), internal_api_token="secret", whatsapp_calls_enabled=True)
    return replace(base, **overrides)


class FakeConnection:
    def __init__(self, servers, *, fail: bool = False) -> None:
        self.servers = servers
        self.fail = fail
        self.offer: tuple[str, str] | None = None
        self.disconnected = False

    async def initialize(self, sdp: str, type: str) -> None:
        if self.fail:
            raise ValueError("bad offer")
        self.offer = (sdp, type)

    def get_answer(self):
        return {"sdp": ANSWER, "type": "answer"}

    async def disconnect(self) -> None:
        self.disconnected = True


class Harness:
    """A manager whose conversation waits until the test lets it finish."""

    def __init__(self, *, limit: int = 2, fail: bool = False) -> None:
        self.connections: list[FakeConnection] = []
        self.finish = asyncio.Event()
        self.ran: list[str] = []
        self.registry = CallRegistry(max_concurrent=limit)

        def factory(servers):
            connection = FakeConnection(servers, fail=fail)
            self.connections.append(connection)
            return connection

        async def runner(connection, _settings, session):
            self.ran.append(session.call_id)
            await self.finish.wait()

        self.manager = WhatsAppCallManager(
            settings(), self.registry, connection_factory=factory, runner=runner
        )


def test_answer_keeps_only_the_sha256_fingerprint() -> None:
    cleaned = filter_sdp_for_whatsapp(ANSWER)
    assert "sha-256" in cleaned
    assert "sha-384" not in cleaned and "sha-512" not in cleaned
    assert "a=setup:active" in cleaned
    assert cleaned.endswith("\r\n")


def test_turn_servers_get_credentials_and_stun_does_not() -> None:
    found = ice_servers(
        settings(
            whatsapp_ice_servers=("stun:stun.example:3478", "turn:turn.example:3478"),
            whatsapp_turn_username="user",
            whatsapp_turn_credential="pass",
        )
    )
    assert [server.urls for server in found] == ["stun:stun.example:3478", "turn:turn.example:3478"]
    assert found[0].username is None
    assert (found[1].username, found[1].credential) == ("user", "pass")


def test_connect_answers_and_takes_a_capacity_slot() -> None:
    async def scenario() -> None:
        harness = Harness()
        answer = await harness.manager.connect(
            call_id="call-1", whatsapp_call_id="wacid.1", sdp=OFFER
        )
        await asyncio.sleep(0)
        assert "sha-384" not in answer
        assert harness.connections[0].offer == (OFFER, "offer")
        assert harness.registry.snapshot()["active_calls"] == 1
        assert harness.ran == ["call-1"]
        # Finishing the conversation frees the slot and closes the peer.
        harness.finish.set()
        await asyncio.sleep(0.05)
        assert harness.registry.snapshot()["active_calls"] == 0
        assert harness.connections[0].disconnected

    asyncio.run(scenario())


def test_terminate_by_meta_id_closes_the_peer() -> None:
    async def scenario() -> None:
        harness = Harness()
        await harness.manager.connect(call_id="call-1", whatsapp_call_id="wacid.1", sdp=OFFER)
        assert await harness.manager.terminate(None, "wacid.1") is True
        assert harness.connections[0].disconnected
        assert await harness.manager.terminate("unknown") is False
        harness.finish.set()
        await asyncio.sleep(0.05)

    asyncio.run(scenario())


def test_a_full_replica_refuses_and_holds_nothing_open() -> None:
    async def scenario() -> None:
        harness = Harness(limit=1)
        await harness.manager.connect(call_id="call-1", whatsapp_call_id="wacid.1", sdp=OFFER)
        with pytest.raises(CapacityError):
            await harness.manager.connect(call_id="call-2", whatsapp_call_id="wacid.2", sdp=OFFER)
        assert len(harness.connections) == 1  # no peer was even built for call-2
        harness.finish.set()
        await asyncio.sleep(0.05)

    asyncio.run(scenario())


def test_a_bad_offer_releases_its_slot() -> None:
    async def scenario() -> None:
        harness = Harness(fail=True)
        with pytest.raises(ValueError):
            await harness.manager.connect(call_id="call-1", whatsapp_call_id="wacid.1", sdp=OFFER)
        assert harness.registry.snapshot()["active_calls"] == 0
        assert harness.registry.snapshot()["reserved_slots"] == 0
        assert harness.connections[0].disconnected

    asyncio.run(scenario())


def _client(manager: WhatsAppCallManager, **overrides) -> TestClient:
    app = FastAPI()
    app.include_router(build_whatsapp_router(manager, settings(**overrides)))
    return TestClient(app)


class StubManager:
    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.terminated: list[tuple] = []

    async def connect(self, **kwargs) -> str:
        if self.error:
            raise self.error
        return "v=0\r\nanswer\r\n"

    async def terminate(self, *idents) -> bool:
        self.terminated.append(idents)
        return True


BODY = {"call_id": "call-1", "whatsapp_call_id": "wacid.1", "sdp": OFFER}


def test_routes_refuse_without_the_internal_token() -> None:
    client = _client(StubManager())
    assert client.post("/whatsapp/calls/connect", json=BODY).status_code == 403
    assert (
        client.post(
            "/whatsapp/calls/connect", json=BODY, headers={"X-Internal-Token": "wrong"}
        ).status_code
        == 403
    )


def test_routes_fail_closed_when_no_token_is_configured() -> None:
    client = _client(StubManager(), internal_api_token=None)
    response = client.post("/whatsapp/calls/connect", json=BODY, headers={"X-Internal-Token": ""})
    assert response.status_code == 403


def test_routes_refuse_when_switched_off() -> None:
    client = _client(StubManager(), whatsapp_calls_enabled=False)
    response = client.post(
        "/whatsapp/calls/connect", json=BODY, headers={"X-Internal-Token": "secret"}
    )
    assert response.status_code == 403


def test_connect_route_returns_the_answer() -> None:
    client = _client(StubManager())
    response = client.post(
        "/whatsapp/calls/connect", json=BODY, headers={"X-Internal-Token": "secret"}
    )
    assert response.status_code == 200
    assert response.json() == {"sdp": "v=0\r\nanswer\r\n", "sdp_type": "answer"}


def test_connect_route_says_busy_when_full() -> None:
    client = _client(StubManager(error=CapacityError("full")))
    response = client.post(
        "/whatsapp/calls/connect", json=BODY, headers={"X-Internal-Token": "secret"}
    )
    assert response.status_code == 503


def test_terminate_route_passes_both_ids() -> None:
    manager = StubManager()
    client = _client(manager)
    response = client.post(
        "/whatsapp/calls/terminate",
        json={"whatsapp_call_id": "wacid.1"},
        headers={"X-Internal-Token": "secret"},
    )
    assert response.json() == {"terminated": True}
    assert manager.terminated == [(None, "wacid.1")]


def test_a_real_webrtc_offer_gets_an_answer_whatsapp_accepts() -> None:
    """End to end through aiortc and Pipecat's SmallWebRTCConnection: a browser
    style offer with audio goes in, and the answer has audio and only SHA-256."""
    aiortc = pytest.importorskip("aiortc")

    async def scenario() -> str:
        caller = aiortc.RTCPeerConnection()
        caller.addTransceiver("audio", direction="sendrecv")
        await caller.setLocalDescription(await caller.createOffer())
        offer = caller.localDescription.sdp
        registry = CallRegistry(max_concurrent=2)
        finished = asyncio.Event()

        async def runner(connection, _settings, _session):
            await finished.wait()

        manager = WhatsAppCallManager(
            settings(whatsapp_ice_servers=()), registry, runner=runner
        )
        answer = await manager.connect(call_id="call-1", whatsapp_call_id="wacid.1", sdp=offer)
        await manager.terminate("call-1")
        finished.set()
        await caller.close()
        await asyncio.sleep(0.05)
        return answer

    answer = asyncio.run(scenario())
    assert "m=audio" in answer
    assert "a=fingerprint:sha-256" in answer
    assert "sha-384" not in answer and "sha-512" not in answer
