"""Only a real call may open an audio stream."""

from __future__ import annotations

import dataclasses
import io
import json
import re
import time
import urllib.error

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from pipecat_sarvam_vobiz import call_auth, main
from pipecat_sarvam_vobiz.call_session import CallRegistry

SECRET = "test-secret"
CALL = "960cccf4-7ade-4e27-8c46-221afd336673"
VOBIZ = "97a374e1-da93-409c-bb83-9d658573efe5"


class FakeVobiz:
    def __init__(self, *live: str) -> None:
        self.live = live
        self.asked: list[str | None] = []

    def is_live(self, call_uuid: str | None) -> bool:
        self.asked.append(call_uuid)
        return call_uuid in self.live


@pytest.fixture
def agent(monkeypatch):
    """The real app with the pipeline replaced by a recorder."""
    sessions = []

    async def fake_agent(websocket, settings, session):
        sessions.append((session, main.registry.snapshot()))
        await websocket.send_text("running")
        await websocket.receive_text()

    monkeypatch.setattr(main, "run_vobiz_agent", fake_agent)
    monkeypatch.setattr(main, "registry", CallRegistry(max_concurrent=2))
    monkeypatch.setattr(main, "live_calls", FakeVobiz(VOBIZ))
    monkeypatch.setattr(
        main,
        "settings",
        dataclasses.replace(
            main.settings,
            internal_api_token=SECRET,
            allow_unsigned_streams=False,
            public_base_url="https://agent.example.com",
            vobiz_ws_url=None,
        ),
    )
    client = TestClient(main.app)
    client.sessions = sessions
    return client


def answer_token(call_id: str = CALL, *, ttl: int = 600, secret: str = SECRET) -> str:
    return call_auth.sign(
        secret, call_auth.ANSWER, subject=call_id, expires_at=int(time.time()) + ttl
    )


def stream_path(response) -> str:
    match = re.search(r"wss://agent\.example\.com(/vobiz/ws\?token=[^<]+)<", response.text)
    assert match, response.text
    return match.group(1)


def refused(client, path: str) -> bool:
    try:
        with client.websocket_connect(path):
            return False
    except WebSocketDisconnect:
        return True


def test_token_matches_the_crm_copy() -> None:
    # The same literal is asserted in bcrm-backend. If this changes, so must that.
    assert call_auth.sign("s3cret", "vobiz-answer", subject="call-1", expires_at=1800000000) == (
        "eyJzdWIiOiJjYWxsLTEiLCJleHAiOjE4MDAwMDAwMDB9.K1AQuwmc3RN6ze_gje0_g1Bg0J5_pVYriTgT5ER2wog"
    )


def test_altered_expired_and_misused_tokens_are_rejected() -> None:
    good = answer_token()
    assert call_auth.verify(SECRET, call_auth.ANSWER, good) == CALL
    assert call_auth.verify(SECRET, call_auth.STREAM, good) is None
    assert call_auth.verify("other", call_auth.ANSWER, good) is None
    assert call_auth.verify(None, call_auth.ANSWER, good) is None
    assert call_auth.verify(SECRET, call_auth.ANSWER, answer_token(ttl=-1)) is None
    body, signature = good.split(".")
    other = answer_token("someone-else").split(".")[0]
    for bad in ("", ".", body, f"{other}.{signature}", f"{body}.{signature}x", "é.é"):
        assert call_auth.verify(SECRET, call_auth.ANSWER, bad) is None


def test_outbound_call_signed_by_the_crm_connects(agent) -> None:
    response = agent.post(f"/vobiz/answer?call_id={CALL}&token={answer_token()}")
    with agent.websocket_connect(stream_path(response)) as socket:
        assert socket.receive_text() == "running"
        socket.send_text("bye")
    session, snapshot = agent.sessions[0]
    assert session.call_id == CALL
    assert (snapshot["active_calls"], snapshot["reserved_slots"]) == (1, 0)
    assert main.live_calls.asked == []  # no lookup needed
    assert main.registry.snapshot()["active_calls"] == 0


def test_inbound_call_live_at_vobiz_connects_and_takes_a_slot(agent) -> None:
    response = agent.post("/vobiz/answer", data={"CallUUID": VOBIZ, "From": "91999"})
    with agent.websocket_connect(stream_path(response)) as socket:
        assert socket.receive_text() == "running"
        socket.send_text("bye")
    session, snapshot = agent.sessions[0]
    assert session.call_id is None  # nothing is reported to the CRM
    assert (snapshot["active_calls"], snapshot["probe_sockets"]) == (1, 0)


@pytest.mark.parametrize(
    "query",
    ["", f"?call_id={CALL}", f"?call_id={CALL}&token=junk", f"?token={answer_token()}"],
)
def test_unproven_calls_are_hung_up(agent, query) -> None:
    response = agent.post(f"/vobiz/answer{query}", data={"CallUUID": "not-a-live-call"})
    assert "<Hangup/>" in response.text and "Stream" not in response.text
    assert main.registry.snapshot()["reserved_slots"] == 0


def test_a_token_for_one_call_does_not_answer_another(agent) -> None:
    response = agent.post(f"/vobiz/answer?call_id={CALL}&token={answer_token('other')}")
    assert "<Hangup/>" in response.text


def test_outbound_call_still_works_if_vobiz_drops_our_token(agent) -> None:
    response = agent.post(f"/vobiz/answer?call_id={CALL}", data={"CallUUID": VOBIZ})
    grant = call_auth.read_stream_token(SECRET, stream_path(response).split("token=")[1])
    assert grant.call_id == CALL


def test_strangers_cannot_open_a_stream(agent) -> None:
    expired = call_auth.sign(SECRET, call_auth.STREAM, subject=f"crm:{CALL}", expires_at=1)
    for query in (
        "",
        f"?call_id={CALL}",
        "?token=junk",
        f"?token={expired}",
        f"?token={answer_token()}",
    ):
        assert refused(agent, f"/vobiz/ws{query}"), query
    assert agent.sessions == []
    assert agent.get("/test").status_code == 404


def test_one_token_opens_one_stream_at_a_time(agent) -> None:
    path = "/vobiz/ws?token=" + call_auth.stream_token(SECRET, call_id=CALL, vobiz_call_id=None)
    with agent.websocket_connect(path) as socket:
        assert socket.receive_text() == "running"
        assert refused(agent, path)
        assert main.registry.snapshot()["active_calls"] == 1
        socket.send_text("bye")


def test_without_a_shared_secret_everything_is_refused(agent, monkeypatch) -> None:
    monkeypatch.setattr(
        main, "settings", dataclasses.replace(main.settings, internal_api_token=None)
    )
    assert "<Hangup/>" in agent.post("/vobiz/answer", data={"CallUUID": VOBIZ}).text
    assert refused(agent, "/vobiz/ws")


def test_the_token_is_not_logged(agent, capsys) -> None:
    token = answer_token()
    path = stream_path(agent.post(f"/vobiz/answer?call_id={CALL}&token={token}"))
    out = capsys.readouterr().out
    assert "signed by the CRM" in out
    assert token not in out and path.split("token=")[1] not in out


def test_hangup_reads_vobiz_form_bodies() -> None:
    assert main._callback_fields(b"CallUUID=abc&Event=Hangup")["CallUUID"] == "abc"
    assert main._callback_fields(b'{"CallUUID": "abc"}')["CallUUID"] == "abc"
    assert main._callback_fields(b"") == {}


def lookup(monkeypatch, *replies) -> tuple[bool, list[str]]:
    urls: list[str] = []
    queue = list(replies)

    def fake_urlopen(request, timeout):
        urls.append(request.full_url)
        reply = queue.pop(0)
        if isinstance(reply, int):
            raise urllib.error.HTTPError(request.full_url, reply, "", {}, None)
        if isinstance(reply, Exception):
            raise reply
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(call_auth.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(call_auth.time, "sleep", lambda _s: None)
    client = call_auth.VobizLiveCalls(
        base_url="https://api.vobiz.ai/api/v1", auth_id="ME", auth_token="t"
    )
    return client.is_live(VOBIZ), urls


def test_live_lookup(monkeypatch) -> None:
    live, urls = lookup(monkeypatch, {"call_uuid": VOBIZ, "call_status": "in-progress"})
    assert live
    assert urls == [f"https://api.vobiz.ai/api/v1/Account/ME/Call/{VOBIZ}/?status=live"]
    assert lookup(monkeypatch, 404, {"call_uuid": VOBIZ})[0]  # listed a moment later
    assert not lookup(monkeypatch, 404, 404)[0]
    assert not lookup(monkeypatch, 500)[0]
    assert not lookup(monkeypatch, TimeoutError())[0]
    assert not lookup(monkeypatch, {"calls": []})[0]
