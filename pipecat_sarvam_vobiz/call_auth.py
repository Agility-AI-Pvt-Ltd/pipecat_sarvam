"""Only real calls may open an audio stream.

`/vobiz/ws` is on a public address, and every socket it accepts runs Sarvam and
the LLM at our cost. So a stream needs a short-lived token, and a token is only
handed out by the answer URL once the call is proven real, in one of two ways:

* **Outbound** — the CRM signs the answer URL when it dials (`&token=...`), with
  the `INTERNAL_API_TOKEN` both services already share.
* **Inbound** — somebody rang the number, so the CRM never saw the call. Vobiz is
  asked whether that `CallUUID` is live right now.

A token is `base64url(json payload) + "." + base64url(HMAC-SHA256)`. The purpose
is part of what is signed, so an answer token cannot be used as a stream token.
The CRM has its own copy of `sign` in `app/integrations/vobiz/call_token.py`;
the two must stay identical, and a fixed example in both test suites checks it.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

ANSWER = "vobiz-answer"
STREAM = "vobiz-stream"
#: Vobiz opens the stream within a second or two of reading the XML.
STREAM_TTL_SECONDS = 60
_CALL_UUID = re.compile(r"[A-Za-z0-9-]{8,64}")


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _mac(secret: str, purpose: str, body: str) -> str:
    message = f"{purpose}.{body}".encode()
    return _b64(hmac.new(secret.encode("utf-8"), message, hashlib.sha256).digest())


def sign(secret: str, purpose: str, *, subject: str, expires_at: int) -> str:
    body = _b64(json.dumps({"sub": subject, "exp": expires_at}, separators=(",", ":")).encode())
    return f"{body}.{_mac(secret, purpose, body)}"


def verify(
    secret: str | None, purpose: str, token: str | None, *, now: float | None = None
) -> str | None:
    """The token's subject, or None if it is missing, altered or expired."""
    if not secret or not token:
        return None
    body, _, signature = token.partition(".")
    if not hmac.compare_digest(signature.encode(), _mac(secret, purpose, body).encode()):
        return None
    try:
        payload = json.loads(_unb64(body))
        subject, expires_at = str(payload["sub"]), int(payload["exp"])
    except (ValueError, KeyError, TypeError):
        return None
    if expires_at < (time.time() if now is None else now):
        return None
    return subject or None


@dataclass(frozen=True)
class StreamGrant:
    """Which call a stream belongs to."""

    #: The CRM's call id; None for an inbound call, which the CRM has no row for.
    call_id: str | None
    #: The capacity slot this call holds.
    slot: str


def stream_token(secret: str, *, call_id: str | None, vobiz_call_id: str | None) -> str:
    subject = f"crm:{call_id}" if call_id else f"inbound:{vobiz_call_id}"
    return sign(secret, STREAM, subject=subject, expires_at=int(time.time()) + STREAM_TTL_SECONDS)


def read_stream_token(secret: str | None, token: str | None) -> StreamGrant | None:
    kind, _, value = (verify(secret, STREAM, token) or "").partition(":")
    if not value:
        return None
    if kind == "crm":
        return StreamGrant(call_id=value, slot=value)
    if kind == "inbound":
        return StreamGrant(call_id=None, slot=f"inbound-{value}")
    return None


class VobizLiveCalls:
    """Asks Vobiz whether a call is in progress. Blocking; run it on a thread."""

    def __init__(
        self, *, base_url: str, auth_id: str | None, auth_token: str | None, timeout: float = 4.0
    ) -> None:
        base = base_url.strip().rstrip("/")
        for suffix in ("/api/v1", "/v1"):
            base = base.removesuffix(suffix)
        self.base_url = base
        self.auth_id = (auth_id or "").strip()
        self.auth_token = (auth_token or "").strip()
        self.timeout = timeout

    def is_live(self, vobiz_call_id: str | None) -> bool:
        """False for anything but a clear yes, including Vobiz being unreachable."""
        call_uuid = (vobiz_call_id or "").strip()
        if not (_CALL_UUID.fullmatch(call_uuid) and self.auth_id and self.auth_token):
            return False
        # Vobiz can ask for the answer URL a moment before its own API lists the
        # call, so one "not found" is given a second chance.
        for attempt in range(2):
            if attempt:
                time.sleep(0.5)
            found = self._lookup(call_uuid)
            if found is not None:
                return found
        return False

    def _lookup(self, call_uuid: str) -> bool | None:
        url = (
            f"{self.base_url}/api/v1/Account/{urllib.parse.quote(self.auth_id, safe='')}"
            f"/Call/{urllib.parse.quote(call_uuid, safe='')}/?status=live"
        )
        request = urllib.request.Request(
            url,
            headers={
                "X-Auth-ID": self.auth_id,
                "X-Auth-Token": self.auth_token,
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            print(f"[vobiz] live-call lookup failed http={exc.code}", flush=True)
            return False
        except (OSError, ValueError) as exc:
            print(f"[vobiz] live-call lookup failed {type(exc).__name__}", flush=True)
            return False
        # Must name this very call: a list endpoint answering 200 proves nothing.
        named = str(payload.get("call_uuid") or "") if isinstance(payload, dict) else ""
        if named.lower() != call_uuid.lower():
            print("[vobiz] live-call lookup answered without naming the call", flush=True)
            return False
        return True
