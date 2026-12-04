"""The two routes the CRM calls for a WhatsApp call: connect and terminate.

Not public routes. Meta never calls these: Meta calls the CRM's webhook, and the
CRM calls here with the shared `INTERNAL_API_TOKEN` (the same secret this
service presents on the CRM's `/internal/*`). Fails closed when it is unset.
"""

from __future__ import annotations

import hmac
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from pipecat_sarvam_vobiz.call_session import CapacityError
from pipecat_sarvam_vobiz.settings import Settings
from pipecat_sarvam_vobiz.whatsapp_call import WhatsAppCallManager


class ConnectRequest(BaseModel):
    #: The CRM's call row id: what `/internal/calls/{id}/*` is keyed by.
    call_id: str = Field(min_length=1, max_length=64)
    #: Meta's call id ("wacid.…").
    whatsapp_call_id: str = Field(min_length=1, max_length=512)
    sdp: str = Field(min_length=1)
    sdp_type: str = "offer"


class ConnectResponse(BaseModel):
    sdp: str
    sdp_type: str = "answer"


class TerminateRequest(BaseModel):
    call_id: str | None = None
    whatsapp_call_id: str | None = None


def build_whatsapp_router(manager: WhatsAppCallManager, settings: Settings) -> APIRouter:
    router = APIRouter(prefix="/whatsapp/calls", tags=["whatsapp"])

    def authorize(token: str | None) -> None:
        expected = (settings.internal_api_token or "").strip()
        if not expected:
            raise HTTPException(status_code=403, detail="Internal API is not configured")
        if not token or not hmac.compare_digest(token, expected):
            raise HTTPException(status_code=403, detail="Invalid internal token")
        if not settings.whatsapp_calls_enabled:
            raise HTTPException(status_code=403, detail="WhatsApp calls are switched off")

    @router.post("/connect", response_model=ConnectResponse)
    async def connect(
        payload: ConnectRequest,
        x_internal_token: Annotated[str | None, Header(alias="X-Internal-Token")] = None,
    ) -> ConnectResponse:
        """Meta's SDP offer in, our SDP answer out. The CRM then accepts the call."""
        authorize(x_internal_token)
        try:
            answer = await manager.connect(
                call_id=payload.call_id,
                whatsapp_call_id=payload.whatsapp_call_id,
                sdp=payload.sdp,
                sdp_type=payload.sdp_type,
            )
        except CapacityError as exc:
            # The CRM rejects the call: a caller who hears it end is better off
            # than twenty callers hearing stutter.
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ConnectResponse(sdp=answer)

    @router.post("/terminate")
    async def terminate(
        payload: TerminateRequest,
        x_internal_token: Annotated[str | None, Header(alias="X-Internal-Token")] = None,
    ) -> dict[str, bool]:
        """The call ended on WhatsApp (or the CRM could not accept it). Close it."""
        authorize(x_internal_token)
        found = await manager.terminate(payload.call_id, payload.whatsapp_call_id)
        return {"terminated": found}

    return router
