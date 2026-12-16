"""Turn a finished conversation into something a CRM can act on.

Runs *after* the call, never during it. A summarisation request in the live path
would share a rate limit with the conversation itself and add latency to the one
thing on this box that cannot tolerate any, so this happens once the socket is
closed and the pipeline is torn down.

It is also entirely optional. If no API key is set, or the model returns something
unparseable, the CRM still receives the transcript and the duration — which are
the facts. The outcome is an interpretation, and a missing interpretation is much
better than a confident wrong one written into a dealer's pipeline.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

#: Constrained vocabulary. An open-ended `outcome` string would put free text into
#: a column the CRM filters and reports on, and every call would invent a new
#: value. The model picks one of these or the outcome stays unknown.
OUTCOMES = (
    "interested",
    "not_interested",
    # Said they had no time rather than no interest. Worth its own value: the CRM
    # still sends them the details on WhatsApp, which it does not do for someone
    # who declined.
    "customer_busy",
    "callback_requested",
    "site_visit_scheduled",
    "wrong_number",
    "voicemail",
    "no_meaningful_conversation",
)

NEXT_ACTIONS = (
    "schedule_site_visit",
    "send_details",
    "call_back_later",
    "assign_to_agent",
    "close_lead",
    "none",
)

#: What a call can collect about the property the customer wants. Free text in
#: English, as the customer put it — the CRM parses budgets itself.
REQUIREMENT_KEYS = ("budget", "bhk", "locality", "move_in", "purpose")

_PROMPT = (
    "You are summarising a phone call between an AI real-estate assistant and a "
    "customer. The customer may speak Hindi, English, Hinglish or another Indian "
    "language. Reply with JSON only, no prose, using exactly these keys: outcome, "
    "next_action, summary, requirements.\n"
    f"outcome must be one of: {', '.join(OUTCOMES)}.\n"
    f"next_action must be one of: {', '.join(NEXT_ACTIONS)}.\n"
    "summary must be at most two sentences of plain English describing what the "
    "customer wants and what was agreed.\n"
    "requirements must be an object with keys budget, bhk, locality, move_in, purpose. "
    "Each value is a short English phrase in the customer's own terms (for example "
    '"80 lakh to 1 crore", "3 BHK", "Sector 62, Noida", "within 3 months", '
    '"buy" or "rent"), or null if the customer did not say it. Never guess.\n'
    "requirements also has a key other: a list of {name, value} pairs for anything "
    "else the customer said they need or prefer for the property or the purchase, "
    'for example {"name": "Home loan", "value": "needs a loan"}, '
    '{"name": "Furnishing", "value": "fully furnished"}, {"name": "Floor", "value": '
    '"not ground floor"}, {"name": "Parking", "value": "2 cars"}. Use a short English '
    "name and a short English value. Only what the customer actually said; an empty "
    "list if nothing else.\n"
    "If the customer said they were busy, driving or in a meeting and the call ended "
    "there, use outcome customer_busy and next_action send_details.\n"
    "If the call had no real conversation, use outcome no_meaningful_conversation, "
    "next_action none, all requirements null and other an empty list."
)


@dataclass
class CallOutcome:
    outcome: str | None = None
    next_action: str | None = None
    summary: str | None = None
    #: Only the keys the customer actually gave; empty when none. Anything beyond
    #: the fixed keys is under "other", as {name: value}, named by the model.
    requirements: dict[str, Any] = field(default_factory=dict)


def summarize(
    transcript: str,
    *,
    api_key: str | None,
    model: str,
    base_url: str = "https://api.openai.com/v1",
    timeout: int = 20,
) -> CallOutcome:
    """Classify one transcript. Returns an empty outcome rather than raising."""
    text = (transcript or "").strip()
    if not text or not api_key:
        return CallOutcome()
    # A two-line transcript is hold music and a hangup. Asking a model to find
    # intent in it produces invention, so it is classified here instead.
    if len(text) < 40:
        return CallOutcome(
            outcome="no_meaningful_conversation",
            next_action="none",
            summary="Call connected but no meaningful conversation took place.",
        )

    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": _PROMPT},
            {"role": "user", "content": text[:12000]},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0,
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        content = payload["choices"][0]["message"]["content"]
        parsed = _extract_json_object(content)
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        TimeoutError,
        json.JSONDecodeError,
        KeyError,
        IndexError,
    ) as exc:
        print(f"[outcome] summarisation failed: {exc}", flush=True)
        return CallOutcome()

    if not isinstance(parsed, dict):
        print("[outcome] summarisation returned no JSON object", flush=True)
        return CallOutcome()

    outcome = str(parsed.get("outcome") or "").strip()
    next_action = str(parsed.get("next_action") or "").strip()
    return CallOutcome(
        outcome=outcome if outcome in OUTCOMES else None,
        next_action=next_action if next_action in NEXT_ACTIONS else None,
        summary=(str(parsed.get("summary") or "").strip() or None),
        requirements=_requirements(parsed.get("requirements")),
    )


def _outcome_schema() -> dict:
    """The reply's shape, with the CRM's vocabularies as enums so Claude cannot
    invent an outcome the CRM does not filter on."""
    nullable = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    return {
        "type": "object",
        "properties": {
            "outcome": {"type": "string", "enum": list(OUTCOMES)},
            "next_action": {"type": "string", "enum": list(NEXT_ACTIONS)},
            "summary": {"type": "string"},
            "requirements": {
                "type": "object",
                "properties": {
                    **{key: nullable for key in REQUIREMENT_KEYS},
                    "other": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "value": {"type": "string"},
                            },
                            "required": ["name", "value"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": [*REQUIREMENT_KEYS, "other"],
                "additionalProperties": False,
            },
        },
        "required": ["outcome", "next_action", "summary", "requirements"],
        "additionalProperties": False,
    }


def summarize_with_claude(
    transcript: str,
    *,
    api_key: str | None,
    model: str,
    timeout: float = 30.0,
    client: object | None = None,
) -> CallOutcome:
    """`summarize`, on Claude through the official Anthropic SDK. Never raises.

    Structured outputs hold the reply to the schema above, so no fence-stripping
    is needed; the values are still checked against the vocabularies below.
    """
    import anthropic

    text = (transcript or "").strip()
    if not text or not api_key:
        return CallOutcome()
    if len(text) < 40:
        return CallOutcome(
            outcome="no_meaningful_conversation",
            next_action="none",
            summary="Call connected but no meaningful conversation took place.",
        )
    claude = client or anthropic.Anthropic(api_key=api_key, timeout=timeout)
    try:
        response = claude.messages.create(
            model=model,
            max_tokens=4096,
            system=_PROMPT,
            messages=[{"role": "user", "content": text[:12000]}],
            output_config={"format": {"type": "json_schema", "schema": _outcome_schema()}},
        )
    except anthropic.APIStatusError as exc:
        print(f"[outcome] summarisation failed: Claude {exc.status_code}: {exc.message}", flush=True)
        return CallOutcome()
    except anthropic.APIConnectionError as exc:
        print(f"[outcome] summarisation failed: {exc}", flush=True)
        return CallOutcome()
    if response.stop_reason in ("refusal", "max_tokens"):
        print(f"[outcome] summarisation stopped: {response.stop_reason}", flush=True)
        return CallOutcome()
    content = next((block.text for block in response.content if block.type == "text"), "")
    parsed = _extract_json_object(content)
    if not isinstance(parsed, dict):
        return CallOutcome()
    outcome = str(parsed.get("outcome") or "").strip()
    next_action = str(parsed.get("next_action") or "").strip()
    return CallOutcome(
        outcome=outcome if outcome in OUTCOMES else None,
        next_action=next_action if next_action in NEXT_ACTIONS else None,
        summary=(str(parsed.get("summary") or "").strip() or None),
        requirements=_requirements(parsed.get("requirements")),
    )


_EMPTY = {"", "null", "none", "unknown", "n/a", "na", "-"}


#: At most this many extra details from one call, so a rambling call cannot
#: flood the customer's profile.
MAX_OTHER = 12


def _other(value: object) -> dict[str, str]:
    """The model's extra details as {name: value}. Accepts the list of pairs the
    prompt asks for, or a plain object; drops empty and over-long entries."""
    pairs: list[tuple[object, object]] = []
    if isinstance(value, list):
        pairs = [(item.get("name"), item.get("value")) for item in value if isinstance(item, dict)]
    elif isinstance(value, dict):
        pairs = list(value.items())
    cleaned: dict[str, str] = {}
    for raw_name, raw_value in pairs:
        if raw_name is None or raw_value is None or isinstance(raw_value, (dict, list)):
            continue
        name = " ".join(str(raw_name).split())[:40]
        text = " ".join(str(raw_value).split())[:120]
        if not name or text.lower() in _EMPTY or name.lower() in REQUIREMENT_KEYS:
            continue
        cleaned[name[0].upper() + name[1:]] = text
        if len(cleaned) >= MAX_OTHER:
            break
    return cleaned


def _requirements(value: object) -> dict[str, Any]:
    """The known keys with real values, each trimmed to a sane length, plus
    `other` when the customer mentioned anything beyond them."""
    if not isinstance(value, dict):
        return {}
    cleaned: dict[str, Any] = {}
    for key in REQUIREMENT_KEYS:
        raw = value.get(key)
        if raw is None or isinstance(raw, (dict, list)):
            continue
        text = " ".join(str(raw).split())[:80]
        if text.lower() not in _EMPTY:
            cleaned[key] = text
    other = _other(value.get("other"))
    if other:
        cleaned["other"] = other
    return cleaned


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def _extract_json_object(content: str | None) -> dict | None:
    """The JSON object in a reply, tolerating the ways models decorate it.

    `response_format: json_object` is a request, not a guarantee. Behind
    `openrouter/free` each call may land on a different model, and several wrap
    the answer in a ```json fence or put a sentence before it. `json.loads` on that
    raises, and the summary used to be thrown away for formatting alone — the CRM
    lost an outcome the model had in fact produced.

    Strict where it matters: the result must still be one JSON object, and the
    values are checked against `OUTCOMES` / `NEXT_ACTIONS` by the caller, so
    loosening the wrapper does not loosen what is accepted.
    """
    text = _FENCE.sub("", (content or "").strip())
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None
