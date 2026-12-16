"""Claude for the live call and the post-call summary: chosen from the key,
and built on Pipecat's Anthropic service / the Anthropic SDK. No network."""

from __future__ import annotations

import json
from types import SimpleNamespace

from pipecat.services.anthropic.llm import AnthropicLLMService

from pipecat_sarvam_vobiz import outcome
from pipecat_sarvam_vobiz.agent import build_llm
from pipecat_sarvam_vobiz.settings import load_settings

TRANSCRIPT = "Agent: Namaste, kitne BHK chahiye?\nCustomer: 2 BHK, Noida mein, rent pe, 25 hazaar tak."


def claude_settings(monkeypatch, **env):
    values = {"ANTHROPIC_API_KEY": "sk-ant-test", "ANTHROPIC_MODEL": "claude-haiku-5-5", "LLM_PROVIDER": "",
              "CALL_SUMMARY_MODEL": "", **env}
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    return load_settings()


def test_a_pasted_key_puts_the_call_and_the_summary_on_claude(monkeypatch) -> None:
    settings = claude_settings(monkeypatch)
    assert (settings.llm_provider, settings.anthropic_model, settings.call_summary_model) == (
        "anthropic",
        "claude-haiku-5-5",
        "claude-haiku-5-5",
    )
    assert "sk-ant-test" not in repr(settings)
    llm = build_llm(settings, system_prompt="Be brief.")
    assert isinstance(llm, AnthropicLLMService)


def test_without_the_key_nothing_changes(monkeypatch) -> None:
    settings = claude_settings(monkeypatch, ANTHROPIC_API_KEY="")
    assert settings.llm_provider == "openai"


def test_llm_provider_openai_still_wins(monkeypatch) -> None:
    assert claude_settings(monkeypatch, LLM_PROVIDER="openai").llm_provider == "openai"


class FakeClaude:
    def __init__(self, reply: dict, stop_reason: str = "end_turn") -> None:
        self.reply, self.stop_reason, self.requests = reply, stop_reason, []
        self.messages = self

    def create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps(self.reply))],
                               stop_reason=self.stop_reason)


def test_the_summary_is_held_to_the_crm_vocabulary() -> None:
    fake = FakeClaude({
        "outcome": "interested",
        "next_action": "send_details",
        "summary": "Wants a 2 BHK on rent in Noida.",
        "requirements": {"budget": "25 hazaar", "bhk": "2 BHK", "locality": "Noida", "move_in": None, "purpose": "rent"},
    })
    result = outcome.summarize_with_claude(TRANSCRIPT, api_key="k", model="claude-haiku-5-5", client=fake)
    assert (result.outcome, result.next_action) == ("interested", "send_details")
    assert result.requirements == {"budget": "25 hazaar", "bhk": "2 BHK", "locality": "Noida", "purpose": "rent"}
    schema = fake.requests[0]["output_config"]["format"]["schema"]
    assert schema["properties"]["outcome"]["enum"] == list(outcome.OUTCOMES)
    assert "temperature" not in fake.requests[0]


def test_a_refused_or_empty_summary_is_an_empty_outcome() -> None:
    fake = FakeClaude({}, stop_reason="refusal")
    assert outcome.summarize_with_claude(TRANSCRIPT, api_key="k", model="m", client=fake) == outcome.CallOutcome()
    assert outcome.summarize_with_claude("", api_key="k", model="m", client=fake) == outcome.CallOutcome()


def test_anything_else_the_customer_needs_comes_back_as_named_details() -> None:
    fake = FakeClaude({
        "outcome": "interested",
        "next_action": "send_details",
        "summary": "Wants to buy a 3 BHK in Noida with a home loan.",
        "requirements": {
            "budget": None, "bhk": "3 BHK", "locality": "Noida", "move_in": None, "purpose": "buy",
            "other": [
                {"name": "home loan", "value": "needs a loan"},
                {"name": "Parking", "value": "2 cars"},
                {"name": "Floor", "value": "unknown"},
                {"name": "bhk", "value": "3"},
            ],
        },
    })
    result = outcome.summarize_with_claude(TRANSCRIPT, api_key="k", model="claude-haiku-5-5", client=fake)
    assert result.requirements["other"] == {"Home loan": "needs a loan", "Parking": "2 cars"}
    schema = fake.requests[0]["output_config"]["format"]["schema"]
    assert "other" in schema["properties"]["requirements"]["required"]


def test_no_extra_details_means_no_other_key() -> None:
    assert outcome._requirements({"bhk": "2 BHK", "other": []}) == {"bhk": "2 BHK"}
    assert outcome._requirements({"bhk": "2 BHK", "other": {"Lift": "must have"}}) == {
        "bhk": "2 BHK",
        "other": {"Lift": "must have"},
    }
