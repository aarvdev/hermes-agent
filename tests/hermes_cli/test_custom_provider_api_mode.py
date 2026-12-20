"""Regression tests for providers.<name>.api_mode resolution (#173167)."""

from hermes_cli.providers import resolve_custom_provider, resolve_user_provider


def test_resolve_user_provider_honors_api_mode_when_transport_omitted():
    user_config = {
        "gpt120": {
            "base_url": "http://192.168.3.115:8001/v1",
            "api_mode": "codex_responses",
        }
    }
    pdef = resolve_user_provider("gpt120", user_config)
    assert pdef is not None
    assert pdef.transport == "codex_responses"


def test_resolve_user_provider_prefers_explicit_transport_over_api_mode():
    user_config = {
        "gpt120": {
            "base_url": "http://192.168.3.115:8001/v1",
            "transport": "anthropic_messages",
            "api_mode": "codex_responses",
        }
    }
    pdef = resolve_user_provider("gpt120", user_config)
    assert pdef is not None
    assert pdef.transport == "anthropic_messages"


def test_resolve_custom_provider_honors_api_mode():
    custom_providers = [
        {
            "name": "Local vLLM",
            "base_url": "http://127.0.0.1:8001/v1",
            "api_mode": "openai_responses",
        }
    ]
    pdef = resolve_custom_provider("Local vLLM", custom_providers)
    assert pdef is not None
    assert pdef.transport == "codex_responses"
