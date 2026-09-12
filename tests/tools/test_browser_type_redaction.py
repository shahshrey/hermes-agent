"""Regression tests for browser_type display redaction.

Typed text is passed through the same secret-pattern redactor used for logs:
recognizable credentials (API keys, tokens) are masked in display-facing
output, while normal typed text is left intact.  The raw value is always sent
to the browser backend regardless.
"""

import json
from unittest.mock import patch

from tools.browser_tool import BROWSER_TOOL_SCHEMAS, browser_type


def test_browser_type_redacts_api_key_in_output(monkeypatch):
    monkeypatch.delenv("CAMOFOX_URL", raising=False)
    monkeypatch.delenv("BROWSER_CDP_URL", raising=False)
    monkeypatch.setenv("HERMES_REDACT_SECRETS", "true")
    secret = "sk-proj-ABCD1234567890EFGH"

    with patch(
        "tools.browser_tool._run_browser_command",
        return_value={"success": True},
    ) as mock_run:
        result = json.loads(browser_type("@apikey", secret, task_id="redaction-test"))

    assert result["success"] is True
    assert secret not in json.dumps(result)
    assert result["typed"].startswith("sk-pro")
    # Raw secret still typed into the page.
    mock_run.assert_called_once()
    assert mock_run.call_args.args[2] == ["@apikey", secret]


def test_browser_type_keeps_normal_text_in_output(monkeypatch):
    monkeypatch.delenv("CAMOFOX_URL", raising=False)
    monkeypatch.delenv("BROWSER_CDP_URL", raising=False)
    monkeypatch.setenv("HERMES_REDACT_SECRETS", "true")
    text = "hello world search query"

    with patch(
        "tools.browser_tool._run_browser_command",
        return_value={"success": True},
    ) as mock_run:
        result = json.loads(browser_type("@search", text, task_id="redaction-test"))

    assert result["success"] is True
    assert result["typed"] == text
    mock_run.assert_called_once()
    assert mock_run.call_args.args[2] == ["@search", text]


def test_browser_type_failure_redacts_api_key_in_error(monkeypatch):
    monkeypatch.delenv("CAMOFOX_URL", raising=False)
    monkeypatch.delenv("BROWSER_CDP_URL", raising=False)
    monkeypatch.setenv("HERMES_REDACT_SECRETS", "true")
    secret = "sk-proj-ABCD1234567890EFGH"

    with patch(
        "tools.browser_tool._run_browser_command",
        return_value={
            "success": False,
            "error": f"backend failed while typing {secret}",
            "fallback_warning": f"chrome fallback also saw {secret}",
        },
    ) as mock_run:
        raw_result = browser_type("@apikey", secret, task_id="redaction-test")
        result = json.loads(raw_result)

    assert result["success"] is False
    assert secret not in raw_result
    assert "sk-pro" in raw_result
    mock_run.assert_called_once()
    assert mock_run.call_args.args[2] == ["@apikey", secret]


def test_browser_type_resolves_allowlisted_root_env_secret_without_returning_it(
    monkeypatch, tmp_path
):
    monkeypatch.delenv("CAMOFOX_URL", raising=False)
    monkeypatch.delenv("BROWSER_CDP_URL", raising=False)
    monkeypatch.delenv("LI_LOGIN_PASSWORD_MAIN", raising=False)
    active_home = tmp_path / "profiles" / "active"
    active_home.mkdir(parents=True)
    root_home = tmp_path / "root"
    root_home.mkdir()
    secret = "correct-horse-battery-staple"
    (root_home / ".env").write_text(
        f"LI_LOGIN_PASSWORD_MAIN={secret}\n", encoding="utf-8"
    )

    with (
        patch(
            "tools.browser_secret_typing.browser_env_secret_config",
            return_value=(True, {"LI_LOGIN_PASSWORD_MAIN"}),
        ),
        patch("tools.browser_secret_typing.get_hermes_home", return_value=active_home),
        patch(
            "tools.browser_secret_typing.get_default_hermes_root",
            return_value=root_home,
        ),
        patch(
            "tools.browser_tool._run_browser_command",
            return_value={"success": True},
        ) as mock_run,
    ):
        raw_result = browser_type(
            "@password",
            env_var="LI_LOGIN_PASSWORD_MAIN",
            task_id="env-secret-test",
        )

    result = json.loads(raw_result)
    assert result == {
        "success": True,
        "typed": "<secret from LI_LOGIN_PASSWORD_MAIN>",
        "element": "@password",
    }
    assert secret not in raw_result
    assert mock_run.call_args.args[2] == ["@password", secret]
    assert mock_run.call_args.kwargs["_secret_redactions"] == {
        "LI_LOGIN_PASSWORD_MAIN": secret
    }


def test_browser_type_rejects_unallowlisted_env_secret_without_backend_call():
    with (
        patch(
            "tools.browser_secret_typing.browser_env_secret_config",
            return_value=(True, {"ALLOWED_LOGIN_PASSWORD"}),
        ),
        patch("tools.browser_tool._run_browser_command") as mock_run,
    ):
        result = json.loads(
            browser_type("@password", env_var="OTHER_PASSWORD", task_id="env-secret-test")
        )

    assert result["success"] is False
    assert "not in browser.env_secret_allowlist" in result["error"]
    mock_run.assert_not_called()


def test_browser_type_schema_accepts_env_var_without_requiring_text():
    schema = next(item for item in BROWSER_TOOL_SCHEMAS if item["name"] == "browser_type")
    assert schema["parameters"]["required"] == ["ref"]
    assert "env_var" in schema["parameters"]["properties"]
