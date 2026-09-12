"""End-to-end regression coverage for opt-in browser env-secret typing."""

from __future__ import annotations

import json
import subprocess
from typing import Any, cast
from unittest.mock import MagicMock, mock_open, patch

import pytest

from agent import prompt_builder
from tools import browser_secret_typing as secret_typing
from tools import browser_tool
from tools import browser_use_cli


@pytest.fixture
def secret_homes(tmp_path, monkeypatch):
    active = tmp_path / "profiles" / "work"
    root = tmp_path / "root"
    active.mkdir(parents=True)
    root.mkdir()
    monkeypatch.setattr(secret_typing, "get_hermes_home", lambda: active)
    monkeypatch.setattr(secret_typing, "get_default_hermes_root", lambda: root)
    return active, root


def _enable(monkeypatch, names):
    monkeypatch.setattr(
        secret_typing,
        "browser_env_secret_config",
        lambda: (True, set(names)),
    )


class TestConfigAndResolution:
    def test_merged_config_loader_and_exact_list_allowlist(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.config.load_config_readonly",
            lambda: {
                "browser": {
                    "allow_env_secret_typing": "false",
                    "env_secret_allowlist": [
                        "LOGIN_PASSWORD",
                        " login_password ",
                        "LOGIN_PASSWORD_*",
                        7,
                    ],
                }
            },
        )
        assert secret_typing.browser_env_secret_config() == (
            False,
            {"LOGIN_PASSWORD"},
        )

    def test_non_list_allowlist_fails_closed(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.config.load_config_readonly",
            lambda: {
                "browser": {
                    "allow_env_secret_typing": True,
                    "env_secret_allowlist": "LOGIN_PASSWORD,OTHER_PASSWORD",
                }
            },
        )
        assert secret_typing.browser_env_secret_config() == (True, set())

    def test_active_profile_beats_root_and_process_env(
        self, secret_homes, monkeypatch
    ):
        active, root = secret_homes
        _enable(monkeypatch, {"LOGIN_PASSWORD"})
        (active / ".env").write_text(
            "LOGIN_PASSWORD=profile-fixture-value\n", encoding="utf-8"
        )
        (root / ".env").write_text(
            "LOGIN_PASSWORD=root-fixture-value\n", encoding="utf-8"
        )
        monkeypatch.setenv("LOGIN_PASSWORD", "process-fixture-value")

        value, error = secret_typing.resolve_browser_env_secret("LOGIN_PASSWORD")

        assert error is None
        assert value == "profile-fixture-value"

    def test_root_is_fallback_before_process_env(self, secret_homes, monkeypatch):
        _, root = secret_homes
        _enable(monkeypatch, {"LOGIN_PASSWORD"})
        (root / ".env").write_text(
            "LOGIN_PASSWORD=root-fixture-value\n", encoding="utf-8"
        )
        monkeypatch.setenv("LOGIN_PASSWORD", "process-fixture-value")

        value, error = secret_typing.resolve_browser_env_secret("LOGIN_PASSWORD")

        assert error is None
        assert value == "root-fixture-value"

    def test_process_env_remains_backward_compatible_fallback(
        self, secret_homes, monkeypatch
    ):
        _enable(monkeypatch, {"LOGIN_PASSWORD"})
        monkeypatch.setenv("LOGIN_PASSWORD", "process-fixture-value")

        value, error = secret_typing.resolve_browser_env_secret("LOGIN_PASSWORD")

        assert error is None
        assert value == "process-fixture-value"

    @pytest.mark.parametrize(
        "name",
        [
            "LOGIN_PASSWORD_SUFFIX",
            "login_password",
            "LOGIN-PASSWORD",
            " LOGIN_PASSWORD ",
            "*",
        ],
    )
    def test_allowlist_is_exact_and_names_are_strict(
        self, secret_homes, monkeypatch, name
    ):
        _enable(monkeypatch, {"LOGIN_PASSWORD"})
        value, error = secret_typing.resolve_browser_env_secret(name)
        assert value is None
        assert error


class TestLegacyBrowserBackends:
    def test_agent_browser_stderr_and_result_are_redacted_before_logging(
        self, tmp_path, caplog
    ):
        secret = "fixture-agent-browser-log-password"
        process = MagicMock(returncode=1)
        process.wait.return_value = 1
        fake_session = {
            "session_name": "secret-test-session",
            "session_id": "secret-test-id",
            "cdp_url": None,
        }
        backend_payload = json.dumps(
            {"success": False, "error": f"backend echoed {secret}"}
        )

        with (
            patch("tools.browser_tool._find_agent_browser", return_value="agent-browser"),
            patch("tools.browser_tool._chromium_installed", return_value=True),
            patch("tools.browser_tool._get_session_info", return_value=fake_session),
            patch("tools.browser_tool._socket_safe_tmpdir", return_value=str(tmp_path)),
            patch("tools.browser_tool._build_browser_env", return_value={}),
            patch("tools.browser_tool._get_browser_engine", return_value="auto"),
            patch("tools.browser_tool.subprocess.Popen", return_value=process),
            patch("tools.browser_tool.os.open", return_value=99),
            patch("tools.browser_tool.os.close"),
            patch("tools.interrupt.is_interrupted", return_value=False),
            patch("builtins.open", mock_open(read_data=backend_payload)),
        ):
            result = browser_tool._run_browser_command(
                "secret-test",
                "fill",
                ["@password", secret],
                _secret_redactions={"LOGIN_PASSWORD": secret},
            )

        assert secret not in json.dumps(result)
        assert secret not in caplog.text
        assert "<secret from LOGIN_PASSWORD>" in json.dumps(result)

    def test_camofox_success_never_returns_plain_secret(self, monkeypatch):
        secret = "fixture-camofox-password"
        _enable(monkeypatch, {"LOGIN_PASSWORD"})
        monkeypatch.setenv("LOGIN_PASSWORD", secret)
        monkeypatch.setattr(browser_tool, "_is_camofox_mode", lambda: True)

        with patch(
            "tools.browser_camofox.camofox_type",
            return_value=json.dumps(
                {"success": True, "typed": secret, "element": "password"}
            ),
        ) as backend:
            raw = browser_tool.browser_type("@password", env_var="LOGIN_PASSWORD")

        assert secret not in raw
        assert json.loads(raw)["typed"] == "<secret from LOGIN_PASSWORD>"
        backend.assert_called_once_with("@password", secret, None)

    def test_camofox_error_never_returns_plain_secret(self, monkeypatch):
        secret = "fixture-camofox-error-password"
        _enable(monkeypatch, {"LOGIN_PASSWORD"})
        monkeypatch.setenv("LOGIN_PASSWORD", secret)
        monkeypatch.setattr(browser_tool, "_is_camofox_mode", lambda: True)

        with patch(
            "tools.browser_camofox.camofox_type",
            return_value=json.dumps(
                {"success": False, "error": f"backend echoed {secret}"}
            ),
        ):
            raw = browser_tool.browser_type("@password", env_var="LOGIN_PASSWORD")

        assert secret not in raw
        assert "<secret from LOGIN_PASSWORD>" in raw

    def test_text_call_signature_remains_backward_compatible(self, monkeypatch):
        monkeypatch.setattr(browser_tool, "_is_camofox_mode", lambda: False)
        monkeypatch.setattr(
            browser_tool, "_run_browser_command", lambda *args: {"success": True}
        )
        result = json.loads(browser_tool.browser_type("@field", "ordinary text"))
        assert result["typed"] == "ordinary text"

    def test_both_or_neither_rejected_before_backend(self):
        with patch("tools.browser_tool._run_browser_command") as backend:
            both = json.loads(
                browser_tool.browser_type(
                    "@field", "ordinary text", env_var="LOGIN_PASSWORD"
                )
            )
            neither = json.loads(browser_tool.browser_type("@field"))
            empty_name = json.loads(browser_tool.browser_type("@field", env_var=""))
        assert both["success"] is False
        assert neither["success"] is False
        assert empty_name["success"] is False
        backend.assert_not_called()


class TestBrowserUseBackend:
    def _patch_execution(self, monkeypatch, completed):
        monkeypatch.setattr(browser_use_cli, "_find_cli", lambda: ["browser-use"])
        monkeypatch.setattr(browser_use_cli, "_base_subprocess_env", lambda: {})
        monkeypatch.setattr(browser_use_cli, "_resolve_backend_cdp", lambda *a, **k: None)
        monkeypatch.setattr(browser_use_cli, "_workspace_dir", lambda task_id: None)
        monkeypatch.setattr(browser_use_cli, "_find_screenshot", lambda *a: None)
        run = patch("tools.browser_use_cli.subprocess.run", return_value=completed)
        return run

    def test_injects_only_selected_secret_and_redacts_success_output(
        self, monkeypatch
    ):
        secret = "fixture-browser-use-password"
        _enable(monkeypatch, {"LOGIN_PASSWORD"})
        monkeypatch.setenv("LOGIN_PASSWORD", secret)
        completed = subprocess.CompletedProcess(
            ["browser-use"], 0, stdout=f"typed {secret}\n", stderr=""
        )
        with self._patch_execution(monkeypatch, completed) as run:
            raw = browser_use_cli.browser_exec(
                "fill_input('#password', os.environ['LOGIN_PASSWORD'])",
                env_vars=["LOGIN_PASSWORD"],
            )

        assert secret not in raw
        assert "<secret from LOGIN_PASSWORD>" in raw
        child_env = run.call_args.kwargs["env"]
        assert child_env == {"LOGIN_PASSWORD": secret}

    def test_redacts_failure_stderr(self, monkeypatch):
        secret = "fixture-browser-use-error-password"
        _enable(monkeypatch, {"LOGIN_PASSWORD"})
        monkeypatch.setenv("LOGIN_PASSWORD", secret)
        completed = subprocess.CompletedProcess(
            ["browser-use"], 1, stdout="", stderr=f"failure: {secret}\n"
        )
        with self._patch_execution(monkeypatch, completed):
            raw = browser_use_cli.browser_exec(
                "raise RuntimeError(os.environ['LOGIN_PASSWORD'])",
                env_vars=["LOGIN_PASSWORD"],
            )

        assert secret not in raw
        assert "<secret from LOGIN_PASSWORD>" in raw

    def test_unallowlisted_name_never_launches_backend(self, monkeypatch):
        _enable(monkeypatch, {"LOGIN_PASSWORD"})
        with patch("tools.browser_use_cli.subprocess.run") as run:
            raw = browser_use_cli.browser_exec(
                "print('should not run')", env_vars=["OTHER_PASSWORD"]
            )
        parsed = raw if isinstance(raw, dict) else json.loads(raw)
        assert "not in browser.env_secret_allowlist" in parsed["error"]
        run.assert_not_called()

    def test_schema_keeps_code_required_and_adds_optional_env_vars(self):
        params = cast(dict[str, Any], browser_use_cli.BROWSER_EXEC_SCHEMA["parameters"])
        assert params["required"] == ["code"]
        assert params["properties"]["env_vars"] == {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Optional exact names from browser.env_secret_allowlist to inject "
                "only into this browser execution. Use them directly from "
                "os.environ for user-requested login input; never print or persist "
                "their values."
            ),
        }


def test_prompt_guidance_covers_both_browser_surfaces():
    guidance = prompt_builder.BROWSER_ENV_SECRET_TYPING_GUIDANCE
    assert "browser_type" in guidance
    assert "browser_exec" in guidance
    assert "Never print" in guidance
