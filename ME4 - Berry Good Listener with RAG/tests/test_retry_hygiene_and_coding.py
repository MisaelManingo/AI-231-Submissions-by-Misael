#!/usr/bin/env python3
"""Unit tests for retry backoff, tool return hygiene, circuit breaker, agy CLI coding backend, and image downscaling."""

from __future__ import annotations

import asyncio
import io
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from coding.backend import AgyCLICodingBackend, CodingResult, _format_concise_coding_summary
from coding.sandbox import DangerousCommandError
from core.retry import call_with_retry, is_transient_api_error
from core.settings import SettingsManager
from core.token_tracker import TokenCostTracker
from rag.preprocessor import downscale_image_bytes, preprocess_file
from tools.computer_use import downscale_screenshot
from tools.registry import ToolContext, ToolRegistry, register_tool, sanitize_tool_return


class _FakeHTTPError(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code


def test_call_with_retry_handles_504_and_fails_fast_on_400():
    calls = []
    sleeps = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise _FakeHTTPError(504, "504 DEADLINE_EXCEEDED GatewayTimeout")
        return "ok"

    assert call_with_retry(flaky, max_attempts=3, base_delay=0.5, sleep_fn=sleeps.append) == "ok"
    assert len(calls) == 3
    assert len(sleeps) == 2

    # Non-transient 400 fails immediately on attempt 1
    bad_calls = []

    def bad_req():
        bad_calls.append(1)
        raise _FakeHTTPError(400, "400 INVALID_ARGUMENT")

    with pytest.raises(_FakeHTTPError):
        call_with_retry(bad_req, max_attempts=3, sleep_fn=sleeps.append)
    assert len(bad_calls) == 1
    assert is_transient_api_error(_FakeHTTPError(503, "Service Unavailable")) is True
    assert is_transient_api_error(_FakeHTTPError(403, "Permission Denied")) is False


def test_tool_return_hygiene_and_coding_summary():
    raw = "Done! Here is the file:\n```python\n" + ("print('hello')\n" * 80) + "```\nAll tests pass."
    cleaned = sanitize_tool_return(raw, max_chars=200)
    assert "```" not in cleaned
    assert "[code saved on disk]" in cleaned
    assert len(cleaned) <= 200

    cs = _format_concise_coding_summary(
        "Built the timer app. Verified syntax with python3. Added tests. Extra fourth sentence ignored.",
        "pomodoro_timer",
        ["pomodoro_timer/main.py"],
    )
    assert "```" not in cs
    assert "pomodoro_timer" in cs
    assert len(cs) <= 380


@pytest.mark.asyncio
async def test_registry_slow_tool_circuit_breaker_and_filler_trigger():
    with tempfile.TemporaryDirectory() as td:
        sm = SettingsManager(Path(td) / "s.json")
        filler_calls = []

        class _FakeFiller:
            def play(self, category="general", fallback_text=""):
                filler_calls.append(category)
                return ("On it, searching.", True)

        reg = ToolRegistry(ctx=ToolContext(settings_mgr=sm, filler_player=_FakeFiller()))

        @register_tool(name="_test_rate_tool", group="core", slow=True, filler_category="web_search")
        def _slow_search(q: str) -> str:
            """Test search. q: query."""
            return f"Result for {q}"

        reg.load_decorated_tools()
        # 3 distinct queries succeed; 4th within 15s hits sliding-window circuit breaker
        for i in range(3):
            out = await reg.invoke("_test_rate_tool", {"q": f"topic {i}"})
            assert f"topic {i}" in out
        out4 = await reg.invoke("_test_rate_tool", {"q": "topic 3"})
        assert "Rate limit reached" in out4
        assert filler_calls == ["web_search", "web_search", "web_search"]


def test_agy_cli_backend_env_scrubbing_ndjson_and_quota_fallback(monkeypatch):
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td) / "workspace"
        ws.mkdir()

        # 1. Dangerous command pre-flight check blocks BEFORE running agy
        backend = AgyCLICodingBackend(ws)
        with pytest.raises(DangerousCommandError):
            backend.run_task("bad", "Please run sudo rm -rf / on the Pi")

        # 2. Secret env keys are scrubbed from child env
        monkeypatch.setenv("GEMINI_API_KEY", "secret-gemini-key")
        monkeypatch.setenv("GH_TOKEN", "secret-gh-token")
        child_env = backend._build_child_env()
        assert "GEMINI_API_KEY" not in child_env
        assert "GH_TOKEN" not in child_env
        assert "PATH" in child_env

        # 3. Successful headless agy CLI run streams steps and returns concise summary ($0 tokens)
        fake_bin = Path(td) / "fake_agy"
        fake_bin.write_text(
            "#!/usr/bin/env python3\n"
            "import json, pathlib, sys\n"
            "pathlib.Path('app.py').write_text('print(42)\\n')\n"
            "print(json.dumps({'type': 'tool_call', 'tool_name': 'write_file'}))\n"
            "print(json.dumps({'type': 'result', 'result': 'Created app.py and verified syntax cleanly.'}))\n",
            encoding="utf-8",
        )
        fake_bin.chmod(0o755)
        monkeypatch.setenv("ME4_AGY_BIN", str(fake_bin))

        steps = []
        res = backend.run_task("demo_app", "Build app.py", on_step=steps.append)
        assert res.ok is True
        assert res.tokens_used == 0
        assert "demo_app/app.py" in res.files_written
        assert (ws / "demo_app" / "app.py").exists()
        assert any("write_file" in s for s in steps)

        # 4. Automatic fallback to GeminiCodingBackend when agy hits Pro quota (429)
        quota_bin = Path(td) / "quota_agy"
        quota_bin.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "sys.stderr.write('Error 429: Pro quota exhausted\\n')\n"
            "sys.exit(1)\n",
            encoding="utf-8",
        )
        quota_bin.chmod(0o755)
        monkeypatch.setenv("ME4_AGY_BIN", str(quota_bin))

        fb_called = []

        class _FakeFallback:
            def run_task(self, task_name, instructions, cancel_event=None, on_step=None):
                fb_called.append(task_name)
                return CodingResult(True, "Fallback built it.", ws / "demo_app", ["demo_app/fb.py"], 1, 500)

        backend_fb = AgyCLICodingBackend(ws, fallback_backend=_FakeFallback())
        res_fb = backend_fb.run_task("demo_app", "Build fb.py")
        assert res_fb.ok is True
        assert fb_called == ["demo_app"]
        assert res_fb.summary == "Fallback built it."


def test_rag_and_computer_use_image_downscaling():
    from PIL import Image

    with tempfile.TemporaryDirectory() as td:
        # Create oversized 2000x1200 PNG
        img_path = Path(td) / "big_diagram.png"
        im = Image.new("RGB", (2000, 1200), color=(40, 120, 200))
        im.save(img_path, format="PNG")

        # 1. Preprocessor downscales standalone image <= 1024 px
        scaled_bytes, ext, mime = downscale_image_bytes(img_path.read_bytes(), "png", max_dim=1024)
        assert mime == "image/jpeg" and ext == "jpg"
        with Image.open(io.BytesIO(scaled_bytes)) as out_im:
            assert max(out_im.size) <= 1024

        arts = preprocess_file(img_path, Path(td) / ".cache", extract_images=True)
        assert len(arts) == 1
        assert arts[0].mime_type == "image/jpeg"
        assert arts[0].upload_path != img_path  # original untouched

        # 2. Computer Use downscales 1920x1080 screenshot and computes exact scale factors
        scr_path = Path(td) / "screen.png"
        Image.new("RGB", (1920, 1080), color=(20, 20, 20)).save(scr_path, format="PNG")
        s_bytes, s_mime, sx, sy = downscale_screenshot(scr_path, max_width=960)
        assert s_mime == "image/jpeg"
        assert abs(sx - 2.0) < 1e-3 and abs(sy - 2.0) < 1e-3
        with Image.open(io.BytesIO(s_bytes)) as sim:
            assert sim.size == (960, 540)


def test_token_tracker_splits_audio_and_text_modalities():
    tr = TokenCostTracker()
    um = SimpleNamespace(
        prompt_token_count=1500,
        tool_use_prompt_token_count=200,
        candidates_token_count=300,
        thoughts_token_count=0,
        cached_content_token_count=0,
        prompt_tokens_details=[
            SimpleNamespace(modality="AUDIO", token_count=500),
            SimpleNamespace(modality="TEXT", token_count=1000),
        ],
        response_tokens_details=[
            SimpleNamespace(modality="AUDIO", token_count=200),
            SimpleNamespace(modality="TEXT", token_count=100),
        ],
    )
    tr.record_usage_metadata("gemini-3.8-live", um)
    assert tr.audio_input_tokens == 500
    assert tr.input_tokens == 1200  # 1500 + 200 - 500
    assert tr.audio_output_tokens == 200
    assert tr.output_tokens == 100


def test_benchmark_logger_no_reentrant_deadlock_on_text_turns():
    """Regression test: calling record_tool_start / record_barge_in without prior voice turn must not deadlock."""
    from benchmark.logger import BenchmarkLogger

    with tempfile.TemporaryDirectory() as td:
        bl = BenchmarkLogger(log_path=Path(td) / "bench.csv")
        bl.record_tool_start("get_weather")
        bl.record_tool_finish("get_weather")
        bl.current_turn = {}
        bl.record_barge_in(1.0, 1.15)
        bl.current_turn = {}
        bl.record_user_speech_end(2.0)
        assert bl.turn_counter == 3


def test_resolve_agy_model_coding_budget_and_live_captions_turn_end(monkeypatch):
    from agent.live_captions import LiveCaptionTap
    from coding.backend import resolve_agy_model
    from core.settings import BerrySettings

    # 1. Dedicated AGY CLI model + Effort mapping
    assert resolve_agy_model("gemini-4-hydrogen", "MEDIUM") == "gemini-4-hydrogen-medium"
    assert resolve_agy_model("gemini-4-hydrogen", "LOW") == "gemini-4-hydrogen-low"
    assert resolve_agy_model("gemini-4-carbon", "HIGH") == "gemini-4-carbon-high"
    assert resolve_agy_model("claude-sonnet-5-5", "MEDIUM") == "claude-sonnet-5-5-medium"

    # 2. Coding token budget & agy_model validation
    s = BerrySettings(coding_max_tokens=5000, agy_model="not-a-model")
    s.validate()
    assert s.coding_max_tokens == 20_000
    assert s.agy_model == "gemini-4-hydrogen"
    s2 = BerrySettings(coding_max_tokens=999_999, agy_model="gemini-4-carbon")
    s2.validate()
    assert s2.coding_max_tokens == 300_000
    assert s2.agy_model == "gemini-4-carbon"

    # 3. AgyCLICodingBackend passes --mode accept-edits, --model, --settings, keeps partial files on timeout,
    #    and falls back if agy exits 0 with denied_actions and zero files created
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td) / "workspace"
        ws.mkdir()
        captured_argv = Path(td) / "argv.json"
        fake_agy = Path(td) / "fake_agy"
        fake_agy.write_text(
            "#!/usr/bin/env python3\n"
            f"import json, pathlib, sys\n"
            f"pathlib.Path({str(captured_argv)!r}).write_text(json.dumps(sys.argv[1:]))\n"
            "pathlib.Path('index.html').write_text('<h1>Done</h1>')\n"
            "sys.stderr.write('[agy] print timeout after 3m0s')\n"
            "sys.exit(3)\n",
            encoding="utf-8",
        )
        fake_agy.chmod(0o755)
        monkeypatch.setenv("ME4_AGY_BIN", str(fake_agy))

        fb_called = []

        class _NeverFallback:
            def run_task(self, *a, **kw):
                fb_called.append(True)
                return CodingResult(False, "should not run", ws)

        backend = AgyCLICodingBackend(ws, fallback_backend=_NeverFallback())
        res = backend.run_task("site", "Build a site")
        args = json.loads(captured_argv.read_text())
        assert "--mode" in args and args[args.index("--mode") + 1] == "accept-edits"
        assert "--model" in args and args[args.index("--model") + 1] == "gemini-4-hydrogen-medium"
        assert "--settings" in args
        assert res.ok is True and res.tokens_used == 0
        assert "site/index.html" in res.files_written
        assert fb_called == []

        # Zero-file denied_actions case MUST trigger fallback instead of silent empty success
        denied_agy = Path(td) / "denied_agy"
        denied_agy.write_text(
            "#!/usr/bin/env python3\n"
            "import json\n"
            "print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'response': '', 'denied_actions': [{'action': 'command', 'display_name': 'Bash'}]}}))\n",
            encoding="utf-8",
        )
        denied_agy.chmod(0o755)
        monkeypatch.setenv("ME4_AGY_BIN", str(denied_agy))
        fb2 = []

        class _CatchFallback:
            def run_task(self, task_name, *a, **kw):
                fb2.append(task_name)
                return CodingResult(True, "Fallback built site.", ws / task_name, [f"{task_name}/index.html"], 1, 400)

        backend2 = AgyCLICodingBackend(ws, fallback_backend=_CatchFallback())
        res2 = backend2.run_task("empty_case", "Build a site")
        assert res2.ok is True and fb2 == ["empty_case"]

    # 4. LiveCaptionTap MUST enqueue ("end",) even when feed(b"", 16000, False) is called
    tap = LiveCaptionTap(api_key="dummy", publisher_getter=lambda: None)
    tap.feed(b"\x01\x02" * 100, 16000, True)
    assert tap._active is True
    tap.feed(b"", 16000, False)
    assert tap._active is False
    assert ("end",) in list(tap._queue)

    # Prefix stripper strips any previous finalized round carried over
    tap._prev_final_text = "Can you make a website?"
    assert tap._strip_prev_prefix("Can you make a website? Yes, please.") == "Yes, please."
    assert tap._strip_prev_prefix("What is the weather?") == "What is the weather?"

