"""End-to-end verification tests for tools/humanize_bridge."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from tools.humanize_bridge.server import Config, WorkerState, create_app


def test_echo_state_machine() -> None:
    app = create_app(Config(backend="echo"))
    with TestClient(app) as client:
        s0 = client.get("/status").json()
        assert s0["state"] == WorkerState.AWAITING_INPUT.value
        assert s0["ready_for_input"] is True
        assert s0["has_output"] is False

        # Cannot fetch output before submitting
        assert client.get("/output").status_code == 409

        sub = client.post("/input", json={"text": "Hello world test sentence."})
        assert sub.status_code == 202
        job_id = sub.json()["job_id"]

        waited = client.get("/wait-output", params={"job_id": job_id, "timeout": 5}).json()
        assert waited["state"] == WorkerState.OUTPUT_READY.value
        assert waited["has_output"] is True
        assert waited["output"] == "Hello world test sentence."

        # Submitting while output is still uncollected returns 409
        assert client.post("/input", json={"text": "Second"}).status_code == 409

        out = client.get("/output", params={"ack": True}).json()
        assert out["output"] == "Hello world test sentence."
        assert out["next_state"] == WorkerState.AWAITING_INPUT.value

        s1 = client.get("/status").json()
        assert s1["state"] == WorkerState.AWAITING_INPUT.value
        assert s1["ready_for_input"] is True


def test_api_missing_key_is_blocked() -> None:
    app = create_app(Config(backend="api", api_key=""))
    with TestClient(app) as client:
        s0 = client.get("/status").json()
        assert s0["state"] == WorkerState.BLOCKED.value
        assert s0["ready_for_input"] is False


def test_mocked_api_and_llm_backends() -> None:
    async def run_checks() -> None:
        # Mock API backend
        def api_handler(request: httpx.Request) -> httpx.Response:
            assert request.headers["Authorization"] == "Bearer hmai_ak_test"
            payload = json.loads(request.content.decode())
            assert payload["model"] == "humanoidx"
            assert payload["tone"] == "academic"
            return httpx.Response(
                200,
                json={"humanized_text": "Humanized mock output.", "credits_remaining": 499},
            )

        app_api = create_app(Config(backend="api", api_key="hmai_ak_test"))
        coord_api = app_api.state.coordinator
        await coord_api.startup()
        await coord_api._client.aclose()
        coord_api._client = httpx.AsyncClient(transport=httpx.MockTransport(api_handler))

        from tools.humanize_bridge.server import InputRequest

        sub = await coord_api.submit(
            InputRequest(text="Original academic paragraph.", mode="Quality", tone="academic")
        )
        res = await coord_api.wait_for_states(
            {WorkerState.OUTPUT_READY, WorkerState.ERROR, WorkerState.BLOCKED},
            timeout=5.0,
            job_id=sub["job_id"],
        )
        assert res["state"] == WorkerState.OUTPUT_READY.value
        assert res["output"] == "Humanized mock output."
        out = await coord_api.fetch_output(ack=True)
        assert out["next_state"] == WorkerState.AWAITING_INPUT.value
        await coord_api.shutdown()

        # Mock LLM backend
        def llm_handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode())
            assert payload["model"] == "test-model"
            assert len(payload["messages"]) == 2
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "Rewritten via LLM."}}]},
            )

        app_llm = create_app(Config(backend="llm", llm_model="test-model"))
        coord_llm = app_llm.state.coordinator
        await coord_llm.startup()
        await coord_llm._client.aclose()
        coord_llm._client = httpx.AsyncClient(transport=httpx.MockTransport(llm_handler))

        sub2 = await coord_llm.submit(InputRequest(text="AI-sounding draft."))
        res2 = await coord_llm.wait_for_states(
            {WorkerState.OUTPUT_READY, WorkerState.ERROR, WorkerState.BLOCKED},
            timeout=5.0,
            job_id=sub2["job_id"],
        )
        assert res2["state"] == WorkerState.OUTPUT_READY.value
        assert res2["output"] == "Rewritten via LLM."
        await coord_llm.shutdown()

    asyncio.run(run_checks())


def test_live_http_server_and_cli_client() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    server_script = Path(__file__).resolve().parent / "server.py"
    client_script = Path(__file__).resolve().parent / "client.py"
    port = 18765

    proc = subprocess.Popen(
        [sys.executable, str(server_script), "--backend", "echo", "--port", str(port)],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        url = f"http://127.0.0.1:{port}"
        ready = False
        for _ in range(40):
            try:
                r = httpx.get(f"{url}/status", timeout=1.0)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.2)
        assert ready, "Server failed to become ready in time"

        res = subprocess.run(
            [
                sys.executable,
                str(client_script),
                "--url",
                url,
                "roundtrip",
                "--text",
                "Live CLI roundtrip check.",
                "--raw-text-only",
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        assert res.stdout.strip() == "Live CLI roundtrip check."
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    test_echo_state_machine()
    test_api_missing_key_is_blocked()
    test_mocked_api_and_llm_backends()
    test_live_http_server_and_cli_client()
    print("ALL_BRIDGE_TESTS_PASSED")
