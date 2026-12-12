"""Local HTTP bridge server that coordinates a headless humanizer worker with Claude.

State machine:
    AWAITING_INPUT -> PROCESSING -> OUTPUT_READY -> (ack) -> AWAITING_INPUT
                                  -> BLOCKED / ERROR -> (reset) -> AWAITING_INPUT

Backends (all strictly headless, no browser/CAPTCHA bypass):
    - api  : Official REST API (e.g., https://thehumanizeai.pro/api/v1/humanize)
    - llm  : Any OpenAI-compatible / Ollama / LiteLLM chat-completions endpoint
             using the humanizer editing prompt
    - echo : Local dry-run backend for testing the Claude <-> server loop
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


class WorkerState(str, Enum):
    """Lifecycle states exposed to Claude and local clients."""

    INITIALIZING = "INITIALIZING"
    AWAITING_INPUT = "AWAITING_INPUT"
    PROCESSING = "PROCESSING"
    OUTPUT_READY = "OUTPUT_READY"
    BLOCKED = "BLOCKED"
    ERROR = "ERROR"


@dataclass
class JobRecord:
    """Single-slot active job payload."""

    job_id: str
    input_text: str
    mode: str
    tone: str
    input_words: int
    output_text: str | None = None
    output_words: int = 0
    backend_meta: dict[str, Any] | None = None
    error: str | None = None
    created_at: float = 0.0
    completed_at: float | None = None


class InputRequest(BaseModel):
    """Payload supplied by Claude when state == AWAITING_INPUT."""

    text: str = Field(..., min_length=1, description="Paragraph or text to humanize.")
    mode: str = Field(default="Balanced", description="fast | humanoidx | Balanced | Quality | Max")
    tone: str = Field(default="academic", description="Tone hint (e.g., academic, formal, casual, Free).")
    job_id: str | None = Field(default=None, description="Optional caller-supplied job ID.")


class HumanizeDirectRequest(InputRequest):
    """Blocking one-shot request payload."""

    timeout: float = Field(default=90.0, ge=1.0, le=300.0)


class Config:
    """Runtime configuration resolved from CLI args and environment variables."""

    def __init__(
        self,
        backend: Literal["api", "llm", "echo"] = "api",
        host: str = "127.0.0.1",
        port: int = 8765,
        api_url: str | None = None,
        api_key: str | None = None,
        llm_url: str | None = None,
        llm_model: str | None = None,
        llm_key: str | None = None,
        prompt_path: str | None = None,
        timeout_sec: float = 180.0,
    ) -> None:
        self.backend = backend
        self.host = host
        self.port = port
        self.api_url = api_url or os.environ.get(
            "HUMANIZE_API_URL", "https://thehumanizeai.pro/api/v1/humanize"
        )
        self.api_key = api_key or os.environ.get("HUMANIZE_API_KEY", "")
        self.llm_url = llm_url or os.environ.get(
            "HUMANIZE_LLM_URL", "http://127.0.0.1:11434/v1/chat/completions"
        )
        self.llm_model = llm_model or os.environ.get("HUMANIZE_LLM_MODEL", "llama3.1")
        self.llm_key = llm_key or os.environ.get("HUMANIZE_LLM_KEY", "")
        self.prompt_path = prompt_path or os.environ.get(
            "HUMANIZE_PROMPT_PATH",
            r"D:\skills-hub\skills\blader-humanizer\SKILL.md",
        )
        self.timeout_sec = timeout_sec


DEFAULT_SYSTEM_PROMPT = (
    "Rewrite the user's text so it reads like natural human academic/technical prose "
    "without changing any factual claims, numbers, citations, equations, or technical terms. "
    "Remove AI tells (inflated claims, not-X-but-Y contrasts, forced triads, repetitive dashes, "
    "and generic summary closers). Return ONLY the rewritten text with no preamble."
)


def _load_system_prompt(prompt_path: str) -> str:
    path = Path(prompt_path)
    if not path.is_file():
        return DEFAULT_SYSTEM_PROMPT
    text = path.read_text(encoding="utf-8", errors="ignore")
    # Trim overly long skill files while preserving the core editing rules.
    return (
        "Follow these humanizer editing rules strictly and return ONLY the final rewritten text "
        "(no preamble, no bulleted commentary):\n\n" + text[:2500]
    )


def _word_count(text: str) -> int:
    return len(text.split())


class BridgeCoordinator:
    """Thread/async-safe single-slot state coordinator between Claude and headless backends."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._cond = asyncio.Condition()
        self._state: WorkerState = WorkerState.INITIALIZING
        self._message: str = "Starting headless worker..."
        self._job: JobRecord | None = None
        self._version: int = 0
        self._client: httpx.AsyncClient | None = None
        self._system_prompt: str = DEFAULT_SYSTEM_PROMPT
        self._worker_task: asyncio.Task[None] | None = None

    async def startup(self) -> None:
        """Initialize HTTP client and validate backend configuration."""
        self._client = httpx.AsyncClient(timeout=self.config.timeout_sec)
        if self.config.backend == "llm":
            self._system_prompt = _load_system_prompt(self.config.prompt_path)

        async with self._cond:
            if self.config.backend == "api" and not self.config.api_key:
                self._set_state_locked(
                    WorkerState.BLOCKED,
                    "Missing HUMANIZE_API_KEY (set env var or pass --api-key, or use --backend llm / echo).",
                )
            else:
                self._set_state_locked(
                    WorkerState.AWAITING_INPUT,
                    f"Ready for input (backend={self.config.backend}).",
                )

    async def shutdown(self) -> None:
        """Cancel active worker and close HTTP client."""
        if self._worker_task and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        if self._client:
            await self._client.aclose()

    def _set_state_locked(self, state: WorkerState, message: str) -> None:
        self._state = state
        self._message = message
        self._version += 1
        self._cond.notify_all()

    def snapshot(self, include_output: bool = True) -> dict[str, Any]:
        """Return current server state snapshot."""
        job = self._job
        payload: dict[str, Any] = {
            "state": self._state.value,
            "ready_for_input": self._state == WorkerState.AWAITING_INPUT,
            "has_output": self._state == WorkerState.OUTPUT_READY and job is not None,
            "backend": self.config.backend,
            "version": self._version,
            "message": self._message,
            "job_id": job.job_id if job else None,
        }
        if job is not None:
            payload["input_words"] = job.input_words
            payload["output_words"] = job.output_words
            payload["error"] = job.error
            if include_output and self._state == WorkerState.OUTPUT_READY:
                payload["output"] = job.output_text
                payload["backend_meta"] = job.backend_meta
        return payload

    async def submit(self, req: InputRequest) -> dict[str, Any]:
        """Accept input from Claude when server is AWAITING_INPUT."""
        async with self._cond:
            if self._state != WorkerState.AWAITING_INPUT:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": f"Server is not awaiting input (current state={self._state.value}).",
                        "state": self._state.value,
                    },
                )
            job_id = req.job_id or f"job_{uuid.uuid4().hex[:8]}"
            self._job = JobRecord(
                job_id=job_id,
                input_text=req.text,
                mode=req.mode,
                tone=req.tone,
                input_words=_word_count(req.text),
                created_at=time.time(),
            )
            self._set_state_locked(
                WorkerState.PROCESSING,
                f"Processing {job_id} ({self._job.input_words} words) via {self.config.backend}...",
            )
            self._worker_task = asyncio.create_task(self._run_job(self._job))
            return self.snapshot(include_output=False)

    async def _run_job(self, job: JobRecord) -> None:
        try:
            output_text, meta = await self._execute_backend(job)
            async with self._cond:
                job.output_text = output_text
                job.output_words = _word_count(output_text)
                job.backend_meta = meta
                job.completed_at = time.time()
                self._set_state_locked(
                    WorkerState.OUTPUT_READY,
                    f"Output ready for {job.job_id} ({job.output_words} words).",
                )
        except PermissionError as exc:
            async with self._cond:
                job.error = str(exc)
                self._set_state_locked(WorkerState.BLOCKED, str(exc))
        except Exception as exc:  # noqa: BLE001
            async with self._cond:
                job.error = str(exc)
                self._set_state_locked(WorkerState.ERROR, f"Worker error: {exc}")

    async def _execute_backend(self, job: JobRecord) -> tuple[str, dict[str, Any]]:
        assert self._client is not None
        backend = self.config.backend

        if backend == "echo":
            await asyncio.sleep(0.05)
            return job.input_text, {"backend": "echo", "note": "dry-run echo"}

        if backend == "api":
            if not self.config.api_key:
                raise PermissionError("HUMANIZE_API_KEY is not configured.")
            model_map = {
                "quality": "humanoidx",
                "max": "humanoidx",
                "humanoidx": "humanoidx",
                "balanced": "fast",
                "fast": "fast",
            }
            model_name = model_map.get(job.mode.lower(), "fast")
            body: dict[str, Any] = {"text": job.input_text, "model": model_name}
            if model_name == "humanoidx" and job.tone and job.tone.lower() != "free":
                body["tone"] = job.tone.lower()

            resp = await self._client.post(
                self.config.api_url,
                headers={
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
            )
            if resp.status_code in (401, 403):
                raise PermissionError(
                    f"API access blocked/unauthorized ({resp.status_code}): {resp.text[:300]}"
                )
            resp.raise_for_status()
            data = resp.json()
            text = (
                data.get("humanized_text")
                or data.get("output")
                or data.get("text")
                or data.get("result")
            )
            if not isinstance(text, str) or not text.strip():
                raise RuntimeError(f"Unexpected API response shape: {json.dumps(data)[:300]}")
            return text.strip(), {k: v for k, v in data.items() if k != "humanized_text"}

        if backend == "llm":
            headers = {"Content-Type": "application/json"}
            if self.config.llm_key:
                headers["Authorization"] = f"Bearer {self.config.llm_key}"
            user_prompt = (
                f"Tone: {job.tone} | Strength: {job.mode}\n\n"
                f"Rewrite the following text:\n\n{job.input_text}"
            )
            resp = await self._client.post(
                self.config.llm_url,
                headers=headers,
                json={
                    "model": self.config.llm_model,
                    "messages": [
                        {"role": "system", "content": self._system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.4,
                },
            )
            if resp.status_code in (401, 403):
                raise PermissionError(
                    f"LLM endpoint unauthorized ({resp.status_code}): {resp.text[:300]}"
                )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return content.strip(), {"model": self.config.llm_model}

        raise ValueError(f"Unknown backend: {backend}")

    async def wait_for_states(
        self,
        targets: set[WorkerState],
        timeout: float,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        """Long-poll until state enters one of `targets` (or timeout expires)."""
        deadline = time.monotonic() + timeout
        async with self._cond:
            while True:
                if self._state in targets:
                    if job_id is None or (self._job and self._job.job_id == job_id):
                        return self.snapshot(include_output=True)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    snap = self.snapshot(include_output=True)
                    snap["timed_out"] = True
                    return snap
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=remaining)
                except asyncio.TimeoutError:
                    snap = self.snapshot(include_output=True)
                    snap["timed_out"] = True
                    return snap

    async def fetch_output(self, ack: bool = True) -> dict[str, Any]:
        """Return ready output and optionally acknowledge/reset to AWAITING_INPUT."""
        async with self._cond:
            if self._state != WorkerState.OUTPUT_READY or self._job is None:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": f"No output ready (current state={self._state.value}).",
                        "state": self._state.value,
                    },
                )
            snap = self.snapshot(include_output=True)
            if ack:
                self._job = None
                self._set_state_locked(
                    WorkerState.AWAITING_INPUT,
                    f"Output collected; ready for next input (backend={self.config.backend}).",
                )
                snap["next_state"] = WorkerState.AWAITING_INPUT.value
                snap["ready_for_next_input"] = True
            return snap

    async def reset(self) -> dict[str, Any]:
        """Reset ERROR / OUTPUT_READY / BLOCKED state back to AWAITING_INPUT."""
        if self._worker_task and not self._worker_task.done():
            self._worker_task.cancel()
        async with self._cond:
            self._job = None
            if self.config.backend == "api" and not self.config.api_key:
                self._set_state_locked(
                    WorkerState.BLOCKED,
                    "Missing HUMANIZE_API_KEY (cannot reset to AWAITING_INPUT without key).",
                )
            else:
                self._set_state_locked(
                    WorkerState.AWAITING_INPUT,
                    f"Reset complete; ready for input (backend={self.config.backend}).",
                )
            return self.snapshot(include_output=False)

    async def event_stream(self):
        """Yield Server-Sent Events whenever the state machine changes."""
        last_version = -1
        while True:
            async with self._cond:
                while self._version == last_version:
                    await self._cond.wait()
                last_version = self._version
                snap = self.snapshot(include_output=True)
            yield f"event: state\ndata: {json.dumps(snap)}\n\n"


def create_app(config: Config) -> FastAPI:
    """Build the FastAPI application bound to a BridgeCoordinator."""
    coordinator = BridgeCoordinator(config)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await coordinator.startup()
        try:
            yield
        finally:
            await coordinator.shutdown()

    app = FastAPI(title="Headless Humanizer Bridge", version="1.0.0", lifespan=lifespan)
    app.state.coordinator = coordinator

    @app.get("/status")
    async def get_status() -> dict[str, Any]:
        return coordinator.snapshot(include_output=True)

    @app.get("/wait-ready")
    async def wait_ready(timeout: float = Query(default=60.0, ge=1.0, le=300.0)) -> dict[str, Any]:
        return await coordinator.wait_for_states(
            {WorkerState.AWAITING_INPUT, WorkerState.BLOCKED, WorkerState.ERROR},
            timeout=timeout,
        )

    @app.post("/input", status_code=202)
    async def post_input(req: InputRequest) -> dict[str, Any]:
        return await coordinator.submit(req)

    @app.get("/wait-output")
    async def wait_output(
        job_id: str | None = Query(default=None),
        timeout: float = Query(default=90.0, ge=1.0, le=300.0),
    ) -> dict[str, Any]:
        return await coordinator.wait_for_states(
            {WorkerState.OUTPUT_READY, WorkerState.BLOCKED, WorkerState.ERROR},
            timeout=timeout,
            job_id=job_id,
        )

    @app.get("/output")
    async def get_output(ack: bool = Query(default=True)) -> dict[str, Any]:
        return await coordinator.fetch_output(ack=ack)

    @app.post("/humanize")
    async def humanize_direct(req: HumanizeDirectRequest) -> dict[str, Any]:
        submitted = await coordinator.submit(req)
        result = await coordinator.wait_for_states(
            {WorkerState.OUTPUT_READY, WorkerState.BLOCKED, WorkerState.ERROR},
            timeout=req.timeout,
            job_id=submitted["job_id"],
        )
        if result["state"] == WorkerState.OUTPUT_READY.value:
            return await coordinator.fetch_output(ack=True)
        return result

    @app.post("/reset")
    async def post_reset() -> dict[str, Any]:
        return await coordinator.reset()

    @app.get("/events")
    async def sse_events() -> StreamingResponse:
        return StreamingResponse(coordinator.event_stream(), media_type="text/event-stream")

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start the Headless Humanizer Bridge server.")
    parser.add_argument(
        "--backend",
        choices=["api", "llm", "echo"],
        default=os.environ.get("HUMANIZE_BACKEND", "api"),
        help="Headless backend: 'api' (official REST API), 'llm' (local/OpenAI-compatible), or 'echo' (dry-run).",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--api-url", default=None, help="REST API URL for --backend api.")
    parser.add_argument("--api-key", default=None, help="Bearer API key for --backend api.")
    parser.add_argument("--llm-url", default=None, help="Chat completions URL for --backend llm.")
    parser.add_argument("--llm-model", default=None, help="Model name for --backend llm.")
    parser.add_argument("--llm-key", default=None, help="Optional API key for --backend llm.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(
        backend=args.backend,
        host=args.host,
        port=args.port,
        api_url=args.api_url,
        api_key=args.api_key,
        llm_url=args.llm_url,
        llm_model=args.llm_model,
        llm_key=args.llm_key,
    )
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
