"""CLI client for Claude (or local scripts) to interact with the Headless Humanizer Bridge."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx


def _read_text(text: str | None, file_path: str | None) -> str:
    if text is not None:
        return text
    if file_path is not None:
        return Path(file_path).read_text(encoding="utf-8")
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise SystemExit("Provide --text, --file, or pipe input on stdin.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Client for Headless Humanizer Bridge.")
    parser.add_argument("--url", default="http://127.0.0.1:8765", help="Base server URL.")
    parser.add_argument("--timeout", type=float, default=90.0, help="Long-poll timeout in seconds.")

    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="Check current server state (AWAITING_INPUT / OUTPUT_READY / etc.).")
    sub.add_parser("wait-ready", help="Block until server is asking for input (AWAITING_INPUT).")

    p_submit = sub.add_parser("submit", help="Send text when server is AWAITING_INPUT.")
    p_submit.add_argument("--text", default=None)
    p_submit.add_argument("--file", default=None)
    p_submit.add_argument("--mode", default="Balanced")
    p_submit.add_argument("--tone", default="academic")

    p_wait_out = sub.add_parser("wait-output", help="Block until OUTPUT_READY (or BLOCKED/ERROR).")
    p_wait_out.add_argument("--job-id", default=None)

    p_get = sub.add_parser("get-output", help="Fetch output and ack to reset server to AWAITING_INPUT.")
    p_get.add_argument("--no-ack", action="store_true")

    p_rt = sub.add_parser(
        "roundtrip",
        help="Wait until AWAITING_INPUT -> submit text -> wait for OUTPUT_READY -> fetch & ack.",
    )
    p_rt.add_argument("--text", default=None)
    p_rt.add_argument("--file", default=None)
    p_rt.add_argument("--mode", default="Balanced")
    p_rt.add_argument("--tone", default="academic")
    p_rt.add_argument("--raw-text-only", action="store_true", help="Print only the output text.")

    sub.add_parser("reset", help="Reset server state back to AWAITING_INPUT.")

    args = parser.parse_args()
    base = args.url.rstrip("/")

    with httpx.Client(timeout=args.timeout + 10.0) as client:
        if args.cmd == "status":
            resp = client.get(f"{base}/status")
            resp.raise_for_status()
            print(json.dumps(resp.json(), indent=2, ensure_ascii=False))
            return

        if args.cmd == "wait-ready":
            resp = client.get(f"{base}/wait-ready", params={"timeout": args.timeout})
            resp.raise_for_status()
            data = resp.json()
            print(json.dumps(data, indent=2, ensure_ascii=False))
            if data.get("state") != "AWAITING_INPUT":
                raise SystemExit(2)
            return

        if args.cmd == "submit":
            text = _read_text(args.text, args.file).strip()
            resp = client.post(
                f"{base}/input",
                json={"text": text, "mode": args.mode, "tone": args.tone},
            )
            if resp.status_code == 409:
                print(json.dumps(resp.json(), indent=2, ensure_ascii=False), file=sys.stderr)
                raise SystemExit(3)
            resp.raise_for_status()
            print(json.dumps(resp.json(), indent=2, ensure_ascii=False))
            return

        if args.cmd == "wait-output":
            params: dict[str, object] = {"timeout": args.timeout}
            if args.job_id:
                params["job_id"] = args.job_id
            resp = client.get(f"{base}/wait-output", params=params)
            resp.raise_for_status()
            data = resp.json()
            print(json.dumps(data, indent=2, ensure_ascii=False))
            if data.get("state") != "OUTPUT_READY":
                raise SystemExit(2)
            return

        if args.cmd == "get-output":
            resp = client.get(f"{base}/output", params={"ack": not args.no_ack})
            if resp.status_code == 409:
                print(json.dumps(resp.json(), indent=2, ensure_ascii=False), file=sys.stderr)
                raise SystemExit(3)
            resp.raise_for_status()
            print(json.dumps(resp.json(), indent=2, ensure_ascii=False))
            return

        if args.cmd == "reset":
            resp = client.post(f"{base}/reset")
            resp.raise_for_status()
            print(json.dumps(resp.json(), indent=2, ensure_ascii=False))
            return

        if args.cmd == "roundtrip":
            text = _read_text(args.text, args.file).strip()
            ready = client.get(f"{base}/wait-ready", params={"timeout": args.timeout})
            ready.raise_for_status()
            ready_data = ready.json()
            if ready_data.get("state") != "AWAITING_INPUT":
                print(json.dumps(ready_data, indent=2, ensure_ascii=False), file=sys.stderr)
                raise SystemExit(2)

            sub_resp = client.post(
                f"{base}/input",
                json={"text": text, "mode": args.mode, "tone": args.tone},
            )
            sub_resp.raise_for_status()
            job_id = sub_resp.json()["job_id"]

            out_wait = client.get(
                f"{base}/wait-output",
                params={"job_id": job_id, "timeout": args.timeout},
            )
            out_wait.raise_for_status()
            wait_data = out_wait.json()
            if wait_data.get("state") != "OUTPUT_READY":
                print(json.dumps(wait_data, indent=2, ensure_ascii=False), file=sys.stderr)
                raise SystemExit(2)

            final_resp = client.get(f"{base}/output", params={"ack": True})
            final_resp.raise_for_status()
            final_data = final_resp.json()
            if args.raw_text_only:
                print(final_data["output"])
            else:
                print(json.dumps(final_data, indent=2, ensure_ascii=False))
            return


if __name__ == "__main__":
    main()
