#!/usr/bin/env python3
"""CLI for the source-frame point-selection harness."""

import argparse
import json
import os
import signal
from pathlib import Path

from point_agent.agent import API_KEY, BASE_URL, MODEL, run
from point_agent.harness import Harness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New run directory; refuses overwrite")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--system-prompt-file", type=Path, help="Optional UTF-8 system instruction appended after the core contract")
    parser.add_argument("--resume", action="store_true", help="Continue the saved conversation with --reply-file")
    parser.add_argument("--reply-file", type=Path, help="With --resume: the person's answer; continues the saved conversation")
    args = parser.parse_args()
    if bool(args.reply_file) != args.resume:
        parser.error("--resume and --reply-file must be supplied together")
    if args.resume and args.task:
        parser.error("--resume uses frozen input_task.json; do not supply --task")
    if not args.resume and not args.task:
        parser.error("--task is required for a new run")
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")
    signal.signal(signal.SIGTERM, interrupt)
    harness = Harness.resume(args.output) if args.resume else Harness(args.task, args.output)
    status = run(harness, model=args.model, base_url=args.base_url,
                 api_key=os.environ.get("OPENAI_API_KEY", API_KEY),
                 max_turns=args.max_turns, timeout=args.timeout,
                 reply=args.reply_file.read_text(encoding="utf-8") if args.reply_file else None,
                 system_suffix=args.system_prompt_file.read_text(encoding="utf-8") if args.system_prompt_file else "")
    print(json.dumps({"status": status}))
    return 0 if status == "submitted" else 2


if __name__ == "__main__":
    raise SystemExit(main())
