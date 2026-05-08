#!/usr/bin/env python3
"""Monitor WT-LeWM v2.3 Stage B and leave a completion summary.

The watcher is intentionally conservative: it never starts the next stage.
It only records whether Stage B completed, where the artifacts are, and the
latest scalar snippets visible in the local log.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def read_text(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except FileNotFoundError:
        return ""


def process_alive(run_id: str) -> bool:
    try:
        out = subprocess.check_output(
            ["pgrep", "-af", "train.py"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        return False
    return run_id in out


def latest_matching(lines: list[str], pattern: str) -> str | None:
    rx = re.compile(pattern)
    for line in reversed(lines):
        if rx.search(line):
            return line.strip()
    return None


def classify(log_text: str, run_id: str) -> tuple[bool, str]:
    if re.search(r"`Trainer\.fit` stopped: `max_epochs=\d+` reached\.", log_text):
        return True, "completed_max_epochs"
    if "Detected KeyboardInterrupt" in log_text or "KeyboardInterrupt" in log_text:
        return True, "interrupted"
    if "Traceback (most recent call last)" in log_text:
        return True, "failed_traceback"
    if not process_alive(run_id) and log_text:
        return True, "process_exited_without_completion_marker"
    return False, "running"


def build_summary(args: argparse.Namespace, status: str) -> str:
    log_text = read_text(args.log)
    lines = log_text.splitlines()
    pngs = sorted(args.run_dir.glob("visualizations/*.png"))
    ckpts = sorted(args.run_dir.glob("*.ckpt"))
    latest_train = latest_matching(lines, r"\[train-step\]")
    latest_validate = latest_matching(lines, r"\[validate\].*end")
    latest_nonfinite = latest_matching(lines, r"nonfinite-loss|skip-update")
    latest_error = latest_matching(lines, r"Traceback|KeyboardInterrupt|Exception")

    tail_pngs = "\n".join(f"- {p}" for p in pngs[-10:]) or "- none"
    tail_ckpts = "\n".join(f"- {p}" for p in ckpts[-10:]) or "- none"

    return f"""## {args.title}

Updated: {utc_now()}

Status: `{status}`

Run:
- tmux: `{args.train_session}`
- W&B: https://wandb.ai/edward20121127/lewm/runs/{args.run_id}
- local log: `{args.log}`
- run dir: `{args.run_dir}`

Latest scalar snippets:
```text
latest_train: {latest_train or "none"}
latest_validate: {latest_validate or "none"}
latest_nonfinite_or_skip: {latest_nonfinite or "none"}
latest_error: {latest_error or "none"}
```

Latest checkpoints:
{tail_ckpts}

Latest visualizations:
{tail_pngs}

Next planned human/Codex action:
```text
{args.next_action}
```
"""


def append_docs_log(docs_log: Path, summary: str, marker: str) -> None:
    existing = read_text(docs_log)
    if marker in existing:
        return
    with docs_log.open("a") as f:
        f.write("\n\n")
        f.write(marker)
        f.write("\n")
        f.write(summary)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--docs-log", type=Path, default=Path("docs/log.md"))
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument("--train-session", default="wt_v23_patchfix_stageb")
    parser.add_argument("--poll-sec", type=float, default=60.0)
    parser.add_argument("--marker", default="<!-- wt-v23-stageb-watcher-complete -->")
    parser.add_argument("--title", default="WT-LeWM Watcher")
    parser.add_argument(
        "--next-action",
        default=(
            "Inspect the final validation curves, visualizations, checkpoints, and "
            "nonfinite/skip-update counters before deciding the next run."
        ),
    )
    args = parser.parse_args()

    args.status_file.parent.mkdir(parents=True, exist_ok=True)
    marker = args.marker

    while True:
        log_text = read_text(args.log)
        done, status = classify(log_text, args.run_id)
        summary = build_summary(args, status)
        args.status_file.write_text(summary)
        print(f"[{utc_now()}] status={status} status_file={args.status_file}", flush=True)
        if done:
            append_docs_log(args.docs_log, summary, marker)
            print(f"[{utc_now()}] watcher finished status={status}", flush=True)
            return 0
        time.sleep(max(args.poll_sec, 5.0))


if __name__ == "__main__":
    raise SystemExit(main())
