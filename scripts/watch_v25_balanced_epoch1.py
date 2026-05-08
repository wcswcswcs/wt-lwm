#!/usr/bin/env python3
"""Watch WT-LeWM v2.5 balanced health during the current training run."""

from __future__ import annotations

import argparse
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import wandb


KEYS = [
    "trainer/global_step",
    "fit/loss",
    "fit/patch_next_loss",
    "fit/sigreg_loss",
    "fit/structured_pred_loss",
    "fit/slot_area_min_metric",
    "fit/slot_area_max_metric",
    "fit/effective_token_count_metric",
    "fit/dead_token_rate_metric",
    "fit/dominant_token_rate_metric",
    "fit/area_range_violation_metric",
    "fit/assignment_pmax_mean_metric",
    "fit/assignment_entropy_metric",
    "fit/spatial_token_cosine_offdiag_mean_metric",
    "fit/spatial_content_token_cosine_offdiag_mean_metric",
    "fit/pred_spatial_variance_ratio_metric",
    "fit/target_global_variance_metric",
    "fit/target_spatial_variance_metric",
    "fit/target_patch_variance_per_dim_mean_metric",
    "fit/nonfinite_any_loss_metric",
    "fit/decoder_shortcut_active_metric",
    "fit/decoder_shortcut_loss_metric",
    "fit/decoder_shortcut_weighted_loss",
    "fit/decoder_shortcut_zero_margin_metric",
    "fit/decoder_shortcut_pos_margin_metric",
    "fit/decoder_shortcut_shuffle_margin_metric",
    "fit/decoder_shortcut_detach_inputs_metric",
    "fit/patch_local_weighted_loss",
]

TRAIN_STEP_RE = re.compile(
    r"\[train-step\].*?global_step=(?P<step>\d+).*?"
    r"step_time=(?P<step_time>[0-9.]+)s.*?"
    r"loss=(?P<loss>[0-9.eE+-]+).*?"
    r"structured=(?P<structured>[0-9.eE+-]+).*?"
    r"sigreg=(?P<sigreg>[0-9.eE+-]+)"
)


def _finite_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _latest_non_null(rows, key):
    for row in reversed(rows):
        value = _finite_float(row.get(key))
        if value is not None:
            return value
    return None


def _fmt(value, digits=4):
    if value is None:
        return "n/a"
    if abs(value) >= 1000 or (abs(value) < 0.001 and value != 0):
        return f"{value:.3e}"
    return f"{value:.{digits}f}"


def _read_log_tail(log_path: Path, max_bytes: int = 200_000):
    if not log_path.exists():
        return ""
    with log_path.open("rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(size - max_bytes, 0), 0)
        return f.read().decode("utf-8", errors="replace")


def _latest_train_step(log_tail: str):
    latest = None
    for match in TRAIN_STEP_RE.finditer(log_tail):
        latest = {
            "step": int(match.group("step")),
            "step_time": float(match.group("step_time")),
            "loss": float(match.group("loss")),
            "structured": float(match.group("structured")),
            "sigreg": float(match.group("sigreg")),
        }
    return latest


def _classify(metrics, *, ignore_global_collapse=False, args=None):
    issues = []
    warnings = []
    step = metrics.get("step") or 0
    nonfinite = metrics.get("nonfinite")
    area_min = metrics.get("area_min")
    area_max = metrics.get("area_max")
    eff = metrics.get("effective_tokens")
    dead = metrics.get("dead_rate")
    dom = metrics.get("dominant_rate")
    entropy = metrics.get("entropy")
    pmax = metrics.get("pmax")
    token_cos = metrics.get("token_cos")
    content_cos = metrics.get("content_cos")
    var_ratio = metrics.get("pred_spatial_variance_ratio")
    target_global_var = metrics.get("target_global_variance")
    target_spatial_var = metrics.get("target_spatial_variance")
    target_patch_var = metrics.get("target_patch_variance")
    shuffle_margin = metrics.get("decoder_shortcut_shuffle_margin")
    effective_critical_min = float(getattr(args, "effective_critical_min", 4.5) if args is not None else 4.5)
    effective_warning_min = float(getattr(args, "effective_warning_min", 5.5) if args is not None else 5.5)
    shuffle_warning_min = getattr(args, "shuffle_margin_warning_min", None) if args is not None else None

    if nonfinite is not None and nonfinite > 0:
        issues.append(f"nonfinite_any_loss_metric={nonfinite}")
    if area_min is not None and area_min < 0.005:
        issues.append(f"slot_area_min={area_min:.4f} < 0.005")
    elif area_min is not None and area_min < 0.02:
        warnings.append(f"slot_area_min={area_min:.4f} < 0.02")
    if area_max is not None and area_max > 0.45:
        issues.append(f"slot_area_max={area_max:.4f} > 0.45")
    elif area_max is not None and area_max > 0.35:
        warnings.append(f"slot_area_max={area_max:.4f} > 0.35")
    if eff is not None and eff < effective_critical_min:
        issues.append(f"effective_token_count={eff:.2f} < {effective_critical_min:.2f}")
    elif eff is not None and eff < effective_warning_min:
        warnings.append(f"effective_token_count={eff:.2f} < {effective_warning_min:.2f}")
    if dead is not None and dead > 0.20:
        issues.append(f"dead_token_rate={dead:.3f} > 0.20")
    elif dead is not None and dead > 0:
        warnings.append(f"dead_token_rate={dead:.3f} > 0")
    if dom is not None and dom > 0:
        warnings.append(f"dominant_token_rate={dom:.3f} > 0")
    if pmax is not None and entropy is not None and pmax > 0.95 and entropy < 0.15 and step > 1000:
        issues.append(f"assignment too sharp: pmax={pmax:.3f}, entropy={entropy:.3f}")
    if token_cos is not None and token_cos > 0.95 and step > 2000:
        issues.append(f"spatial_token_cosine_offdiag_mean={token_cos:.3f} > 0.95")
    elif token_cos is not None and token_cos > 0.85 and step > 3000:
        warnings.append(f"spatial_token_cosine_offdiag_mean={token_cos:.3f} > 0.85")
    if content_cos is not None and content_cos > 0.98 and step > 3000:
        issues.append(f"spatial_content_token_cosine_offdiag_mean={content_cos:.3f} > 0.98")
    elif content_cos is not None and content_cos > 0.90 and step > 3000:
        warnings.append(f"spatial_content_token_cosine_offdiag_mean={content_cos:.3f} > 0.90")
    if var_ratio is not None and var_ratio < 0.1 and step > 1000:
        issues.append(f"pred_spatial_variance_ratio={var_ratio:.3f} < 0.1")
    if ignore_global_collapse:
        pass
    elif target_global_var is not None and target_global_var < 1e-6 and step > 1000:
        issues.append(f"target_global_variance={target_global_var:.3e} < 1e-6")
    elif target_global_var is not None and target_global_var < 1e-5 and step > 1000:
        warnings.append(f"target_global_variance={target_global_var:.3e} < 1e-5")
    if target_spatial_var is not None and target_spatial_var < 1e-5 and step > 1000:
        issues.append(f"target_spatial_variance={target_spatial_var:.3e} < 1e-5")
    elif target_spatial_var is not None and target_spatial_var < 1e-4 and step > 1000:
        warnings.append(f"target_spatial_variance={target_spatial_var:.3e} < 1e-4")
    if target_patch_var is not None and target_patch_var < 1e-5 and step > 1000:
        issues.append(f"target_patch_variance={target_patch_var:.3e} < 1e-5")
    if (
        shuffle_warning_min is not None
        and shuffle_margin is not None
        and step > 2000
        and shuffle_margin < float(shuffle_warning_min)
    ):
        warnings.append(
            f"decoder_shortcut_shuffle_margin={shuffle_margin:.4f} "
            f"< {float(shuffle_warning_min):.4f}"
        )

    if issues:
        return "CRITICAL", issues, warnings
    if warnings:
        return "WARN", issues, warnings
    return "OK", issues, warnings


def _epoch1_complete(log_tail: str):
    return "[train] epoch=1/10 end" in log_tail or "[train] epoch=2/10 start" in log_tail


def _render_status(args, rows, log_tail, error=None):
    latest_step = _latest_non_null(rows, "trainer/global_step")
    latest_log = _latest_train_step(log_tail)
    if latest_log and (latest_step is None or latest_log["step"] > latest_step):
        latest_step = latest_log["step"]

    metrics = {
        "step": int(latest_step or 0),
        "loss": _latest_non_null(rows, "fit/loss"),
        "patch_next": _latest_non_null(rows, "fit/patch_next_loss"),
        "sigreg": _latest_non_null(rows, "fit/sigreg_loss"),
        "structured": _latest_non_null(rows, "fit/structured_pred_loss"),
        "area_min": _latest_non_null(rows, "fit/slot_area_min_metric"),
        "area_max": _latest_non_null(rows, "fit/slot_area_max_metric"),
        "effective_tokens": _latest_non_null(rows, "fit/effective_token_count_metric"),
        "dead_rate": _latest_non_null(rows, "fit/dead_token_rate_metric"),
        "dominant_rate": _latest_non_null(rows, "fit/dominant_token_rate_metric"),
        "pmax": _latest_non_null(rows, "fit/assignment_pmax_mean_metric"),
        "entropy": _latest_non_null(rows, "fit/assignment_entropy_metric"),
        "token_cos": _latest_non_null(rows, "fit/spatial_token_cosine_offdiag_mean_metric"),
        "content_cos": _latest_non_null(rows, "fit/spatial_content_token_cosine_offdiag_mean_metric"),
        "pred_spatial_variance_ratio": _latest_non_null(rows, "fit/pred_spatial_variance_ratio_metric"),
        "target_global_variance": _latest_non_null(rows, "fit/target_global_variance_metric"),
        "target_spatial_variance": _latest_non_null(rows, "fit/target_spatial_variance_metric"),
        "target_patch_variance": _latest_non_null(rows, "fit/target_patch_variance_per_dim_mean_metric"),
        "nonfinite": _latest_non_null(rows, "fit/nonfinite_any_loss_metric"),
        "decoder_shortcut_active": _latest_non_null(rows, "fit/decoder_shortcut_active_metric"),
        "decoder_shortcut_loss": _latest_non_null(rows, "fit/decoder_shortcut_loss_metric"),
        "decoder_shortcut_weighted": _latest_non_null(rows, "fit/decoder_shortcut_weighted_loss"),
        "decoder_shortcut_zero_margin": _latest_non_null(rows, "fit/decoder_shortcut_zero_margin_metric"),
        "decoder_shortcut_pos_margin": _latest_non_null(rows, "fit/decoder_shortcut_pos_margin_metric"),
        "decoder_shortcut_shuffle_margin": _latest_non_null(rows, "fit/decoder_shortcut_shuffle_margin_metric"),
        "decoder_shortcut_detach_inputs": _latest_non_null(rows, "fit/decoder_shortcut_detach_inputs_metric"),
        "patch_local_weighted_loss": _latest_non_null(rows, "fit/patch_local_weighted_loss"),
    }
    status, issues, warnings = _classify(
        metrics,
        ignore_global_collapse=bool(getattr(args, "ignore_global_collapse", False)),
        args=args,
    )
    if error:
        status = "WARN"
        warnings.append(error)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    complete = _epoch1_complete(log_tail)
    lines = [
        "# WT-LeWM v2.5 Balanced Watcher Status",
        "",
        f"Updated: {now}",
        "",
        f"Run: https://wandb.ai/edward20121127/lewm/runs/{args.run_id}",
        f"Local log: `{args.log_path}`",
        f"Status: **{status}**",
        f"Epoch 1 complete: `{complete}`",
        "",
        "## Latest",
        "",
        "| metric | value |",
        "|---|---:|",
    ]
    for name in (
        "step",
        "loss",
        "structured",
        "sigreg",
        "patch_next",
        "area_min",
        "area_max",
        "effective_tokens",
        "dead_rate",
        "dominant_rate",
        "pmax",
        "entropy",
        "token_cos",
        "content_cos",
        "pred_spatial_variance_ratio",
        "target_global_variance",
        "target_spatial_variance",
        "target_patch_variance",
        "nonfinite",
        "decoder_shortcut_active",
        "decoder_shortcut_loss",
        "decoder_shortcut_weighted",
        "decoder_shortcut_zero_margin",
        "decoder_shortcut_pos_margin",
        "decoder_shortcut_shuffle_margin",
        "decoder_shortcut_detach_inputs",
        "patch_local_weighted_loss",
    ):
        lines.append(f"| {name} | {_fmt(metrics.get(name))} |")
    if latest_log:
        lines += [
            f"| console_step_time | {_fmt(latest_log['step_time'])} s |",
            f"| console_loss | {_fmt(latest_log['loss'])} |",
        ]
    lines += ["", "## Assessment", ""]
    if issues:
        lines.append("Critical issues:")
        lines += [f"- {item}" for item in issues]
    if warnings:
        lines.append("Warnings:")
        lines += [f"- {item}" for item in warnings]
    if not issues and not warnings:
        lines.append("No collapse/anomaly trigger is currently active.")

    tail_rows = rows[-12:]
    if tail_rows:
        lines += [
            "",
            "## Recent History",
            "",
            "| step | loss | patch_next | area_min | area_max | eff_tok | pmax | entropy | content_cos | shuffle_margin | var_ratio | tgt_s_var |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in tail_rows:
            lines.append(
                "| "
                + " | ".join(
                    [
                        _fmt(_finite_float(row.get("trainer/global_step")), 0),
                        _fmt(_finite_float(row.get("fit/loss"))),
                        _fmt(_finite_float(row.get("fit/patch_next_loss"))),
                        _fmt(_finite_float(row.get("fit/slot_area_min_metric"))),
                        _fmt(_finite_float(row.get("fit/slot_area_max_metric"))),
                        _fmt(_finite_float(row.get("fit/effective_token_count_metric"))),
                        _fmt(_finite_float(row.get("fit/assignment_pmax_mean_metric"))),
                        _fmt(_finite_float(row.get("fit/assignment_entropy_metric"))),
                        _fmt(_finite_float(row.get("fit/spatial_content_token_cosine_offdiag_mean_metric"))),
                        _fmt(_finite_float(row.get("fit/decoder_shortcut_shuffle_margin_metric"))),
                        _fmt(_finite_float(row.get("fit/pred_spatial_variance_ratio_metric"))),
                        _fmt(_finite_float(row.get("fit/target_spatial_variance_metric"))),
                    ]
                )
                + " |"
            )
    return "\n".join(lines) + "\n", status, complete


def poll_once(args):
    api = wandb.Api(timeout=30)
    run = api.run(f"{args.entity}/{args.project}/{args.run_id}")
    rows = list(run.scan_history(keys=KEYS, page_size=1000))
    log_tail = _read_log_tail(Path(args.log_path))
    return _render_status(args, rows, log_tail)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entity", default="edward20121127")
    parser.add_argument("--project", default="lewm")
    parser.add_argument("--run-id", default="wt-v25-balanced-p14-vit12-pusht-wandb")
    parser.add_argument("--log-path", default="/workspace/stable_worldmodel/wt-v25-balanced-p14-vit12-pusht-wandb.log")
    parser.add_argument("--status-path", default="/workspace/stable_worldmodel/wt-v25-balanced-p14-vit12-pusht-wandb/V25_BALANCED_WATCHER_STATUS.md")
    parser.add_argument("--interval-sec", type=int, default=300)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--stop-at-epoch1", action="store_true")
    parser.add_argument("--ignore-global-collapse", action="store_true")
    parser.add_argument("--effective-critical-min", type=float, default=4.5)
    parser.add_argument("--effective-warning-min", type=float, default=5.5)
    parser.add_argument("--shuffle-margin-warning-min", type=float, default=None)
    args = parser.parse_args()

    status_path = Path(args.status_path)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            text, status, complete = poll_once(args)
        except Exception as exc:  # noqa: BLE001 - watcher should stay alive.
            log_tail = _read_log_tail(Path(args.log_path))
            text, status, complete = _render_status(args, [], log_tail, error=f"watcher poll failed: {exc}")
        status_path.write_text(text, encoding="utf-8")
        print(f"[watch] status={status} complete={complete} wrote={status_path}", flush=True)
        if args.once or (complete and args.stop_at_epoch1):
            break
        time.sleep(max(int(args.interval_sec), 30))


if __name__ == "__main__":
    main()
