import argparse
import json
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import stable_worldmodel as swm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

PALETTE = np.array(
    [
        [230, 57, 70],
        [69, 123, 157],
        [42, 157, 143],
        [233, 196, 106],
        [131, 56, 236],
        [244, 162, 97],
        [29, 53, 87],
        [76, 175, 80],
    ],
    dtype=np.uint8,
)


def preprocess_pixels(pixels: np.ndarray, device: str) -> torch.Tensor:
    x = torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x.unsqueeze(0).to(device)


def add_label(image: np.ndarray, label: str) -> np.ndarray:
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 0), thickness=-1)
    cv2.putText(
        out,
        label,
        (6, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return out


def overlay_mask(image: np.ndarray, mask: np.ndarray, color: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    mask = np.clip(mask, 0.0, 1.0)[..., None]
    color_img = np.broadcast_to(color.reshape(1, 1, 3), image.shape).astype(np.float32)
    base = image.astype(np.float32)
    out = base * (1.0 - alpha * mask) + color_img * (alpha * mask)
    return np.clip(out, 0, 255).astype(np.uint8)


def argmax_overlay(image: np.ndarray, masks: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    token_id = masks.argmax(axis=-1)
    confidence = masks.max(axis=-1, keepdims=True)
    color_img = PALETTE[token_id % len(PALETTE)].astype(np.float32)
    base = image.astype(np.float32)
    out = base * (1.0 - alpha * confidence) + color_img * (alpha * confidence)
    return np.clip(out, 0, 255).astype(np.uint8)


def pmax_heatmap(image: np.ndarray, masks: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    pmax = np.clip(masks.max(axis=-1), 0.0, 1.0)
    heat = cv2.applyColorMap((pmax * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32)
    base = image.astype(np.float32)
    out = base * (1.0 - alpha) + heat * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def make_panel(image: np.ndarray, masks: np.ndarray, label_prefix: str) -> np.ndarray:
    panels = [
        add_label(image, f"{label_prefix} image"),
        add_label(argmax_overlay(image, masks), f"{label_prefix} argmax"),
        add_label(pmax_heatmap(image, masks), f"{label_prefix} pmax"),
    ]
    for k in range(masks.shape[-1]):
        panels.append(add_label(overlay_mask(image, masks[..., k], PALETTE[k]), f"{label_prefix} {k}"))

    n_cols = 4
    while len(panels) % n_cols != 0:
        panels.append(np.zeros_like(image))

    rows = [
        np.concatenate(panels[i : i + n_cols], axis=1)
        for i in range(0, len(panels), n_cols)
    ]
    return np.concatenate(rows, axis=0)


def resize_patch_masks(patch_masks: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    t, n, k = patch_masks.shape
    grid = int(round(n**0.5))
    if grid * grid != n:
        raise ValueError(f"Expected square patch grid, got {n} patches")

    masks_grid = patch_masks.reshape(t, grid, grid, k)
    return np.stack(
        [
            cv2.resize(masks_grid[i], (pixels.shape[2], pixels.shape[1]), interpolation=cv2.INTER_LINEAR)
            for i in range(t)
        ],
        axis=0,
    )


def compute_stats(assignments: np.ndarray) -> dict:
    # assignments: T, H, W, K
    occupancy = assignments.mean(axis=(0, 1, 2))
    entropy_per_patch = -(assignments * np.log(assignments + 1e-12)).sum(axis=-1)
    effective_tokens = float(np.exp(-(occupancy * np.log(occupancy + 1e-12)).sum()))
    empty_rate = float((occupancy < 0.01).mean())
    return {
        "occupancy": occupancy.tolist(),
        "effective_tokens": effective_tokens,
        "empty_rate_occupancy_lt_0.01": empty_rate,
        "assignment_entropy_mean": float(entropy_per_patch.mean()),
        "assignment_entropy_std": float(entropy_per_patch.std()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True)
    parser.add_argument("--dataset", default="pusht_expert_train")
    parser.add_argument("--start-index", type=int, required=True)
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument("--output-dir", default="/workspace/stable_worldmodel/stage-b-wt-lite-pusht-10ep-wandb/token_viz")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fps", type=int, default=8)
    args = parser.parse_args()

    dataset = swm.data.HDF5Dataset(
        args.dataset,
        keys_to_cache=["action", "proprio", "state"],
        cache_dir=Path("/workspace/stable_worldmodel"),
    )
    rows = np.arange(args.start_index, args.start_index + args.num_frames)
    batch = dataset.get_row_data(rows)
    pixels = batch["pixels"]
    episode_ids = np.unique(batch["episode_idx"])
    if len(episode_ids) != 1:
        raise ValueError(f"Requested frames cross episode boundary: {episode_ids.tolist()}")

    model = swm.policy.AutoCostModel(args.policy).to(args.device).eval()
    with torch.no_grad():
        info = {"pixels": preprocess_pixels(pixels, args.device)}
        out = model.encode(info)
        assignment = out["assignment"][0].detach().float().cpu().numpy()
        decoder_masks = None
        if "slot_recon_masks" in out:
            decoder_masks = out["slot_recon_masks"][0].detach().float().cpu().numpy()

    masks = resize_patch_masks(assignment, pixels)
    decoder_masks_resized = resize_patch_masks(decoder_masks, pixels) if decoder_masks is not None else None

    frames = []
    for i in range(masks.shape[0]):
        panels = [make_panel(pixels[i], masks[i], "assign")]
        if decoder_masks_resized is not None:
            panels.append(make_panel(pixels[i], decoder_masks_resized[i], "decoder"))
        frames.append(np.concatenate(panels, axis=0))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(args.policy).name}_idx{args.start_index}_n{args.num_frames}"
    video_path = output_dir / f"{stem}_tokens.mp4"
    stats_path = output_dir / f"{stem}_stats.json"

    imageio.mimsave(video_path, frames, fps=args.fps, macro_block_size=16)
    stats = {"assignment": compute_stats(masks)}
    if decoder_masks_resized is not None:
        stats["decoder_masks"] = compute_stats(decoder_masks_resized)
    stats.update(
        {
            "policy": args.policy,
            "dataset": args.dataset,
            "start_index": args.start_index,
            "num_frames": args.num_frames,
            "episode_idx": int(episode_ids[0]),
            "step_start": int(batch["step_idx"][0]),
            "step_end": int(batch["step_idx"][-1]),
            "video_path": str(video_path),
        }
    )
    stats_path.write_text(json.dumps(stats, indent=2))

    print(f"video_path: {video_path}")
    print(f"stats_path: {stats_path}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
