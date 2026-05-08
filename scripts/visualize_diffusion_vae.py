import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL
from omegaconf import OmegaConf


def image_to_numpy(x):
    x = torch.as_tensor(x).detach().float().cpu()
    if x.ndim == 3 and x.shape[0] in {1, 3}:
        x = x.permute(1, 2, 0)
    return x.clamp(0.0, 1.0).numpy()


def normalize_map(x):
    x = np.asarray(x, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.percentile(x, 2))
    hi = float(np.percentile(x, 98))
    if hi <= lo + 1e-8:
        lo = float(x.min())
        hi = float(x.max())
    if hi <= lo + 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def feature_pca_map(features):
    features = torch.as_tensor(features).detach().float().cpu()
    if features.ndim == 3:
        features = features.flatten(1).transpose(0, 1)
    x = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    x = x - x.mean(dim=0, keepdim=True)
    n = int(round(math.sqrt(x.size(0))))
    if n * n != x.size(0) or x.std() < 1e-8:
        return np.zeros((n, n, 3), dtype=np.float32)
    try:
        _, _, vh = torch.linalg.svd(x, full_matrices=False)
        rgb = x @ vh[:3].T
    except RuntimeError:
        rgb = x[:, :3]
        if rgb.size(-1) < 3:
            rgb = F.pad(rgb, (0, 3 - rgb.size(-1)))
    rgb = rgb.reshape(n, n, 3).numpy()
    return np.stack([normalize_map(rgb[..., i]) for i in range(3)], axis=-1)


def map_numpy(x):
    x = torch.as_tensor(x).detach().float().cpu()
    return x.numpy()


def imshow(ax, image, title, cmap=None, vmin=None, vmax=None):
    ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def load_pusht_sample(sample_idx, img_size):
    cfg = OmegaConf.load("config/train/wt_lewm_v2_3.yaml")
    data_cfg = OmegaConf.load("config/train/data/pusht.yaml")
    data_cfg.dataset.num_steps = int(cfg.wm.num_preds) + int(cfg.wm.history_size)
    dataset = swm.data.HDF5Dataset(
        **OmegaConf.to_container(data_cfg.dataset, resolve=False),
        transform=None,
    )
    rnd_gen = torch.Generator().manual_seed(int(cfg.seed))
    _, val_set = spt.data.random_split(
        dataset,
        lengths=[float(cfg.train_split), 1.0 - float(cfg.train_split)],
        generator=rnd_gen,
    )
    item = val_set[int(sample_idx)]
    pixels = item["pixels"]
    if pixels.dtype == torch.uint8:
        pixels_01 = pixels.float() / 255.0
    else:
        pixels_01 = pixels.float()
        if pixels_01.max() > 2.0:
            pixels_01 = pixels_01 / 255.0
    pixels_01 = F.interpolate(
        pixels_01,
        size=(int(img_size), int(img_size)),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    ).clamp(0.0, 1.0)
    return pixels_01


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="stabilityai/sd-vae-ft-mse")
    parser.add_argument("--sample-idx", type=int, default=0)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument(
        "--out-dir",
        default="/workspace/stable_worldmodel/diffusion_vae_visualizations",
    )
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[args.dtype]

    pixels_01 = load_pusht_sample(args.sample_idx, args.img_size)
    if pixels_01.size(0) >= 3:
        frame_indices = sorted({0, pixels_01.size(0) // 2, pixels_01.size(0) - 1})
    else:
        frame_indices = list(range(pixels_01.size(0)))
    labels = [f"frame {idx}" for idx in frame_indices]
    images_01 = pixels_01[frame_indices].to(device=device, dtype=dtype)
    images_vae = images_01 * 2.0 - 1.0

    vae = AutoencoderKL.from_pretrained(
        args.model_id,
        torch_dtype=dtype,
        use_safetensors=True,
    ).to(device)
    vae.eval()

    with torch.no_grad():
        posterior = vae.encode(images_vae).latent_dist
        latent_unscaled = posterior.mode()
        scaling_factor = float(getattr(vae.config, "scaling_factor", 0.18215))
        latents = latent_unscaled * scaling_factor
        recon = vae.decode(latents / scaling_factor).sample
        recon_01 = (recon.float() / 2.0 + 0.5).clamp(0.0, 1.0).cpu()

    images_cpu = images_01.float().cpu()
    latents_cpu = latents.float().cpu()
    err = (recon_01 - images_cpu).abs().mean(dim=1)
    mse = (recon_01 - images_cpu).pow(2).mean(dim=(1, 2, 3))
    mae = (recon_01 - images_cpu).abs().mean(dim=(1, 2, 3))
    psnr = -10.0 * torch.log10(mse.clamp_min(1e-12))

    cols = 9
    rows = len(frame_indices)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.15, rows * 2.25), squeeze=False)
    for r in range(rows):
        z = latents_cpu[r]
        z_norm = z.pow(2).mean(dim=0).sqrt()
        imshow(axes[r, 0], image_to_numpy(images_cpu[r]), f"{labels[r]} original")
        imshow(axes[r, 1], image_to_numpy(recon_01[r]), "VAE recon")
        imshow(axes[r, 2], map_numpy(err[r]), "abs error", "inferno")
        imshow(axes[r, 3], feature_pca_map(z), "latent PCA")
        imshow(axes[r, 4], map_numpy(z_norm), "latent norm", "viridis")
        for c in range(4):
            imshow(axes[r, 5 + c], map_numpy(z[c]), f"latent ch{c}", "coolwarm")

    fig.suptitle(
        f"Diffusion VAE image compression: {args.model_id} | "
        f"latent={tuple(latents_cpu.shape[1:])} | scaling={scaling_factor}",
        fontsize=11,
    )
    fig.tight_layout()
    panel_path = out_dir / "sd_vae_ft_mse_pusht_original_latent_recon.png"
    fig.savefig(panel_path, dpi=150)
    plt.close(fig)

    torch.save(
        {
            "model_id": args.model_id,
            "sample_idx": args.sample_idx,
            "frame_indices": frame_indices,
            "images_01": images_cpu,
            "recon_01": recon_01,
            "latents": latents_cpu,
            "scaling_factor": scaling_factor,
            "mse": mse,
            "mae": mae,
            "psnr": psnr,
        },
        out_dir / "sd_vae_ft_mse_pusht_tensors.pt",
    )

    summary_path = out_dir / "sd_vae_ft_mse_pusht_summary.txt"
    lines = [
        f"model_id: {args.model_id}",
        f"device: {device}",
        f"dtype: {args.dtype}",
        f"sample_idx: {args.sample_idx}",
        f"frame_indices: {frame_indices}",
        f"image_shape: {tuple(images_cpu.shape)}",
        f"latent_shape: {tuple(latents_cpu.shape)}",
        f"scaling_factor: {scaling_factor}",
    ]
    for i, label in enumerate(labels):
        lines.extend(
            [
                f"{label}_mse: {float(mse[i]):.8f}",
                f"{label}_mae: {float(mae[i]):.8f}",
                f"{label}_psnr_db: {float(psnr[i]):.4f}",
            ]
        )
    lines.extend(
        [
            f"latent_mean: {float(latents_cpu.mean()):.8f}",
            f"latent_std: {float(latents_cpu.std()):.8f}",
            f"panel_path: {panel_path}",
            f"tensor_path: {out_dir / 'sd_vae_ft_mse_pusht_tensors.pt'}",
        ]
    )
    summary_path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
