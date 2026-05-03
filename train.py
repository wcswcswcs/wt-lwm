import logging
import math
import os
import time
from functools import partial
from itertools import permutations
from pathlib import Path

import hydra
import lightning as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from einops import rearrange
from lightning.pytorch.core.optimizer import LightningOptimizer
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

from jepa import JEPA, JointAdaptiveWTJEPA, ProtectedWTJEPA, WTJEPA
from module import (
    AdaptiveTemporalSlotTokenizer,
    ARPredictor,
    ConceptQueryTransformerAdaptor,
    Embedder,
    EUPEViTWrapper,
    FactorizedSlotPredictor,
    FeatureAdaptor,
    MLP,
    SIGReg,
    SlotConditionedPatchDecoder,
    SlotFeatureDecoder,
    TemporalSlotTokenizer,
    TokenARPredictor,
    WorldTokenizerLite,
    entity_set_chamfer,
)
from utils import get_column_normalizer, get_img_preprocessor, ModelObjectCallBack


torch.set_float32_matmul_precision("high")


def _batch_size_from_batch(batch):
    if isinstance(batch, dict):
        for value in batch.values():
            if torch.is_tensor(value):
                return value.size(0)
    if torch.is_tensor(batch):
        return batch.size(0)
    return None


def _to_float(value):
    if torch.is_tensor(value):
        return float(value.detach().float().mean().cpu())
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _patch_grid_size(num_patches):
    grid = int(round(math.sqrt(int(num_patches))))
    if grid * grid != int(num_patches):
        raise ValueError(f"Expected square patch grid, got num_patches={num_patches}.")
    return grid


def _patch_map(values, grid=None):
    values = torch.as_tensor(values).detach().float().cpu()
    values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    grid = grid or _patch_grid_size(values.numel())
    return values.reshape(grid, grid).numpy()


def _normalize_map(values):
    values = np.asarray(values, dtype=np.float32)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.percentile(values, 2))
    hi = float(np.percentile(values, 98))
    if hi <= lo + 1e-8:
        hi = float(values.max())
        lo = float(values.min())
    if hi <= lo + 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def _feature_pca_map(features, grid=None):
    features = torch.as_tensor(features).detach().float().cpu()
    features = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    grid = grid or _patch_grid_size(features.size(0))
    x = features - features.mean(dim=0, keepdim=True)
    if x.size(0) < 3 or x.float().std() < 1e-8:
        return np.zeros((grid, grid, 3), dtype=np.float32)
    try:
        _, _, vh = torch.linalg.svd(x, full_matrices=False)
        rgb = x @ vh[:3].T
    except RuntimeError:
        rgb = x[:, :3]
        if rgb.size(-1) < 3:
            rgb = F.pad(rgb, (0, 3 - rgb.size(-1)))
    rgb = rgb.reshape(grid, grid, 3).numpy()
    channels = [_normalize_map(rgb[..., c]) for c in range(3)]
    return np.stack(channels, axis=-1)


def _image_from_batch(pixels):
    image = torch.as_tensor(pixels).detach().float().cpu()
    if image.ndim == 3 and image.shape[0] in {1, 3}:
        image = image.permute(1, 2, 0)
    image = torch.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
    if image.min() < -0.05 or image.max() > 1.2:
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3)
        image = image * std + mean
    return image.clamp(0.0, 1.0).numpy()


def _imshow(ax, image, title, cmap=None, vmin=None, vmax=None):
    ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def _slot_entropy(mask):
    mask = torch.as_tensor(mask).detach().float()
    return -(mask.clamp_min(1e-8) * mask.clamp_min(1e-8).log()).sum(dim=-1)


def _slot_centers(mask_seq, image_size):
    mask_seq = torch.as_tensor(mask_seq).detach().float().cpu()
    t, n, k = mask_seq.shape
    grid = _patch_grid_size(n)
    yy, xx = torch.meshgrid(
        torch.linspace(0.5, grid - 0.5, grid),
        torch.linspace(0.5, grid - 0.5, grid),
        indexing="ij",
    )
    coords = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
    coords = coords * (float(image_size) / float(grid))
    denom = mask_seq.sum(dim=1, keepdim=True).transpose(1, 2).clamp_min(1e-6)
    centers = torch.einsum("tnk,nc->tkc", mask_seq, coords) / denom
    return centers.numpy()


def _slot_cosine_matrix(slots):
    slots = F.normalize(torch.as_tensor(slots).detach().float().cpu(), dim=-1)
    return (slots @ slots.transpose(-1, -2)).numpy()


def _patch_focal_weight_map(pred, target, current=None, cfg=None):
    cfg = cfg or {}
    pred = torch.as_tensor(pred).detach().float()
    target = torch.as_tensor(target).detach().float()
    err = (pred - target).pow(2).mean(dim=-1)
    weight = torch.ones_like(err)
    eps = 1e-6
    if current is not None:
        current = torch.as_tensor(current).detach().float()
        change = (target - current).pow(2).mean(dim=-1)
        change = change / change.mean(dim=-1, keepdim=True).clamp_min(eps)
        weight = weight * (
            1.0 + float(cfg.get("alpha_chg", 2.0)) * change.pow(float(cfg.get("gamma_chg", 1.0)))
        )
    hard = err / err.mean(dim=-1, keepdim=True).clamp_min(eps)
    weight = weight * (
        1.0 + float(cfg.get("alpha_hard", 1.0)) * hard.pow(float(cfg.get("gamma_hard", 1.0)))
    )
    rarity = (target - target.mean(dim=-2, keepdim=True)).pow(2).mean(dim=-1)
    rarity = rarity / rarity.mean(dim=-1, keepdim=True).clamp_min(eps)
    weight = weight * (
        1.0
        + float(cfg.get("alpha_rarity", 1.0)) * rarity.pow(float(cfg.get("gamma_rarity", 1.0)))
    )
    return weight.clamp(1.0, float(cfg.get("w_max", 5.0)))


class ConsoleProgressCallback(pl.Callback):
    """Print compact epoch/step timing so long tmux logs stay alive and useful."""

    def __init__(
        self,
        *,
        enabled=True,
        train_every_n_steps=100,
        val_every_n_steps=20,
        log_to_wandb=True,
    ):
        super().__init__()
        self.enabled = enabled
        self.train_every_n_steps = max(1, int(train_every_n_steps))
        self.val_every_n_steps = max(1, int(val_every_n_steps))
        self.log_to_wandb = log_to_wandb
        self._train_step_start = None
        self._val_step_start = None
        self._epoch_start = None

    def _print(self, message):
        if self.enabled:
            print(message, flush=True)

    def on_train_epoch_start(self, trainer, pl_module):
        if not self.enabled:
            return
        self._epoch_start = time.perf_counter()
        self._print(
            f"[train] epoch={trainer.current_epoch + 1}/{trainer.max_epochs} "
            f"start global_step={trainer.global_step}"
        )

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._train_step_start = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self.enabled or self._train_step_start is None:
            return
        step_time = time.perf_counter() - self._train_step_start
        batch_size = _batch_size_from_batch(batch)
        samples_per_sec = None if not batch_size else batch_size / max(step_time, 1e-9)

        if self.log_to_wandb:
            pl_module.log("fit/step_time_sec_metric", step_time, on_step=True, prog_bar=False)
            if samples_per_sec is not None:
                pl_module.log(
                    "fit/samples_per_sec_metric",
                    samples_per_sec,
                    on_step=True,
                    prog_bar=False,
                )

        if trainer.global_step % self.train_every_n_steps != 0:
            return

        loss = None
        if isinstance(outputs, dict):
            loss = _to_float(outputs.get("loss"))
        lr = None
        optimizers = trainer.optimizers
        if optimizers:
            lr = optimizers[0].param_groups[0].get("lr")

        parts = [
            f"[train-step] epoch={trainer.current_epoch + 1}/{trainer.max_epochs}",
            f"batch_idx={batch_idx}",
            f"global_step={trainer.global_step}",
            f"step_time={step_time:.3f}s",
        ]
        if samples_per_sec is not None:
            parts.append(f"samples/s={samples_per_sec:.1f}")
        if loss is not None:
            parts.append(f"loss={loss:.6g}")
        for key, label in [
            ("structured_pred_loss", "structured"),
            ("sigreg_loss", "sigreg"),
            ("sig_global_weighted_loss", "sigG"),
            ("sig_slot_weighted_loss", "sigS"),
            ("sig_patch_target_weighted_loss", "sigP"),
            ("slot_budget_weighted_loss", "budget"),
        ]:
            value = _to_float(outputs.get(key)) if isinstance(outputs, dict) else None
            if value is not None:
                parts.append(f"{label}={value:.4g}")
        if lr is not None:
            parts.append(f"lr={lr:.3e}")
        self._print(" ".join(parts))

    def on_train_epoch_end(self, trainer, pl_module):
        if not self.enabled or self._epoch_start is None:
            return
        elapsed = time.perf_counter() - self._epoch_start
        self._print(
            f"[train] epoch={trainer.current_epoch + 1}/{trainer.max_epochs} "
            f"end elapsed={elapsed:.1f}s global_step={trainer.global_step}"
        )

    def on_validation_epoch_start(self, trainer, pl_module):
        if not self.enabled:
            return
        self._print(
            f"[validate] epoch={trainer.current_epoch + 1}/{trainer.max_epochs} "
            f"start global_step={trainer.global_step}"
        )

    def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
        self._val_step_start = time.perf_counter()

    def on_validation_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
        dataloader_idx=0,
    ):
        if not self.enabled or self._val_step_start is None:
            return
        step_time = time.perf_counter() - self._val_step_start
        if self.log_to_wandb:
            pl_module.log("validate/step_time_sec_metric", step_time, on_step=True, prog_bar=False)
        if (batch_idx + 1) % self.val_every_n_steps == 0:
            self._print(
                f"[val-step] epoch={trainer.current_epoch + 1}/{trainer.max_epochs} "
                f"batch_idx={batch_idx} global_step={trainer.global_step} "
                f"step_time={step_time:.3f}s"
            )

    def on_validation_epoch_end(self, trainer, pl_module):
        if self.enabled:
            self._print(
                f"[validate] epoch={trainer.current_epoch + 1}/{trainer.max_epochs} "
                f"end global_step={trainer.global_step}"
            )


class GradientNormCallback(pl.Callback):
    """Track gradient norms so clipping behavior is visible in logs and W&B."""

    def __init__(
        self,
        *,
        enabled=True,
        max_norm=1.0,
        log_every_n_steps=100,
        log_to_wandb=True,
    ):
        super().__init__()
        self.enabled = enabled
        if max_norm is None:
            self.max_norm = None
        else:
            max_norm = float(max_norm)
            self.max_norm = max_norm if max_norm > 0.0 else None
        self.log_every_n_steps = max(1, int(log_every_n_steps))
        self.log_to_wandb = log_to_wandb

    def _grad_norm(self, pl_module):
        norms = []
        try:
            parameters = pl_module.parameters(with_callbacks=False)
        except TypeError:
            parameters = pl_module.parameters()
        for parameter in parameters:
            if parameter.grad is None:
                continue
            grad = parameter.grad.detach()
            if not torch.isfinite(grad).all():
                grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
            norms.append(torch.linalg.vector_norm(grad.float(), ord=2))
        if not norms:
            return None
        return torch.linalg.vector_norm(torch.stack(norms), ord=2)

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        if not self.enabled:
            return
        grad_norm = self._grad_norm(pl_module)
        if grad_norm is None:
            return
        if self.log_to_wandb:
            pl_module.log("fit/grad_norm_metric", grad_norm, on_step=True, prog_bar=False)
            pl_module.log("fit/grad_norm_pre_clip_metric", grad_norm, on_step=True, prog_bar=False)
            clip_enabled = torch.as_tensor(
                1.0 if self.max_norm is not None else 0.0,
                device=grad_norm.device,
                dtype=grad_norm.dtype,
            )
            pl_module.log("fit/grad_clip_enabled_metric", clip_enabled, on_step=True, prog_bar=False)
        if self.max_norm is None:
            if self.log_to_wandb:
                clipped = torch.zeros((), device=grad_norm.device, dtype=grad_norm.dtype)
                pl_module.log("fit/grad_clip_active_metric", clipped, on_step=True, prog_bar=False)
            if trainer.global_step % self.log_every_n_steps == 0:
                print(
                    f"[grad] global_step={trainer.global_step} "
                    f"grad_norm={float(grad_norm.cpu()):.6g} clipping=off",
                    flush=True,
                )
            return

        max_norm = max(self.max_norm, 1e-12)
        clip_coef = torch.clamp(max_norm / (grad_norm + 1e-12), max=1.0)
        clipped = (grad_norm > max_norm).float()
        clipped_norm = torch.minimum(
            grad_norm,
            torch.as_tensor(max_norm, device=grad_norm.device, dtype=grad_norm.dtype),
        )
        if self.log_to_wandb:
            pl_module.log("fit/grad_norm_clipped_metric", clipped_norm, on_step=True, prog_bar=False)
            pl_module.log("fit/grad_clip_coef_metric", clip_coef, on_step=True, prog_bar=False)
            pl_module.log("fit/grad_clip_active_metric", clipped, on_step=True, prog_bar=False)
        if trainer.global_step % self.log_every_n_steps == 0:
            print(
                f"[grad] global_step={trainer.global_step} "
                f"grad_norm_pre_clip={float(grad_norm.cpu()):.6g} "
                f"grad_norm_clipped={float(clipped_norm.cpu()):.6g} "
                f"clip_coef={float(clip_coef.cpu()):.4f} "
                f"clip_active={int(float(clipped.cpu()))} max_norm={self.max_norm:.3g}",
                flush=True,
            )


class EUPELoRAScheduleCallback(pl.Callback):
    """Keep EUPE frozen first, then activate installed LoRA adapters by epoch."""

    def __init__(
        self,
        *,
        enabled=False,
        start_epoch=5,
        log_to_wandb=True,
        **_,
    ):
        super().__init__()
        self.enabled = bool(enabled)
        self.start_epoch = max(0, int(start_epoch))
        self.log_to_wandb = bool(log_to_wandb)
        self._last_active = None

    @staticmethod
    def _get_encoder(pl_module):
        model = getattr(pl_module, "model", None)
        if model is None:
            return None
        return getattr(model, "encoder", None)

    def _apply(self, trainer, pl_module, *, log=False):
        encoder = self._get_encoder(pl_module)
        if not self.enabled or encoder is None or not hasattr(encoder, "set_lora_active"):
            return
        active = trainer.current_epoch >= self.start_epoch
        encoder.set_lora_active(active)
        lora_params = (
            encoder.lora_parameter_count()
            if hasattr(encoder, "lora_parameter_count")
            else 0
        )
        if self._last_active is None or self._last_active != active:
            print(
                f"[eupe-lora] epoch={trainer.current_epoch + 1}/{trainer.max_epochs} "
                f"active={active} start_epoch={self.start_epoch} "
                f"lora_params={lora_params}",
                flush=True,
            )
        self._last_active = active
        if log and self.log_to_wandb:
            pl_module.log(
                "fit/eupe_lora_active_metric",
                torch.as_tensor(float(active), device=pl_module.device),
                on_step=False,
                on_epoch=True,
                prog_bar=False,
            )
            pl_module.log(
                "fit/eupe_lora_param_count_metric",
                torch.as_tensor(float(lora_params), device=pl_module.device),
                on_step=False,
                on_epoch=True,
                prog_bar=False,
            )

    def on_fit_start(self, trainer, pl_module):
        self._apply(trainer, pl_module)

    def on_train_epoch_start(self, trainer, pl_module):
        self._apply(trainer, pl_module, log=True)

    def on_validation_epoch_start(self, trainer, pl_module):
        self._apply(trainer, pl_module)


class ValidationVisualizationCallback(pl.Callback):
    """Save fixed validation visual diagnostics and upload them to W&B."""

    def __init__(
        self,
        *,
        cfg,
        run_dir,
        enabled=True,
        every_n_epochs=1,
        max_batches=1,
        max_samples=1,
        log_to_wandb=True,
        include_sanity=False,
        save_dir="visualizations",
        wandb_step=None,
    ):
        super().__init__()
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.enabled = bool(enabled)
        self.every_n_epochs = max(1, int(every_n_epochs))
        self.max_batches = max(1, int(max_batches))
        self.max_samples = max(1, int(max_samples))
        self.log_to_wandb = bool(log_to_wandb)
        self.include_sanity = bool(include_sanity)
        self.save_dir = self.run_dir / save_dir
        self.wandb_step = None if wandb_step is None else int(wandb_step)
        self._logged_batches = 0

    def on_validation_epoch_start(self, trainer, pl_module):
        self._logged_batches = 0

    def _should_log(self, trainer, batch_idx):
        if not self.enabled:
            return False
        if trainer.sanity_checking and not self.include_sanity:
            return False
        if self._logged_batches >= self.max_batches:
            return False
        if batch_idx >= self.max_batches:
            return False
        if not trainer.sanity_checking:
            epoch = trainer.current_epoch + 1
            if epoch % self.every_n_epochs != 0:
                return False
        return True

    def on_validation_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
        dataloader_idx=0,
    ):
        if not self._should_log(trainer, batch_idx):
            return
        if not isinstance(outputs, dict):
            return
        required = {
            "pixels",
            "patch_features",
            "assignment",
            "slot_recon_masks",
            "active_gate_prob",
            "slot_emb",
            "slot_recon",
            "pred_next_recon_vis",
            "pred_delta_vis",
            "pred_next_masks_vis",
            "target_next_patches_vis",
            "target_delta_vis",
            "pos_only_recon_vis",
            "slot_shuffle_recon_vis",
        }
        missing = sorted(k for k in required if k not in outputs)
        if missing:
            print(f"[eval-viz] missing outputs, skipping visualization: {missing}", flush=True)
            return

        self.save_dir.mkdir(parents=True, exist_ok=True)
        log_step = self.wandb_step if self.wandb_step is not None else trainer.global_step
        epoch_label = "sanity" if trainer.sanity_checking else f"epoch_{trainer.current_epoch + 1}"
        step_label = f"step_{log_step}"
        prefix = f"{epoch_label}_{step_label}_batch_{batch_idx}"
        image_paths = []
        try:
            max_samples = min(self.max_samples, outputs["pixels"].size(0))
            for sample_idx in range(max_samples):
                image_paths.extend(
                    self._save_sample_panels(outputs, sample_idx, f"{prefix}_sample_{sample_idx}")
                )
        except Exception as exc:
            print(f"[eval-viz] failed to create visualization: {exc}", flush=True)
            return

        if self.log_to_wandb and trainer.logger is not None and image_paths:
            try:
                import wandb

                trainer.logger.experiment.log(
                    {
                        f"eval_viz/{path.stem}": wandb.Image(str(path))
                        for path in image_paths
                    },
                    step=log_step,
                )
            except Exception as exc:
                print(f"[eval-viz] failed to upload W&B images: {exc}", flush=True)

        print(
            f"[eval-viz] saved {len(image_paths)} panels to {self.save_dir} "
            f"at global_step={log_step}",
            flush=True,
        )
        self._logged_batches += 1

    def _save_sample_panels(self, output, sample_idx, prefix):
        paths = []
        paths.append(self._save_slot_identity_panel(output, sample_idx, prefix))
        paths.append(self._save_prediction_panel(output, sample_idx, prefix))
        paths.append(self._save_shortcut_panel(output, sample_idx, prefix))
        return [path for path in paths if path is not None]

    def _indices(self, output):
        t = output["pixels"].size(1)
        ctx_len = int(self.cfg.wm.history_size)
        n_preds = int(self.cfg.wm.num_preds)
        cur_idx = min(max(ctx_len - 1, 0), t - 1)
        next_idx = min(cur_idx + max(n_preds, 1), t - 1)
        goal_idx = t - 1
        pred_idx = min(max(ctx_len - 1, 0), output["pred_next_recon_vis"].size(1) - 1)
        return cur_idx, next_idx, goal_idx, pred_idx

    def _save_slot_identity_panel(self, output, sample_idx, prefix):
        cur_idx, next_idx, goal_idx, pred_idx = self._indices(output)
        pixels = output["pixels"][sample_idx]
        assignment = output["assignment"][sample_idx]
        decoder = output["slot_recon_masks"][sample_idx]
        pred_masks = output["pred_next_masks_vis"][sample_idx]
        gate_prob = output["active_gate_prob"][sample_idx].detach().float().cpu()
        slots = output["slot_emb"][sample_idx, cur_idx].detach()

        num_slots = assignment.size(-1)
        num_object_slots = int(self.cfg.wm.num_object_slots)
        grid = _patch_grid_size(assignment.size(-2))
        colors = plt.cm.tab10(np.linspace(0, 1, max(num_slots, 10)))
        rows = num_slots + 2
        cols = 6
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.0), squeeze=False)
        _imshow(axes[0, 0], _image_from_batch(pixels[cur_idx]), "current RGB")
        _imshow(axes[0, 1], _image_from_batch(pixels[next_idx]), "next RGB")
        _imshow(axes[0, 2], _image_from_batch(pixels[goal_idx]), "goal RGB")

        ax = axes[0, 3]
        for k in range(num_object_slots):
            ax.plot(gate_prob[:, k].numpy(), marker="o", label=f"slot{k}", color=colors[k])
        ax.set_ylim(0.0, 1.0)
        ax.set_title("gate prob over time", fontsize=8)
        ax.tick_params(labelsize=7)
        if num_object_slots <= 6:
            ax.legend(fontsize=6, loc="lower right")

        ax = axes[0, 4]
        ax.imshow(_image_from_batch(pixels[goal_idx]))
        centers = _slot_centers(decoder, int(self.cfg.img_size))
        for k in range(num_slots):
            style = "-" if k < num_object_slots else "--"
            ax.plot(centers[:, k, 0], centers[:, k, 1], style, color=colors[k], marker="o", ms=3)
            ax.text(centers[-1, k, 0], centers[-1, k, 1], str(k), color=colors[k], fontsize=8)
        ax.set_title("decoder center trajectory", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

        cos = _slot_cosine_matrix(slots)
        im = axes[0, 5].imshow(cos, cmap="coolwarm", vmin=-1, vmax=1)
        axes[0, 5].set_title("slot cosine current", fontsize=8)
        axes[0, 5].set_xticks(range(num_slots))
        axes[0, 5].set_yticks(range(num_slots))
        axes[0, 5].tick_params(labelsize=6)
        fig.colorbar(im, ax=axes[0, 5], fraction=0.046, pad=0.04)

        for k in range(num_slots):
            label = f"slot{k}" if k < num_object_slots else f"reg{k - num_object_slots}"
            _imshow(axes[k + 1, 0], _patch_map(assignment[cur_idx, :, k], grid), f"{label} assign cur", "viridis", 0, 1)
            _imshow(axes[k + 1, 1], _patch_map(assignment[goal_idx, :, k], grid), f"{label} assign goal", "viridis", 0, 1)
            _imshow(axes[k + 1, 2], _patch_map(decoder[cur_idx, :, k], grid), f"{label} dec cur", "magma", 0, 1)
            _imshow(axes[k + 1, 3], _patch_map(pred_masks[pred_idx, :, k], grid), f"{label} pred dec next", "magma", 0, 1)
            axes[k + 1, 4].bar([0], [float(gate_prob[cur_idx, k].item())] if k < num_object_slots else [1.0], color=colors[k])
            axes[k + 1, 4].set_ylim(0, 1)
            axes[k + 1, 4].set_title(f"{label} gate", fontsize=8)
            axes[k + 1, 4].set_xticks([])
            axes[k + 1, 5].axis("off")

        _imshow(axes[-1, 0], _patch_map(assignment[cur_idx].argmax(dim=-1), grid), "assign argmax cur", "tab20")
        _imshow(axes[-1, 1], _patch_map(_slot_entropy(assignment[cur_idx]), grid), "assign entropy cur", "inferno")
        _imshow(axes[-1, 2], _patch_map(decoder[cur_idx].argmax(dim=-1), grid), "decoder argmax cur", "tab20")
        _imshow(axes[-1, 3], _patch_map(_slot_entropy(decoder[cur_idx]), grid), "decoder entropy cur", "inferno")
        _imshow(axes[-1, 4], _patch_map(pred_masks[pred_idx].argmax(dim=-1), grid), "pred mask argmax", "tab20")
        _imshow(axes[-1, 5], _patch_map(_slot_entropy(pred_masks[pred_idx]), grid), "pred mask entropy", "inferno")

        fig.suptitle(f"Slot identity diagnostics: {prefix}", fontsize=11)
        fig.tight_layout()
        path = self.save_dir / f"{prefix}_slot_identity.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return path

    def _save_prediction_panel(self, output, sample_idx, prefix):
        cur_idx, next_idx, goal_idx, pred_idx = self._indices(output)
        pixels = output["pixels"][sample_idx]
        patches = output["patch_features"][sample_idx]
        pred_next = output["pred_next_recon_vis"][sample_idx, pred_idx]
        pred_delta = output["pred_delta_vis"][sample_idx, pred_idx]
        target_next = output["target_next_patches_vis"][sample_idx, pred_idx]
        target_delta = output["target_delta_vis"][sample_idx, pred_idx]
        current_patch = patches[cur_idx]
        grid = _patch_grid_size(pred_next.size(-2))
        next_err = (pred_next.float() - target_next.float()).pow(2).mean(dim=-1)
        delta_err = (pred_delta.float() - target_delta.float()).pow(2).mean(dim=-1)
        focal_weight = _patch_focal_weight_map(
            pred_next[None],
            target_next[None],
            current=current_patch[None],
            cfg=self.cfg.loss.patch_focal,
        )[0]

        fig, axes = plt.subplots(2, 6, figsize=(15, 5.6), squeeze=False)
        _imshow(axes[0, 0], _image_from_batch(pixels[cur_idx]), "current RGB")
        _imshow(axes[0, 1], _image_from_batch(pixels[next_idx]), "next RGB")
        _imshow(axes[0, 2], _image_from_batch(pixels[goal_idx]), "goal RGB")
        _imshow(axes[0, 3], _feature_pca_map(target_next, grid), "target next feature PCA")
        _imshow(axes[0, 4], _feature_pca_map(pred_next, grid), "pred next feature PCA")
        _imshow(axes[0, 5], _patch_map(next_err, grid), "next pred error", "inferno")

        _imshow(axes[1, 0], _patch_map(target_delta.float().pow(2).mean(dim=-1), grid), "target delta norm", "viridis")
        _imshow(axes[1, 1], _patch_map(pred_delta.float().pow(2).mean(dim=-1), grid), "pred delta norm", "viridis")
        _imshow(axes[1, 2], _patch_map(delta_err, grid), "delta error", "inferno")
        _imshow(axes[1, 3], _patch_map(focal_weight, grid), "focal weight", "magma")
        _imshow(axes[1, 4], _feature_pca_map(output["slot_recon"][sample_idx, cur_idx], grid), "current recon PCA")
        _imshow(axes[1, 5], _patch_map((output["slot_recon"][sample_idx, cur_idx].float() - patches[cur_idx].float()).pow(2).mean(dim=-1), grid), "current recon error", "inferno")

        fig.suptitle(f"Prediction and dynamics diagnostics: {prefix}", fontsize=11)
        fig.tight_layout()
        path = self.save_dir / f"{prefix}_prediction.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return path

    def _save_shortcut_panel(self, output, sample_idx, prefix):
        cur_idx, _, _, _ = self._indices(output)
        patches = output["patch_features"][sample_idx]
        normal = output["slot_recon"][sample_idx, cur_idx]
        pos_only = output["pos_only_recon_vis"][sample_idx, cur_idx]
        shuffled = output["slot_shuffle_recon_vis"][sample_idx, cur_idx]
        target = patches[cur_idx]
        grid = _patch_grid_size(target.size(-2))
        normal_err = (normal.float() - target.float()).pow(2).mean(dim=-1)
        pos_err = (pos_only.float() - target.float()).pow(2).mean(dim=-1)
        shuffle_err = (shuffled.float() - target.float()).pow(2).mean(dim=-1)

        fig, axes = plt.subplots(2, 5, figsize=(12.5, 5.5), squeeze=False)
        _imshow(axes[0, 0], _feature_pca_map(target, grid), "target patch PCA")
        _imshow(axes[0, 1], _feature_pca_map(normal, grid), "normal recon PCA")
        _imshow(axes[0, 2], _feature_pca_map(pos_only, grid), "pos-only recon PCA")
        _imshow(axes[0, 3], _feature_pca_map(shuffled, grid), "slot-shuffle recon PCA")
        _imshow(axes[0, 4], _patch_map((pos_only.float() - normal.float()).pow(2).mean(dim=-1), grid), "pos-only vs normal", "inferno")

        _imshow(axes[1, 0], _patch_map(normal_err, grid), "normal error", "inferno")
        _imshow(axes[1, 1], _patch_map(pos_err, grid), "pos-only error", "inferno")
        _imshow(axes[1, 2], _patch_map((pos_err - normal_err).clamp_min(0), grid), "pos error increase", "magma")
        _imshow(axes[1, 3], _patch_map(shuffle_err, grid), "slot-shuffle error", "inferno")
        _imshow(axes[1, 4], _patch_map((shuffle_err - normal_err).clamp_min(0), grid), "shuffle error increase", "magma")

        fig.suptitle(f"Decoder anti-shortcut diagnostics: {prefix}", fontsize=11)
        fig.tight_layout()
        path = self.save_dir / f"{prefix}_decoder_shortcut.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return path


class NonfiniteSkippingModule(spt.Module):
    """Skip backward/optimizer step when forward flags a non-finite loss."""

    def training_step(self, batch, batch_idx):
        if type(batch) is not dict:
            msg = f"batch is expected to be a dict! Not as {type(batch)}"
            logging.warning(msg)
            raise ValueError(msg)
        batch["batch_idx"] = batch_idx
        state = self(batch, stage="fit")

        skip_update = state.get("skip_optimizer_step_metric")
        if torch.is_tensor(skip_update) and bool(skip_update.detach().bool().item()):
            step = getattr(self, "global_step", "unknown")
            first_idx = state.get("first_nonfinite_loss_index_metric")
            first_idx_value = int(first_idx.detach().cpu().item()) if torch.is_tensor(first_idx) else -1
            print(
                f"[skip-update] global_step={step} batch_idx={batch_idx} "
                f"first_nonfinite_loss_index={first_idx_value}",
                flush=True,
            )
            optimizers = self.optimizers()
            if not isinstance(optimizers, pl.pytorch.core.optimizer._MockOptimizer):
                if not isinstance(optimizers, (list, tuple)):
                    optimizers = [optimizers]
                for opt in optimizers:
                    opt.zero_grad(set_to_none=True)
            return state

        optimizers = self.optimizers()
        if isinstance(optimizers, pl.pytorch.core.optimizer._MockOptimizer):
            return state
        elif not isinstance(optimizers, (list, tuple)):
            optimizers = [optimizers]

        schedulers = self.lr_schedulers()
        if schedulers is None:
            schedulers = []
        elif not isinstance(schedulers, (list, tuple)):
            schedulers = [schedulers]

        if len(optimizers) > 1 and (len(optimizers) != len(schedulers)):
            raise ValueError(
                "When using more than one optimizer,"
                " we need as many schedulers as optimizers!"
                "if you don't want to use one, either use a "
                "ConstantLR, or return None"
            )
        elif len(optimizers) == 1 and len(schedulers) == 0:
            schedulers = [None]

        self.manual_backward(state["loss"])
        self.after_manual_backward()

        zero_grad_opts = []
        for idx, opt in enumerate(optimizers):
            name = self._optimizer_index_to_name[idx]
            if (batch_idx + 1) % self._optimizer_frequencies[name] != 0:
                continue

            clip_val = self._optimizer_gradient_clip_val[name]
            clip_algo = self._optimizer_gradient_clip_algorithm[name]
            if clip_val is not None:
                self.clip_gradients(
                    opt,
                    gradient_clip_val=clip_val,
                    gradient_clip_algorithm=clip_algo,
                )

            if not isinstance(opt, LightningOptimizer):
                msg = (
                    "We received an optimizer that is not wrapped"
                    "by lightning, make sure you define all your optimizers"
                    f"in the configure_optimizers method! {opt}"
                )
                logging.error(msg)
                raise ValueError(msg)
            opt.step()
            zero_grad_opts.append(opt)
            if schedulers[idx] is not None:
                schedulers[idx].step()

        for opt in zero_grad_opts:
            opt.zero_grad(set_to_none=True)
        return state


def _monitor_nonfinite_losses(pl_module, output, loss_names, stage, cfg):
    monitor_cfg = cfg.get("nonfinite_monitor", {})
    if not monitor_cfg.get("enabled", True):
        return

    bad_names = []
    first_bad_index = -1
    device = output["loss"].device
    for index, name in enumerate(loss_names):
        value = output.get(name)
        if not torch.is_tensor(value):
            continue
        detached = value.detach()
        bad = (~torch.isfinite(detached)).float().amax()
        output[f"nonfinite_{name}_metric"] = bad
        output[f"{name}_absmax_metric"] = torch.nan_to_num(
            detached.float().abs(),
            nan=0.0,
            posinf=1e8,
            neginf=1e8,
        ).amax()
        if bool(bad.item()):
            bad_names.append(name)
            if first_bad_index < 0:
                first_bad_index = index

    output["first_nonfinite_loss_index_metric"] = torch.as_tensor(
        float(first_bad_index),
        device=device,
    )
    output["nonfinite_any_loss_metric"] = torch.as_tensor(
        float(first_bad_index >= 0),
        device=device,
    )
    output["skip_optimizer_step_metric"] = torch.as_tensor(
        float(
            stage == "fit"
            and first_bad_index >= 0
            and monitor_cfg.get("skip_update", True)
        ),
        device=device,
    )
    if first_bad_index < 0:
        return

    step = getattr(pl_module, "global_step", "unknown")
    message = (
        f"[nonfinite-loss] stage={stage} global_step={step} "
        f"first={loss_names[first_bad_index]} bad_losses={','.join(bad_names)}"
    )
    print(message, flush=True)

    monitor_dict = {
        f"{stage}/{k}": v.detach()
        for k, v in output.items()
        if torch.is_tensor(v) and ("loss" in k or k.endswith("_metric"))
    }
    pl_module.log_dict(monitor_dict, on_step=True, sync_dist=True)

    if monitor_cfg.get("fail_fast", False):
        raise FloatingPointError(message)


def lejepa_forward(self, batch, stage, cfg):
    """encode observations, predict next states, compute losses."""

    ctx_len = cfg.wm.history_size
    n_preds = cfg.wm.num_preds
    lambd = cfg.loss.sigreg.weight

    # Replace NaN values with 0 (occurs at sequence boundaries)
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    output = self.model.encode(batch)

    emb = output["emb"]  # (B, T, D)
    act_emb = output["act_emb"]

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, : ctx_len]

    tgt_emb = emb[:, n_preds:] # label
    pred_emb = self.model.predict(ctx_emb, ctx_act) # pred

    # LeWM loss
    output["pred_loss"] = (pred_emb - tgt_emb).pow(2).mean()
    output["sigreg_loss"]= self.sigreg(emb.transpose(0, 1))
    output["loss"] = output["pred_loss"] + lambd * output["sigreg_loss"]  

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    return output


def wtlejepa_forward(self, batch, stage, cfg):
    """Encode observations as world tokens and predict next token states."""

    ctx_len = cfg.wm.history_size
    n_preds = cfg.wm.num_preds
    sigreg_weight = cfg.loss.sigreg.weight
    entity_weight = cfg.loss.entity.weight
    balance_weight = cfg.loss.balance.weight

    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    output = self.model.encode(batch)
    emb = output["emb"]  # (B, T, M, D)
    act_emb = output["act_emb"]

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, :ctx_len]
    tgt_emb = emb[:, n_preds:]
    pred_emb = self.model.predict(ctx_emb, ctx_act)

    pred_global = pred_emb[:, :, 0]
    tgt_global = tgt_emb[:, :, 0]
    pred_entity = pred_emb[:, :, 1:]
    tgt_entity = tgt_emb[:, :, 1:]

    output["global_pred_loss"] = (pred_global - tgt_global).pow(2).mean()
    output["entity_pred_loss"] = entity_set_chamfer(pred_entity, tgt_entity).mean()
    output["sigreg_loss"] = self.sigreg(rearrange(emb, "b t m d -> t (b m) d"))

    assignment = output["assignment"]
    occupancy = assignment.mean(dim=(0, 1, 2))
    target = torch.full_like(occupancy, 1.0 / occupancy.numel())
    output["balance_loss"] = (occupancy - target).pow(2).sum()

    output["loss"] = (
        output["global_pred_loss"]
        + entity_weight * output["entity_pred_loss"]
        + sigreg_weight * output["sigreg_loss"]
        + balance_weight * output["balance_loss"]
    )

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    return output


def protected_wtlejepa_v2_forward(self, batch, stage, cfg):
    """Train the WT-LeWM v2 slot branch while keeping public LeWM global frozen."""

    ctx_len = cfg.wm.history_size
    n_preds = cfg.wm.num_preds
    feat_weight = cfg.loss.slot_feature.weight
    alive_weight = cfg.loss.alive.weight
    alive_eps = cfg.loss.alive.epsilon
    slot_dyn_weight = cfg.loss.slot_dyn.weight

    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    output = self.model.encode(batch)
    slots = output["slot_emb"]
    act_emb = output["act_emb"]
    teacher_patches = output["teacher_patches"].detach()

    output["slot_feat_loss"] = (output["slot_recon"] - teacher_patches).pow(2).mean()

    assignment = output["assignment"]
    occupancy = assignment.mean(dim=(0, 1, 2))
    output["alive_loss"] = F.relu(alive_eps - occupancy).pow(2).sum()

    # Diagnostics that catch the v1 high-entropy soft-assignment failure mode.
    assignment_safe = assignment.clamp_min(1e-8)
    entropy = -(assignment_safe * assignment_safe.log()).sum(dim=-1)
    output["assignment_entropy_metric"] = entropy.mean()
    output["assignment_pmax_metric"] = assignment.max(dim=-1).values.mean()
    output["dead_slot_metric"] = (occupancy < alive_eps).float().mean()
    num_object_slots = self.model.num_object_slots
    output["object_slot_mass_metric"] = assignment[..., :num_object_slots].sum(dim=-1).mean()
    output["register_slot_mass_metric"] = assignment[..., num_object_slots:].sum(dim=-1).mean()

    decoder_masks = output["slot_recon_masks"]
    decoder_masks_safe = decoder_masks.clamp_min(1e-8)
    decoder_entropy = -(decoder_masks_safe * decoder_masks_safe.log()).sum(dim=-1)
    output["decoder_mask_entropy_metric"] = decoder_entropy.mean()
    output["decoder_mask_pmax_metric"] = decoder_masks.max(dim=-1).values.mean()

    with torch.no_grad():
        zero_slots = torch.zeros_like(slots)
        pos_only_recon, _ = self.model.slot_decoder(zero_slots)
        if slots.size(0) > 1:
            shuffled_slots = torch.roll(slots.detach(), shifts=1, dims=0)
        else:
            shuffled_slots = slots.detach()
        shuffle_recon, _ = self.model.slot_decoder(shuffled_slots)
        normal_mse = output["slot_feat_loss"].detach()
        pos_only_mse = (pos_only_recon - teacher_patches).pow(2).mean()
        shuffle_mse = (shuffle_recon - teacher_patches).pow(2).mean()
        output["normal_recon_mse_metric"] = normal_mse
        output["pos_only_recon_mse_metric"] = pos_only_mse
        output["slot_shuffle_recon_mse_metric"] = shuffle_mse
        output["pos_only_recon_delta_metric"] = pos_only_mse - normal_mse
        output["slot_shuffle_recon_delta_metric"] = shuffle_mse - normal_mse

    if slot_dyn_weight > 0:
        ctx_slots = slots[:, :ctx_len]
        ctx_act = act_emb[:, :ctx_len]
        tgt_slots = slots[:, n_preds:].detach()
        pred_slots = self.model.predict_slots(ctx_slots, ctx_act)
        output["slot_dyn_loss"] = (pred_slots - tgt_slots).pow(2).mean()
    else:
        output["slot_dyn_loss"] = slots.new_zeros(())

    output["loss"] = (
        feat_weight * output["slot_feat_loss"]
        + alive_weight * output["alive_loss"]
        + slot_dyn_weight * output["slot_dyn_loss"]
    )

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    metrics_dict = {
        f"{stage}/{k}": v.detach()
        for k, v in output.items()
        if k.endswith("_metric")
    }
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    self.log_dict(metrics_dict, on_step=True, sync_dist=True)
    return output


def _patch_focal_loss(pred, target, current=None, cfg=None):
    cfg = cfg or {}
    err = (pred.float() - target.float()).pow(2).mean(dim=-1)
    huber = F.smooth_l1_loss(pred.float(), target.float(), reduction="none").mean(dim=-1)
    weight = torch.ones_like(err)

    eps = 1e-6
    if current is not None:
        change = (target.float() - current.float()).pow(2).mean(dim=-1).detach()
        change = change / change.mean(dim=-1, keepdim=True).clamp_min(eps)
        weight = weight * (1.0 + float(cfg.get("alpha_chg", 2.0)) * change.pow(float(cfg.get("gamma_chg", 1.0))))

    hard = err.detach() / err.detach().mean(dim=-1, keepdim=True).clamp_min(eps)
    weight = weight * (1.0 + float(cfg.get("alpha_hard", 1.0)) * hard.pow(float(cfg.get("gamma_hard", 1.0))))

    rarity = (target.float() - target.float().mean(dim=-2, keepdim=True)).pow(2).mean(dim=-1).detach()
    rarity = rarity / rarity.mean(dim=-1, keepdim=True).clamp_min(eps)
    weight = weight * (1.0 + float(cfg.get("alpha_rarity", 1.0)) * rarity.pow(float(cfg.get("gamma_rarity", 1.0))))

    weight = weight.clamp(1.0, float(cfg.get("w_max", 5.0))).detach()
    loss = (weight * huber).sum(dim=-1) / weight.sum(dim=-1).clamp_min(eps)
    return loss.mean(), err.mean(), weight.mean()


def _masked_slot_mse(pred, target, mask):
    err = (pred.float() - target.float()).pow(2).mean(dim=-1)
    return (err * mask.float()).sum() / mask.float().sum().clamp_min(1e-6)


def _slot_dup_loss(slots, gate, rho=0.5):
    object_slots = F.normalize(slots.float(), dim=-1)
    cos = torch.einsum("btkd,btld->btkl", object_slots, object_slots)
    K = cos.size(-1)
    eye = torch.eye(K, device=cos.device, dtype=torch.bool).view(1, 1, K, K)
    pair_gate = gate.float().unsqueeze(-1) * gate.float().unsqueeze(-2)
    dup = F.relu(cos - rho).pow(2).masked_fill(eye, 0.0) * pair_gate
    denom = pair_gate.masked_fill(eye, 0.0).sum().clamp_min(1.0)
    return dup.sum() / denom


def _slot_budget_range_loss(gate, k_min=2.0, k_max=4.0):
    active = gate.float().sum(dim=-1)
    below = F.relu(float(k_min) - active).pow(2)
    above = F.relu(active - float(k_max)).pow(2)
    return (below + above).mean()


def _sample_patch_sig_input(patches, num_patches=32):
    num_patches = int(num_patches)
    if num_patches > 0 and patches.size(-2) > num_patches:
        idx = torch.randperm(patches.size(-2), device=patches.device)[:num_patches]
        patches = patches.index_select(-2, idx)
    return rearrange(patches, "b t n d -> t (b n) d")


def _slot_sigreg_input(slots, gate=None, threshold=0.2, min_samples=32):
    if gate is None:
        return rearrange(slots, "b t k d -> t (b k) d")
    active = gate.detach().float() >= float(threshold)
    selected = slots[active]
    if selected.size(0) >= int(min_samples):
        return selected.unsqueeze(0)
    return rearrange(slots, "b t k d -> t (b k) d")


def _patch_stat_loss(pred, target, eps=1e-6):
    pred = pred.float()
    target = target.detach().float()
    pred_mu = pred.mean(dim=(0, 1, 2))
    tgt_mu = target.mean(dim=(0, 1, 2))
    pred_std = pred.std(dim=(0, 1, 2), unbiased=False)
    tgt_std = target.std(dim=(0, 1, 2), unbiased=False)
    return (pred_mu - tgt_mu).pow(2).mean() + (pred_std - tgt_std).pow(2).mean()


def _feature_health_metrics(prefix, x, threshold=1e-5):
    x = x.float()
    flat = rearrange(x, "b t n d -> (b t n) d")
    norms = torch.linalg.vector_norm(flat, dim=-1)
    var = flat.var(dim=0, unbiased=False)
    metrics = {
        f"{prefix}_norm_mean_metric": norms.mean(),
        f"{prefix}_norm_std_metric": norms.std(unbiased=False),
        f"{prefix}_variance_per_dim_mean_metric": var.mean(),
        f"{prefix}_variance_per_dim_min_metric": var.min(),
        f"{prefix}_absmax_metric": flat.abs().amax(),
        f"{prefix}_near_constant_metric": (var.mean() < float(threshold)).float(),
    }
    sample = flat
    if flat.size(0) > 256:
        idx = torch.randperm(flat.size(0), device=flat.device)[:256]
        sample = flat.index_select(0, idx)
    sample = F.normalize(sample, dim=-1)
    cos = sample @ sample.transpose(0, 1)
    eye = torch.eye(cos.size(0), device=cos.device, dtype=torch.bool)
    metrics[f"{prefix}_cosine_offdiag_mean_metric"] = cos.masked_fill(eye, 0.0).sum() / (
        cos.numel() - cos.size(0)
    )
    return metrics


def _slot_identity_metrics(pred_slots, target_slots, gate=None):
    pred = pred_slots.float()
    target = target_slots.detach().float()
    K = pred.size(-2)
    pred_flat = pred.reshape(-1, K, pred.size(-1))
    target_flat = target.reshape(-1, K, target.size(-1))
    dist = torch.cdist(pred_flat, target_flat, p=2).square()
    same = dist.diagonal(dim1=-2, dim2=-1)
    if gate is not None:
        weight = gate.detach().float().reshape(-1, K)
        same_dist = (same * weight).sum() / weight.sum().clamp_min(1e-6)
    else:
        same_dist = same.mean()

    if K <= 7:
        rows = torch.arange(K, device=dist.device)
        perm_costs = []
        for perm in permutations(range(K)):
            cols = torch.as_tensor(perm, device=dist.device)
            perm_costs.append(dist[..., rows, cols].mean(dim=-1))
        perm_costs = torch.stack(perm_costs, dim=-1)
        hungarian = perm_costs.min(dim=-1).values.mean()
    else:
        hungarian = dist.min(dim=-1).values.mean()
    return same_dist, hungarian, same_dist / hungarian.clamp_min(1e-6)


def _slot_switch_rate(slots):
    if slots.size(1) < 2:
        return torch.zeros((), device=slots.device)
    K = slots.size(-2)
    prev = slots[:, :-1].float().reshape(-1, K, slots.size(-1))
    nxt = slots[:, 1:].float().reshape(-1, K, slots.size(-1))
    dist = torch.cdist(prev, nxt, p=2).square()
    best = dist.argmin(dim=-1)
    expected = torch.arange(K, device=slots.device)
    return (best != expected).float().mean()


def _active_slot_cosine_metrics(slots, gate):
    object_slots = F.normalize(slots.float(), dim=-1)
    cos = torch.einsum("btkd,btld->btkl", object_slots, object_slots)
    K = cos.size(-1)
    eye = torch.eye(K, device=cos.device, dtype=torch.bool).view(1, 1, K, K)
    pair_gate = gate.float().unsqueeze(-1) * gate.float().unsqueeze(-2)
    valid = pair_gate.masked_fill(eye, 0.0)
    offdiag = cos.masked_fill(eye, 0.0)
    denom = valid.sum().clamp_min(1.0)
    return {
        "active_slot_cosine_offdiag_mean_metric": (offdiag * valid).sum() / denom,
        "active_slot_cosine_offdiag_max_metric": offdiag.masked_fill(valid <= 0, -1.0).amax(),
    }


def joint_adaptive_wtlejepa_v21_forward(self, batch, stage, cfg):
    """Joint trainable WT-LeWM v2.1 objective."""

    ctx_len = cfg.wm.history_size
    n_preds = cfg.wm.num_preds

    weights = cfg.loss
    focal_cfg = cfg.loss.patch_focal

    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    output = self.model.encode(batch)
    emb = output["emb"]
    patches = output["patch_features"]
    gates = output["active_gate"]
    gate_prob = output["active_gate_prob"]
    act_emb = output["act_emb"]

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, :ctx_len]
    tgt_emb = emb[:, n_preds:].detach()
    pred_emb = self.model.predict(ctx_emb, ctx_act)
    pred_gate_logits = self.model.predict_gate_logits(pred_emb)
    pred_gate = torch.sigmoid(pred_gate_logits).clamp(0.02, 0.98)

    pred_global = pred_emb[:, :, 0]
    tgt_global = tgt_emb[:, :, 0]
    pred_slots = pred_emb[:, :, 1:]
    tgt_slots = tgt_emb[:, :, 1:]
    tgt_object_gate = gate_prob[:, n_preds:].detach()

    output["global_next_loss"] = (pred_global - tgt_global).pow(2).mean()
    output["slot_next_loss"] = _masked_slot_mse(
        pred_slots[:, :, : self.model.num_object_slots],
        tgt_slots[:, :, : self.model.num_object_slots],
        tgt_object_gate,
    )
    output["slot_chamfer_loss"] = entity_set_chamfer(
        pred_slots[:, :, : self.model.num_object_slots],
        tgt_slots[:, :, : self.model.num_object_slots],
    ).mean()

    current_recon = output["slot_recon"]
    patch_current_loss, patch_current_mse, patch_current_weight = _patch_focal_loss(
        current_recon,
        patches.detach(),
        cfg=focal_cfg,
    )
    output["patch_current_loss"] = patch_current_loss
    output["patch_current_mse_metric"] = patch_current_mse.detach()
    output["patch_current_weight_metric"] = patch_current_weight.detach()

    pred_next_recon, pred_delta, pred_masks = self.model.decode_tokens(pred_emb, pred_gate)
    target_next_patches = patches[:, n_preds:].detach()
    current_for_delta = patches[:, :ctx_len].detach()
    patch_next_loss, patch_next_mse, patch_next_weight = _patch_focal_loss(
        pred_next_recon,
        target_next_patches,
        current=current_for_delta,
        cfg=focal_cfg,
    )
    output["patch_next_loss"] = patch_next_loss
    output["patch_next_mse_metric"] = patch_next_mse.detach()
    output["patch_next_weight_metric"] = patch_next_weight.detach()

    target_delta = target_next_patches - current_for_delta
    delta_patch_loss, delta_patch_mse, _ = _patch_focal_loss(
        pred_delta.detach(),
        target_delta,
        cfg=focal_cfg,
    )
    output["delta_patch_loss"] = delta_patch_loss
    output["delta_patch_mse_metric"] = delta_patch_mse.detach()

    output["gate_next_loss"] = F.binary_cross_entropy_with_logits(
        pred_gate_logits.float(),
        tgt_object_gate.float(),
    )
    output["active_count_loss"] = gate_prob.sum(dim=-1).mean()
    output["slot_dup_loss"] = _slot_dup_loss(
        output["object_slot_emb"],
        gate_prob,
        rho=float(cfg.loss.adaptive.get("dup_cos_rho", 0.5)),
    )

    output["sig_global_loss"] = self.sigreg(output["global_emb"].transpose(0, 1))
    output["sig_slot_loss"] = self.sigreg(
        rearrange(output["object_slot_emb"], "b t k d -> t (b k) d")
    )
    output["sig_joint_loss"] = self.sigreg(rearrange(emb, "b t m d -> t (b m) d"))

    assignment = output["assignment"]
    assignment_safe = assignment.clamp_min(1e-8)
    entropy = -(assignment_safe * assignment_safe.log()).sum(dim=-1)
    output["assignment_entropy_metric"] = entropy.mean()
    output["assignment_pmax_metric"] = assignment.max(dim=-1).values.mean()
    decoder_masks = output.get("slot_recon_masks")
    if decoder_masks is not None:
        decoder_safe = decoder_masks.clamp_min(1e-8)
        decoder_entropy = -(decoder_safe * decoder_safe.log()).sum(dim=-1)
        output["decoder_mask_entropy_metric"] = decoder_entropy.mean()
        output["decoder_mask_pmax_metric"] = decoder_masks.max(dim=-1).values.mean()
        output["decoder_mask_absmax_metric"] = decoder_masks.detach().float().abs().amax()
        output["nonfinite_decoder_mask_metric"] = (~torch.isfinite(decoder_masks.detach())).float().mean()
    else:
        output["decoder_mask_entropy_metric"] = zero_metric
        output["decoder_mask_pmax_metric"] = zero_metric
        output["decoder_mask_absmax_metric"] = zero_metric
        output["nonfinite_decoder_mask_metric"] = zero_metric
    output["active_slot_count_mean_metric"] = gate_prob.sum(dim=-1).mean()
    output["active_slot_count_std_metric"] = gate_prob.sum(dim=-1).std()
    output["gate_entropy_metric"] = -(
        gate_prob * gate_prob.clamp_min(1e-8).log()
        + (1 - gate_prob) * (1 - gate_prob).clamp_min(1e-8).log()
    ).mean()
    output["current_step_metric"] = torch.as_tensor(
        float(self.global_step),
        device=emb.device,
    )
    output["emb_absmax_metric"] = emb.detach().float().abs().amax()
    output["pred_emb_absmax_metric"] = pred_emb.detach().float().abs().amax()
    output["patch_feature_absmax_metric"] = patches.detach().float().abs().amax()
    output["slot_absmax_metric"] = output["slot_emb"].detach().float().abs().amax()
    output["gate_logits_absmax_metric"] = output["active_gate_logits"].detach().float().abs().amax()
    output["gate_prob_absmax_metric"] = gate_prob.detach().float().abs().amax()
    output["assignment_absmax_metric"] = assignment.detach().float().abs().amax()
    output["nonfinite_emb_metric"] = (~torch.isfinite(emb.detach())).float().mean()
    output["nonfinite_pred_emb_metric"] = (~torch.isfinite(pred_emb.detach())).float().mean()
    output["nonfinite_slot_metric"] = (~torch.isfinite(output["slot_emb"].detach())).float().mean()
    output["nonfinite_gate_logits_metric"] = (
        ~torch.isfinite(output["active_gate_logits"].detach())
    ).float().mean()
    output["nonfinite_gate_prob_metric"] = (~torch.isfinite(gate_prob.detach())).float().mean()
    output["nonfinite_assignment_metric"] = (~torch.isfinite(assignment.detach())).float().mean()
    if current_recon is not None:
        output["nonfinite_recon_metric"] = (~torch.isfinite(current_recon.detach())).float().mean()
    else:
        output["nonfinite_recon_metric"] = zero_metric

    with torch.no_grad():
        zero_slots = torch.zeros_like(output["slot_emb"])
        zero_recon, _, _ = self.model.slot_decoder(output["global_emb"], zero_slots, gates)
        shuffled_slots = torch.roll(output["slot_emb"].detach(), shifts=1, dims=0)
        shuffle_recon, _, _ = self.model.slot_decoder(output["global_emb"], shuffled_slots, gates)
        normal_mse = (current_recon - patches.detach()).pow(2).mean()
        output["normal_recon_mse_metric"] = normal_mse
        output["pos_only_recon_mse_metric"] = (zero_recon - patches.detach()).pow(2).mean()
        output["slot_shuffle_recon_mse_metric"] = (shuffle_recon - patches.detach()).pow(2).mean()
        output["pos_only_recon_delta_metric"] = output["pos_only_recon_mse_metric"] - normal_mse
        output["slot_shuffle_recon_delta_metric"] = output["slot_shuffle_recon_mse_metric"] - normal_mse

    output["loss"] = (
        float(weights.global_next.weight) * output["global_next_loss"]
        + float(weights.slot_next.weight) * output["slot_next_loss"]
        + float(weights.slot_chamfer.weight) * output["slot_chamfer_loss"]
        + float(weights.patch_current.weight) * output["patch_current_loss"]
        + float(weights.patch_next.weight) * output["patch_next_loss"]
        + float(weights.delta_patch.weight) * output["delta_patch_loss"]
        + float(weights.adaptive.count_weight) * output["active_count_loss"]
        + float(weights.adaptive.dup_weight) * output["slot_dup_loss"]
        + float(weights.adaptive.gate_next_weight) * output["gate_next_loss"]
        + float(weights.sigreg.global_weight) * output["sig_global_loss"]
        + float(weights.sigreg.slot_weight) * output["sig_slot_loss"]
        + float(weights.sigreg.joint_weight) * output["sig_joint_loss"]
    )
    debug_nan_step = cfg.get("debug_force_nan_step")
    if debug_nan_step is not None and stage == "fit" and int(self.global_step) == int(debug_nan_step):
        output["patch_next_loss"] = output["patch_next_loss"] * torch.nan
        output["loss"] = output["loss"] + output["patch_next_loss"]
    loss_names = [
        "global_next_loss",
        "slot_next_loss",
        "slot_chamfer_loss",
        "patch_current_loss",
        "patch_next_loss",
        "delta_patch_loss",
        "active_count_loss",
        "slot_dup_loss",
        "gate_next_loss",
        "sig_global_loss",
        "sig_slot_loss",
        "sig_joint_loss",
        "loss",
    ]
    _monitor_nonfinite_losses(self, output, loss_names, stage, cfg)
    output["loss"] = torch.nan_to_num(output["loss"], nan=0.0, posinf=1e4, neginf=1e4)

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    metrics_dict = {
        f"{stage}/{k}": v.detach()
        for k, v in output.items()
        if k.endswith("_metric")
    }
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    self.log_dict(metrics_dict, on_step=True, sync_dist=True)
    return output


def joint_concept_wtlejepa_v22_forward(self, batch, stage, cfg):
    """WT-LeWM v2.2: concept-consistent slots with simplified structured losses."""

    ctx_len = cfg.wm.history_size
    n_preds = cfg.wm.num_preds
    weights = cfg.loss
    focal_cfg = cfg.loss.patch_focal

    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    decode_current = not (
        stage == "fit" and float(weights.patch_current.get("weight", 0.0)) <= 0.0
    )
    if hasattr(self.model, "decode_current"):
        self.model.decode_current = decode_current

    output = self.model.encode(batch)
    emb = output["emb"]
    patches = output["patch_features"]
    gates = output["active_gate"]
    gate_prob = output["active_gate_prob"]
    act_emb = output["act_emb"]

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, :ctx_len]
    tgt_emb = emb[:, n_preds:].detach()
    pred_emb = self.model.predict(ctx_emb, ctx_act)
    pred_gate_logits = self.model.predict_gate_logits(pred_emb)
    pred_gate = self.model.predict_gate(pred_emb)

    pred_global = pred_emb[:, :, 0]
    tgt_global = tgt_emb[:, :, 0]
    pred_slots = pred_emb[:, :, 1:]
    tgt_slots = tgt_emb[:, :, 1:]
    tgt_object_gate = gate_prob[:, n_preds:].detach()

    output["global_next_loss"] = (pred_global - tgt_global).pow(2).mean()
    output["slot_next_loss"] = _masked_slot_mse(
        pred_slots[:, :, : self.model.num_object_slots],
        tgt_slots[:, :, : self.model.num_object_slots],
        tgt_object_gate,
    )
    output["slot_chamfer_loss_metric"] = entity_set_chamfer(
        pred_slots[:, :, : self.model.num_object_slots].detach(),
        tgt_slots[:, :, : self.model.num_object_slots],
    ).mean()
    same_dist, hungarian_dist, same_hungarian_ratio = _slot_identity_metrics(
        pred_slots[:, :, : self.model.num_object_slots],
        tgt_slots[:, :, : self.model.num_object_slots],
        tgt_object_gate,
    )
    output["same_slot_distance_metric"] = same_dist.detach()
    output["hungarian_slot_distance_metric"] = hungarian_dist.detach()
    output["same_hungarian_ratio_metric"] = same_hungarian_ratio.detach()
    output["slot_switch_rate_metric"] = _slot_switch_rate(
        output["object_slot_emb"].detach()
    )

    zero_metric = patches.new_zeros(())
    current_recon = output.get("slot_recon")
    patch_current_weight = float(weights.patch_current.get("weight", 0.0))
    if current_recon is not None:
        patch_current_loss, patch_current_mse, patch_current_focal_weight = _patch_focal_loss(
            current_recon if patch_current_weight > 0.0 else current_recon.detach(),
            patches.detach(),
            cfg=focal_cfg,
        )
        if patch_current_weight > 0.0:
            output["patch_current_loss"] = patch_current_loss
        output["patch_current_loss_metric"] = patch_current_loss.detach()
        output["patch_current_mse_metric"] = patch_current_mse.detach()
        output["patch_current_weight_metric"] = patch_current_focal_weight.detach()
    else:
        output["patch_current_loss_metric"] = zero_metric
        output["patch_current_mse_metric"] = zero_metric
        output["patch_current_weight_metric"] = zero_metric

    pred_next_recon, pred_delta, pred_masks = self.model.decode_tokens(pred_emb, pred_gate)
    target_next_patches = patches[:, n_preds:].detach()
    current_for_delta = patches[:, :ctx_len].detach()
    patch_next_loss, patch_next_mse, patch_next_weight = _patch_focal_loss(
        pred_next_recon,
        target_next_patches,
        current=current_for_delta,
        cfg=focal_cfg,
    )
    output["patch_next_loss"] = patch_next_loss
    output["patch_next_mse_metric"] = patch_next_mse.detach()
    output["patch_next_weight_metric"] = patch_next_weight.detach()

    target_delta = target_next_patches - current_for_delta
    delta_patch_loss, delta_patch_mse, _ = _patch_focal_loss(
        pred_delta,
        target_delta,
        cfg=focal_cfg,
    )
    if float(weights.delta_patch.get("weight", 0.0)) > 0.0:
        output["delta_patch_loss"] = delta_patch_loss
    output["delta_patch_loss_metric"] = delta_patch_loss.detach()
    output["delta_patch_mse_metric"] = delta_patch_mse.detach()

    output["gate_next_loss_metric"] = F.binary_cross_entropy_with_logits(
        pred_gate_logits.detach().float(),
        tgt_object_gate.float(),
    )
    output["active_count_metric"] = gate_prob.sum(dim=-1).mean()
    output["slot_dup_loss_metric"] = _slot_dup_loss(
        output["object_slot_emb"].detach(),
        gate_prob,
        rho=float(cfg.loss.adaptive.get("dup_cos_rho", 0.5)),
    )
    output.update(_active_slot_cosine_metrics(output["object_slot_emb"].detach(), gate_prob.detach()))

    slot_budget_cfg = cfg.loss.get("slot_budget", {})
    output["slot_budget_range_loss"] = _slot_budget_range_loss(
        gate_prob,
        k_min=float(slot_budget_cfg.get("k_min", 2)),
        k_max=float(slot_budget_cfg.get("k_max", self.model.num_object_slots)),
    )

    sigreg_cfg = cfg.loss.sigreg
    patch_sig_num = sigreg_cfg.get("patch_num_patches", 32)
    output["sig_global_loss"] = self.sigreg(output["global_emb"].transpose(0, 1))
    output["sig_slot_loss"] = self.sigreg(
        _slot_sigreg_input(
            output["object_slot_emb"],
            gate_prob,
            threshold=float(sigreg_cfg.get("slot_active_threshold", 0.2)),
            min_samples=int(sigreg_cfg.get("slot_min_active_samples", 32)),
        )
    )
    output["sig_patch_target_loss"] = self.sigreg(
        _sample_patch_sig_input(patches, num_patches=patch_sig_num)
    )
    patch_recon_sig_weight = float(sigreg_cfg.get("patch_recon_weight", 0.0))
    if stage != "fit" or patch_recon_sig_weight > 0.0:
        sig_patch_recon_input = pred_next_recon if patch_recon_sig_weight > 0.0 else pred_next_recon.detach()
        sig_patch_recon_loss = self.sigreg(
            _sample_patch_sig_input(sig_patch_recon_input, num_patches=patch_sig_num)
        )
        if patch_recon_sig_weight > 0.0:
            output["sig_patch_recon_loss"] = sig_patch_recon_loss
        output["sig_patch_recon_loss_metric"] = sig_patch_recon_loss.detach()
    if stage != "fit":
        output["sig_joint_loss_metric"] = self.sigreg(
            rearrange(emb.detach(), "b t m d -> t (b m) d")
        )
    patch_stat_weight = float(sigreg_cfg.get("patch_stat_weight", 0.0))
    patch_stat_loss = _patch_stat_loss(
        pred_next_recon if patch_stat_weight > 0.0 else pred_next_recon.detach(),
        target_next_patches,
    )
    if patch_stat_weight > 0.0:
        output["patch_stat_loss"] = patch_stat_loss
    output["patch_stat_loss_metric"] = patch_stat_loss.detach()

    assignment = output["assignment"]
    assignment_safe = assignment.clamp_min(1e-8)
    entropy = -(assignment_safe * assignment_safe.log()).sum(dim=-1)
    output["assignment_entropy_metric"] = entropy.mean()
    output["assignment_pmax_metric"] = assignment.max(dim=-1).values.mean()
    decoder_masks = output.get("slot_recon_masks")
    if decoder_masks is not None:
        decoder_safe = decoder_masks.clamp_min(1e-8)
        decoder_entropy = -(decoder_safe * decoder_safe.log()).sum(dim=-1)
        output["decoder_mask_entropy_metric"] = decoder_entropy.mean()
        output["decoder_mask_pmax_metric"] = decoder_masks.max(dim=-1).values.mean()
        output["decoder_mask_absmax_metric"] = decoder_masks.detach().float().abs().amax()
        output["nonfinite_decoder_mask_metric"] = (~torch.isfinite(decoder_masks.detach())).float().mean()
    else:
        output["decoder_mask_entropy_metric"] = zero_metric
        output["decoder_mask_pmax_metric"] = zero_metric
        output["decoder_mask_absmax_metric"] = zero_metric
        output["nonfinite_decoder_mask_metric"] = zero_metric
    output["active_slot_count_mean_metric"] = gate_prob.sum(dim=-1).mean()
    output["active_slot_count_std_metric"] = gate_prob.sum(dim=-1).std()
    output["gate_entropy_metric"] = -(
        gate_prob * gate_prob.clamp_min(1e-8).log()
        + (1 - gate_prob) * (1 - gate_prob).clamp_min(1e-8).log()
    ).mean()
    output["current_step_metric"] = torch.as_tensor(float(self.global_step), device=emb.device)
    output["emb_absmax_metric"] = emb.detach().float().abs().amax()
    output["pred_emb_absmax_metric"] = pred_emb.detach().float().abs().amax()
    output["patch_feature_absmax_metric"] = patches.detach().float().abs().amax()
    output["slot_absmax_metric"] = output["slot_emb"].detach().float().abs().amax()
    output["gate_logits_absmax_metric"] = output["active_gate_logits"].detach().float().abs().amax()
    output["gate_prob_absmax_metric"] = gate_prob.detach().float().abs().amax()
    output["assignment_absmax_metric"] = assignment.detach().float().abs().amax()
    output["nonfinite_emb_metric"] = (~torch.isfinite(emb.detach())).float().mean()
    output["nonfinite_pred_emb_metric"] = (~torch.isfinite(pred_emb.detach())).float().mean()
    output["nonfinite_slot_metric"] = (~torch.isfinite(output["slot_emb"].detach())).float().mean()
    output["nonfinite_gate_logits_metric"] = (
        ~torch.isfinite(output["active_gate_logits"].detach())
    ).float().mean()
    output["nonfinite_gate_prob_metric"] = (~torch.isfinite(gate_prob.detach())).float().mean()
    output["nonfinite_assignment_metric"] = (~torch.isfinite(assignment.detach())).float().mean()
    if current_recon is not None:
        output["nonfinite_recon_metric"] = (~torch.isfinite(current_recon.detach())).float().mean()
    else:
        output["nonfinite_recon_metric"] = zero_metric

    output.update(_feature_health_metrics("patch_target", patches.detach()))
    output.update(_feature_health_metrics("patch_recon", pred_next_recon.detach()))

    if stage != "fit":
        if current_recon is None:
            current_recon, _, _ = self.model.slot_decoder(output["global_emb"], output["slot_emb"], gates)
            output["slot_recon"] = current_recon
        with torch.no_grad():
            zero_slots = torch.zeros_like(output["slot_emb"])
            zero_recon, _, _ = self.model.slot_decoder(output["global_emb"], zero_slots, gates)
            shuffled_slots = torch.roll(output["slot_emb"].detach(), shifts=1, dims=0)
            shuffle_recon, _, _ = self.model.slot_decoder(output["global_emb"], shuffled_slots, gates)
            normal_mse = (current_recon - patches.detach()).pow(2).mean()
            output["normal_recon_mse_metric"] = normal_mse
            output["pos_only_recon_mse_metric"] = (zero_recon - patches.detach()).pow(2).mean()
            output["slot_shuffle_recon_mse_metric"] = (shuffle_recon - patches.detach()).pow(2).mean()
            output["pos_only_recon_delta_metric"] = output["pos_only_recon_mse_metric"] - normal_mse
            output["slot_shuffle_recon_delta_metric"] = output["slot_shuffle_recon_mse_metric"] - normal_mse
            if cfg.get("eval_visualization", {}).get("enabled", False):
                output["pred_next_recon_vis"] = pred_next_recon.detach()
                output["pred_delta_vis"] = pred_delta.detach()
                output["pred_next_masks_vis"] = pred_masks.detach()
                output["target_next_patches_vis"] = target_next_patches.detach()
                output["target_delta_vis"] = target_delta.detach()
                output["pos_only_recon_vis"] = zero_recon.detach()
                output["slot_shuffle_recon_vis"] = shuffle_recon.detach()

    output["structured_pred_loss"] = (
        float(weights.global_next.weight) * output["global_next_loss"]
        + float(weights.slot_next.weight) * output["slot_next_loss"]
        + patch_current_weight * output.get("patch_current_loss", zero_metric)
        + float(weights.patch_next.weight) * output["patch_next_loss"]
        + float(weights.delta_patch.get("weight", 0.0)) * output.get("delta_patch_loss", zero_metric)
    )
    output["sig_global_weighted_loss"] = (
        float(sigreg_cfg.global_weight) * output["sig_global_loss"]
    )
    output["sig_slot_weighted_loss"] = (
        float(sigreg_cfg.slot_weight) * output["sig_slot_loss"]
    )
    output["sig_patch_target_weighted_loss"] = (
        float(sigreg_cfg.get("patch_target_weight", 0.0)) * output["sig_patch_target_loss"]
    )
    output["sig_patch_recon_weighted_loss"] = (
        patch_recon_sig_weight * output.get("sig_patch_recon_loss", zero_metric)
    )
    output["patch_stat_weighted_loss"] = (
        patch_stat_weight * output.get("patch_stat_loss", zero_metric)
    )
    output["sigreg_loss"] = (
        output["sig_global_weighted_loss"]
        + output["sig_slot_weighted_loss"]
        + output["sig_patch_target_weighted_loss"]
        + output["sig_patch_recon_weighted_loss"]
        + output["patch_stat_weighted_loss"]
    )
    output["slot_budget_weighted_loss"] = (
        float(slot_budget_cfg.get("weight", 0.0)) * output["slot_budget_range_loss"]
    )
    output["loss"] = (
        output["structured_pred_loss"]
        + output["sigreg_loss"]
        + output["slot_budget_weighted_loss"]
    )
    loss_abs = output["loss"].detach().float().abs().clamp_min(1e-12)
    output["structured_loss_fraction_metric"] = (
        output["structured_pred_loss"].detach().float().abs() / loss_abs
    )
    output["sigreg_loss_fraction_metric"] = output["sigreg_loss"].detach().float().abs() / loss_abs
    output["sig_global_weighted_fraction_metric"] = (
        output["sig_global_weighted_loss"].detach().float().abs() / loss_abs
    )
    output["sig_slot_weighted_fraction_metric"] = (
        output["sig_slot_weighted_loss"].detach().float().abs() / loss_abs
    )
    output["sig_patch_target_weighted_fraction_metric"] = (
        output["sig_patch_target_weighted_loss"].detach().float().abs() / loss_abs
    )

    debug_nan_step = cfg.get("debug_force_nan_step")
    if debug_nan_step is not None and stage == "fit" and int(self.global_step) == int(debug_nan_step):
        output["patch_next_loss"] = output["patch_next_loss"] * torch.nan
        output["loss"] = output["loss"] + output["patch_next_loss"]
    loss_names = [
        "global_next_loss",
        "slot_next_loss",
        "patch_current_loss",
        "patch_next_loss",
        "delta_patch_loss",
        "structured_pred_loss",
        "sig_global_loss",
        "sig_slot_loss",
        "sig_patch_target_loss",
        "sig_patch_recon_loss",
        "patch_stat_loss",
        "sig_global_weighted_loss",
        "sig_slot_weighted_loss",
        "sig_patch_target_weighted_loss",
        "sig_patch_recon_weighted_loss",
        "patch_stat_weighted_loss",
        "sigreg_loss",
        "slot_budget_range_loss",
        "slot_budget_weighted_loss",
        "loss",
    ]
    _monitor_nonfinite_losses(self, output, loss_names, stage, cfg)
    output["loss"] = torch.nan_to_num(output["loss"], nan=0.0, posinf=1e4, neginf=1e4)

    losses_dict = {
        f"{stage}/{k}": v.detach()
        for k, v in output.items()
        if (k == "loss" or k.endswith("_loss")) and not k.endswith("_metric")
    }
    metrics_dict = {
        f"{stage}/{k}": v.detach()
        for k, v in output.items()
        if k.endswith("_metric")
    }
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    self.log_dict(metrics_dict, on_step=True, sync_dist=True)
    return output


def joint_concept_wtlejepa_v23_forward(self, batch, stage, cfg):
    """WT-LeWM v2.3 EUPE frontend with the v2.2 concept-consistent objective."""

    return joint_concept_wtlejepa_v22_forward(self, batch, stage, cfg)

@hydra.main(version_base=None, config_path="./config/train", config_name="lewm")
def run(cfg):
    #########################
    ##       dataset       ##
    #########################

    dataset = swm.data.HDF5Dataset(**cfg.data.dataset, transform=None)
    transforms = [get_img_preprocessor(source='pixels', target='pixels', img_size=cfg.img_size)]
    
    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue

            normalizer = get_column_normalizer(dataset, col, col)
            transforms.append(normalizer)

            setattr(cfg.wm, f"{col}_dim", dataset.get_dim(col))

    transform = spt.data.transforms.Compose(*transforms)
    dataset.transform = transform

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(
        dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=rnd_gen
    )

    train = torch.utils.data.DataLoader(train_set, **cfg.loader,shuffle=True, drop_last=True, generator=rnd_gen)
    val = torch.utils.data.DataLoader(val_set, **cfg.loader, shuffle=False, drop_last=False)
    
    ##############################
    ##       model / optim      ##
    ##############################

    wm_type = cfg.wm.get("type", "lewm")
    if wm_type == "wt_lewm_v2_3_eupe":
        lora_cfg = cfg.wm.get("lora", {})
        lora_targets = lora_cfg.get("target_modules", ["q", "v"])
        if isinstance(lora_targets, str):
            lora_targets = [lora_targets]
        encoder = EUPEViTWrapper(
            repo_dir=cfg.wm.get("eupe_repo", "third_party/EUPE"),
            backbone=cfg.wm.get("backbone", "eupe_vitt16"),
            pretrained=cfg.wm.get("pretrained", True),
            weights=cfg.wm.get("weights", "LVD1689M"),
            freeze=cfg.wm.get("freeze_eupe", True),
            check_hash=cfg.wm.get("check_hash", False),
            lora_enabled=lora_cfg.get("enabled", False),
            lora_rank=lora_cfg.get("rank", 4),
            lora_alpha=lora_cfg.get("alpha", 8.0),
            lora_dropout=lora_cfg.get("dropout", 0.0),
            lora_layers=lora_cfg.get("layers", "last_4"),
            lora_targets=tuple(lora_targets),
        )
    else:
        encoder = spt.backbone.utils.vit_hf(
            cfg.encoder_scale,
            patch_size=cfg.patch_size,
            image_size=cfg.img_size,
            pretrained=False,
            use_mask_token=False,
        )

    hidden_dim = encoder.config.hidden_size
    embed_dim = cfg.wm.get("embed_dim", hidden_dim)
    effective_act_dim = cfg.data.dataset.frameskip * cfg.wm.action_dim

    action_encoder = Embedder(input_dim=effective_act_dim, emb_dim=embed_dim)

    if wm_type == "wt_lewm_v2_3_eupe":
        projector = torch.nn.Identity()
    else:
        projector = MLP(
            input_dim=hidden_dim,
            output_dim=embed_dim,
            hidden_dim=2048,
            norm_fn=torch.nn.BatchNorm1d,
        )
    predictor_proj = MLP(input_dim=hidden_dim, output_dim=embed_dim, hidden_dim=2048, norm_fn=torch.nn.BatchNorm1d)

    if wm_type == "lewm":
        predictor = ARPredictor(
            num_frames=cfg.wm.history_size,
            input_dim=embed_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            **cfg.predictor,
        )

        world_model = JEPA(
            encoder=encoder,
            predictor=predictor,
            action_encoder=action_encoder,
            projector=projector,
            pred_proj=predictor_proj,
        )
        forward_fn = lejepa_forward

    elif wm_type == "wt_lewm_lite":
        num_entity_tokens = cfg.wm.num_entity_tokens
        predictor = TokenARPredictor(
            num_frames=cfg.wm.history_size,
            num_tokens=num_entity_tokens + 1,
            input_dim=embed_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            **cfg.predictor,
        )
        patch_projector = MLP(
            input_dim=hidden_dim,
            output_dim=embed_dim,
            hidden_dim=2048,
            norm_fn=torch.nn.BatchNorm1d,
        )
        tokenizer = WorldTokenizerLite(
            input_dim=embed_dim,
            num_tokens=num_entity_tokens,
            temperature=cfg.wm.get("tokenizer_temperature", 1.0),
        )

        world_model = WTJEPA(
            encoder=encoder,
            predictor=predictor,
            action_encoder=action_encoder,
            tokenizer=tokenizer,
            projector=projector,
            patch_projector=patch_projector,
            pred_proj=predictor_proj,
            entity_cost_weight=cfg.loss.entity.weight,
        )
        forward_fn = wtlejepa_forward

    elif wm_type == "wt_lewm_v2":
        global_model = swm.policy.AutoCostModel(cfg.wm.global_policy)
        global_model.eval()
        for param in global_model.parameters():
            param.requires_grad_(False)

        global_hidden_dim = global_model.encoder.config.hidden_size
        global_embed_dim = embed_dim
        projector_net = getattr(getattr(global_model, "projector", None), "net", None)
        if projector_net is not None and hasattr(projector_net[-1], "out_features"):
            global_embed_dim = projector_net[-1].out_features

        requested_slot_dim = cfg.wm.get("slot_dim", global_embed_dim)
        if requested_slot_dim != global_embed_dim:
            raise ValueError(
                "WT-LeWM v2 currently requires slot_dim to match the frozen global "
                f"embedding dim ({global_embed_dim}); got slot_dim={requested_slot_dim}."
            )
        slot_dim = global_embed_dim
        num_object_slots = cfg.wm.num_object_slots
        num_register_slots = cfg.wm.num_register_slots
        num_slots = num_object_slots + num_register_slots
        num_patches = (cfg.img_size // cfg.patch_size) ** 2

        patch_projector = MLP(
            input_dim=global_hidden_dim,
            output_dim=slot_dim,
            hidden_dim=cfg.wm.get("patch_projector_hidden_dim", 512),
            norm_fn=torch.nn.LayerNorm,
        )
        tokenizer = TemporalSlotTokenizer(
            input_dim=slot_dim,
            slot_dim=slot_dim,
            num_object_slots=num_object_slots,
            num_register_slots=num_register_slots,
            iters=cfg.wm.get("slot_attention_iters", 3),
            hidden_dim=cfg.wm.get("slot_mlp_hidden_dim", 512),
            init_scale=cfg.wm.get("slot_init_scale", 0.02),
            sample_init=cfg.wm.get("slot_sample_init", False),
            logit_scale_init=cfg.wm.get("slot_logit_scale_init", 1.0),
        )
        slot_decoder = SlotFeatureDecoder(
            slot_dim=slot_dim,
            output_dim=global_hidden_dim,
            num_patches=num_patches,
            hidden_dim=cfg.wm.get("slot_decoder_hidden_dim", 512),
        )
        slot_predictor = FactorizedSlotPredictor(
            num_frames=cfg.wm.history_size,
            num_slots=num_slots,
            input_dim=slot_dim,
            hidden_dim=global_hidden_dim,
            output_dim=slot_dim,
            **cfg.predictor,
        )
        if float(cfg.loss.slot_dyn.weight) <= 0:
            for param in slot_predictor.parameters():
                param.requires_grad_(False)

        world_model = ProtectedWTJEPA(
            global_model=global_model,
            slot_tokenizer=tokenizer,
            slot_decoder=slot_decoder,
            action_encoder=global_model.action_encoder,
            slot_predictor=slot_predictor,
            patch_projector=patch_projector,
            freeze_global=True,
            num_object_slots=num_object_slots,
            num_register_slots=num_register_slots,
            slot_cost_weight=cfg.wm.get("slot_cost_weight", 0.03),
        )
        forward_fn = protected_wtlejepa_v2_forward

    elif wm_type in {"wt_lewm_v2_1", "wt_lewm_v2_2", "wt_lewm_v2_3_eupe"}:
        is_v22 = wm_type in {"wt_lewm_v2_2", "wt_lewm_v2_3_eupe"}
        is_v23 = wm_type == "wt_lewm_v2_3_eupe"
        slot_dim = cfg.wm.get("slot_dim", embed_dim)
        if slot_dim != embed_dim:
            raise ValueError(
                f"{wm_type} currently requires slot_dim == embed_dim because global and slot "
                f"tokens are concatenated before prediction, got slot_dim={slot_dim}, "
                f"embed_dim={embed_dim}."
            )
        num_object_slots = cfg.wm.num_object_slots
        num_register_slots = cfg.wm.num_register_slots
        num_slots = num_object_slots + num_register_slots
        num_patches = (cfg.img_size // cfg.patch_size) ** 2
        if is_v23 and cfg.img_size % cfg.patch_size != 0:
            raise ValueError(
                f"WT-LeWM v2.3 requires img_size divisible by patch_size, got "
                f"img_size={cfg.img_size}, patch_size={cfg.patch_size}."
            )
        slot_id_strength = cfg.wm.get("slot_id_strength", 0.0 if not is_v22 else 0.5)

        adaptor = None
        if is_v23:
            adaptor_cfg = cfg.wm.get("adaptor", {})
            adaptor = ConceptQueryTransformerAdaptor(
                input_dim=hidden_dim,
                world_dim=embed_dim,
                num_concept_tokens=num_slots,
                num_patches=num_patches,
                depth=adaptor_cfg.get("depth", 6),
                heads=adaptor_cfg.get("heads", 6),
                dim_head=adaptor_cfg.get("dim_head", 32),
                mlp_ratio=adaptor_cfg.get("mlp_ratio", 4.0),
                dropout=adaptor_cfg.get("dropout", 0.0),
                emb_dropout=adaptor_cfg.get("emb_dropout", 0.0),
                residual_scale_init=adaptor_cfg.get("residual_scale_init", 0.1),
                concept_init_scale=adaptor_cfg.get("concept_init_scale", 1.0),
                use_concept_queries=adaptor_cfg.get("use_concept_queries", True),
            )
            if adaptor.world_dim != embed_dim:
                raise ValueError(
                    f"WT-LeWM v2.3 adaptor world_dim={adaptor.world_dim} must match "
                    f"embed_dim={embed_dim}."
                )
            if adaptor.num_concept_tokens != num_slots:
                raise ValueError(
                    "WT-LeWM v2.3 adaptor concept token count must match total slots, "
                    f"got {adaptor.num_concept_tokens} and {num_slots}."
                )
            patch_projector = torch.nn.Identity()
        else:
            patch_projector = MLP(
                input_dim=hidden_dim,
                output_dim=slot_dim,
                hidden_dim=cfg.wm.get("patch_projector_hidden_dim", 512),
                norm_fn=torch.nn.LayerNorm,
            )
        tokenizer = AdaptiveTemporalSlotTokenizer(
            input_dim=slot_dim,
            slot_dim=slot_dim,
            num_object_slots=num_object_slots,
            num_register_slots=num_register_slots,
            iters=cfg.wm.get("slot_attention_iters", 3),
            hidden_dim=cfg.wm.get("slot_mlp_hidden_dim", 512),
            init_scale=cfg.wm.get("slot_init_scale", 0.02),
            sample_init=False if is_v22 else cfg.wm.get("slot_sample_init", False),
            logit_scale_init=cfg.wm.get("slot_logit_scale_init", 1.0),
            gate_hidden_dim=cfg.wm.get("gate_hidden_dim", 256),
            min_gate=cfg.wm.get("min_gate", 0.02),
            slot_id_embedding=adaptor.concept_tokens if adaptor is not None else None,
            slot_id_strength=slot_id_strength,
            external_init_mix=cfg.wm.get("adaptor", {}).get("external_init_mix", 0.5),
            hard_gate=cfg.wm.get("slot_hard_gate", False),
        )
        slot_decoder = SlotConditionedPatchDecoder(
            slot_dim=slot_dim,
            global_dim=embed_dim,
            output_dim=slot_dim,
            num_patches=num_patches,
            hidden_dim=cfg.wm.get("slot_decoder_hidden_dim", 512),
            global_bias_scale=cfg.wm.get("decoder_global_bias_scale", 0.1),
            slot_id_embedding=tokenizer.slot_id_embedding if is_v22 else None,
            slot_id_strength=cfg.wm.get("decoder_slot_id_strength", slot_id_strength),
        )
        joint_predictor = FactorizedSlotPredictor(
            num_frames=cfg.wm.history_size,
            num_slots=num_slots + 1,
            input_dim=embed_dim,
            hidden_dim=hidden_dim,
            output_dim=embed_dim,
            slot_id_embedding=tokenizer.slot_id_embedding if is_v22 else None,
            slot_id_strength=cfg.wm.get("predictor_slot_id_strength", slot_id_strength),
            **cfg.predictor,
        )

        world_model = JointAdaptiveWTJEPA(
            encoder=encoder,
            predictor=joint_predictor,
            action_encoder=action_encoder,
            slot_tokenizer=tokenizer,
            slot_decoder=slot_decoder,
            projector=projector,
            patch_projector=patch_projector,
            adaptor=adaptor,
            num_object_slots=num_object_slots,
            num_register_slots=num_register_slots,
            slot_cost_weight=cfg.wm.get("slot_cost_weight", 0.03),
        )
        world_model.planning_slot_cost_mode = cfg.wm.get(
            "planning_slot_cost_mode",
            "same_index" if is_v22 else "chamfer",
        )
        world_model.planning_cost_mode = cfg.wm.get("planning_cost_mode", "global_slot")
        world_model.planning_slot_cost_weight = cfg.wm.get("slot_cost_weight", 0.03)
        if is_v23:
            forward_fn = joint_concept_wtlejepa_v23_forward
        elif is_v22:
            forward_fn = joint_concept_wtlejepa_v22_forward
        else:
            forward_fn = joint_adaptive_wtlejepa_v21_forward

    else:
        raise ValueError(f"Unknown wm.type={wm_type}")

    optimizers = {
        'model_opt': {
            "modules": 'model',
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = NonfiniteSkippingModule(
        model = world_model,
        sigreg = SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(forward_fn, cfg=cfg),
        optim=optimizers,
    )

    ##########################
    ##       training       ##
    ##########################

    run_id = cfg.get("subdir") or ""
    run_dir = Path(swm.data.utils.get_cache_dir(), run_id)

    logger = None
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        OmegaConf.save(cfg, f)

    object_dump_callback = ModelObjectCallBack(
        dirpath=run_dir, filename=cfg.output_model_name, epoch_interval=1,
    )
    console_progress_callback = ConsoleProgressCallback(**cfg.get("console_log", {}))
    grad_control_cfg = dict(cfg.get("grad_control", {}))
    grad_control_cfg.setdefault("max_norm", cfg.trainer.get("gradient_clip_val", 1.0))
    gradient_norm_callback = GradientNormCallback(**grad_control_cfg)
    eupe_lora_callback = EUPELoRAScheduleCallback(**dict(cfg.wm.get("lora", {})))
    eval_visualization_cfg = dict(cfg.get("eval_visualization", {}))
    eval_visualization_run_only = bool(eval_visualization_cfg.pop("run_only", False))
    eval_visualization_ckpt_path = eval_visualization_cfg.pop("ckpt_path", None)
    eval_visualization_callback = ValidationVisualizationCallback(
        cfg=cfg,
        run_dir=run_dir,
        **eval_visualization_cfg,
    )

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=[
            object_dump_callback,
            console_progress_callback,
            gradient_norm_callback,
            eupe_lora_callback,
            eval_visualization_callback,
        ],
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    default_ckpt_path = run_dir / f"{cfg.output_model_name}_weights.ckpt"
    if eval_visualization_run_only:
        ckpt_path = eval_visualization_ckpt_path or default_ckpt_path
        print(f"[eval-viz] validation-only run from ckpt={ckpt_path}", flush=True)
        trainer.validate(world_model, dataloaders=val, ckpt_path=str(ckpt_path))
        return

    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        ckpt_path=default_ckpt_path,
    )

    manager()
    return


if __name__ == "__main__":
    run()
