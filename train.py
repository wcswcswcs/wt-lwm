import os
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from einops import rearrange
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

from jepa import JEPA, JointAdaptiveWTJEPA, ProtectedWTJEPA, WTJEPA
from module import (
    AdaptiveTemporalSlotTokenizer,
    ARPredictor,
    Embedder,
    FactorizedSlotPredictor,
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
        pred_delta,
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
    decoder_masks = output["slot_recon_masks"]
    decoder_safe = decoder_masks.clamp_min(1e-8)
    decoder_entropy = -(decoder_safe * decoder_safe.log()).sum(dim=-1)
    output["decoder_mask_entropy_metric"] = decoder_entropy.mean()
    output["decoder_mask_pmax_metric"] = decoder_masks.max(dim=-1).values.mean()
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

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    metrics_dict = {
        f"{stage}/{k}": v.detach()
        for k, v in output.items()
        if k.endswith("_metric")
    }
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    self.log_dict(metrics_dict, on_step=True, sync_dist=True)
    return output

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

    projector = MLP(
        input_dim=hidden_dim,
        output_dim=embed_dim,
        hidden_dim=2048,
        norm_fn=torch.nn.BatchNorm1d,
    )
    predictor_proj = MLP(input_dim=hidden_dim, output_dim=embed_dim, hidden_dim=2048, norm_fn=torch.nn.BatchNorm1d)

    wm_type = cfg.wm.get("type", "lewm")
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

    elif wm_type == "wt_lewm_v2_1":
        slot_dim = cfg.wm.get("slot_dim", embed_dim)
        num_object_slots = cfg.wm.num_object_slots
        num_register_slots = cfg.wm.num_register_slots
        num_slots = num_object_slots + num_register_slots
        num_patches = (cfg.img_size // cfg.patch_size) ** 2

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
            sample_init=cfg.wm.get("slot_sample_init", False),
            logit_scale_init=cfg.wm.get("slot_logit_scale_init", 1.0),
            gate_hidden_dim=cfg.wm.get("gate_hidden_dim", 256),
            min_gate=cfg.wm.get("min_gate", 0.02),
        )
        slot_decoder = SlotConditionedPatchDecoder(
            slot_dim=slot_dim,
            global_dim=embed_dim,
            output_dim=slot_dim,
            num_patches=num_patches,
            hidden_dim=cfg.wm.get("slot_decoder_hidden_dim", 512),
            global_bias_scale=cfg.wm.get("decoder_global_bias_scale", 0.1),
        )
        joint_predictor = FactorizedSlotPredictor(
            num_frames=cfg.wm.history_size,
            num_slots=num_slots + 1,
            input_dim=embed_dim,
            hidden_dim=hidden_dim,
            output_dim=embed_dim,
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
            num_object_slots=num_object_slots,
            num_register_slots=num_register_slots,
            slot_cost_weight=cfg.wm.get("slot_cost_weight", 0.03),
        )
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
    world_model = spt.Module(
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

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=[object_dump_callback],
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        ckpt_path=run_dir / f"{cfg.output_model_name}_weights.ckpt",
    )

    manager()
    return


if __name__ == "__main__":
    run()
