"""JEPA Implementation"""

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from module import entity_set_chamfer

def detach_clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v

class JEPA(nn.Module):

    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        projector=None,
        pred_proj=None,
    ):
        super().__init__()

        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()

    def encode(self, info):
        """Encode observations and actions into embeddings.
        info: dict with pixels and action keys
        """

        pixels = info['pixels'].float()
        b = pixels.size(0)
        pixels = rearrange(pixels, "b t ... -> (b t) ...") # flatten for encoding
        output = self.encoder(pixels, interpolate_pos_encoding=True)
        pixels_emb = output.last_hidden_state[:, 0]  # cls token
        emb = self.projector(pixels_emb)
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b)

        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])

        return info

    def predict(self, emb, act_emb):
        """Predict next state embedding
        emb: (B, T, D)
        act_emb: (B, T, A_emb)
        """
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))
        preds = rearrange(preds, "(b t) d -> b t d", b=emb.size(0))
        return preds

    ####################
    ## Inference only ##
    ####################

    def rollout(self, info, action_sequence, history_size: int = 3):
        """Rollout the model given an initial info dict and action sequence.
        pixels: (B, S, T, C, H, W)
        action_sequence: (B, S, T, action_dim)
         - S is the number of action plan samples
         - T is the time horizon
        """

        assert "pixels" in info, "pixels not in info_dict"
        H = info["pixels"].size(2)
        B, S, T = action_sequence.shape[:3]
        act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        info["action"] = act_0
        n_steps = T - H

        # copy and encode initial info dict
        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init = self.encode(_init)
        emb = info["emb"] = _init["emb"].unsqueeze(1).expand(B, S, -1, -1)
        _init = {k: detach_clone(v) for k, v in _init.items()}

        # flatten batch and sample dimensions for rollout
        emb = rearrange(emb, "b s ... -> (b s) ...").clone()
        act = rearrange(act_0, "b s ... -> (b s) ...")
        act_future = rearrange(act_future, "b s ... -> (b s) ...")

        # rollout predictor autoregressively for n_steps
        HS = history_size
        for t in range(n_steps):
            act_emb = self.action_encoder(act)
            emb_trunc = emb[:, -HS:]  # (BS, HS, D)
            act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
            pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
            emb = torch.cat([emb, pred_emb], dim=1)  # (BS, T+1, D)

            next_act = act_future[:, t : t + 1, :]  # (BS, 1, action_dim)
            act = torch.cat([act, next_act], dim=1)  # (BS, T+1, action_dim)

        # predict the last state
        act_emb = self.action_encoder(act)  # (BS, T, A_emb)
        emb_trunc = emb[:, -HS:]  # (BS, HS, D)
        act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
        pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
        emb = torch.cat([emb, pred_emb], dim=1)

        # unflatten batch and sample dimensions
        pred_rollout = rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)
        info["predicted_emb"] = pred_rollout

        return info

    def criterion(self, info_dict: dict):
        """Compute the cost between predicted embeddings and goal embeddings."""
        pred_emb = info_dict["predicted_emb"]  # (B,S, T-1, dim)
        goal_emb = info_dict["goal_emb"]  # (B, S, T, dim)

        goal_emb = goal_emb[..., -1:, :].expand_as(pred_emb)

        # return last-step cost per action candidate
        cost = F.mse_loss(
            pred_emb[..., -1:, :],
            goal_emb[..., -1:, :].detach(),
            reduction="none",
        ).sum(dim=tuple(range(2, pred_emb.ndim)))  # (B, S)

        return cost

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        """Compute action candidate costs given an info dict with goal and state."""
        assert "goal" in info_dict, "goal not in info_dict"

        device = next(self.parameters()).device
        action_candidates = action_candidates.to(device)
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]

        for k in list(info_dict.keys()):
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = goal.pop(k)

        if "action" in goal:
            goal.pop("action")
        goal = self.encode(goal)

        info_dict["goal_emb"] = goal["emb"]
        info_dict = self.rollout(info_dict, action_candidates)
        return self.criterion(info_dict)


class WTJEPA(nn.Module):
    """World-tokenized LeWM with one global token and K learned entity tokens."""

    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        tokenizer,
        projector=None,
        patch_projector=None,
        pred_proj=None,
        entity_cost_weight=1.0,
    ):
        super().__init__()

        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.tokenizer = tokenizer
        self.projector = projector or nn.Identity()
        self.patch_projector = patch_projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()
        self.entity_cost_weight = entity_cost_weight

    def encode(self, info):
        """Encode observations into global and entity world tokens."""
        pixels = info["pixels"].float()
        b = pixels.size(0)
        pixels = rearrange(pixels, "b t ... -> (b t) ...")

        output = self.encoder(pixels, interpolate_pos_encoding=True)
        hidden = output.last_hidden_state
        cls_emb = self.projector(hidden[:, 0])

        patches = hidden[:, 1:]
        patches = self.patch_projector(rearrange(patches, "bt n d -> (bt n) d"))
        patches = rearrange(patches, "(bt n) d -> bt n d", bt=hidden.size(0))

        entity_emb, assignment = self.tokenizer(patches)
        tokens = torch.cat([cls_emb[:, None], entity_emb], dim=1)

        info["emb"] = rearrange(tokens, "(b t) m d -> b t m d", b=b)
        info["global_emb"] = info["emb"][:, :, 0]
        info["entity_emb"] = info["emb"][:, :, 1:]
        info["assignment"] = rearrange(assignment, "(b t) n k -> b t n k", b=b)

        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])

        return info

    def predict(self, emb, act_emb):
        """Predict next world-token state."""
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(rearrange(preds, "b t m d -> (b t m) d"))
        return rearrange(preds, "(b t m) d -> b t m d", b=emb.size(0), t=emb.size(1))

    ####################
    ## Inference only ##
    ####################

    def rollout(self, info, action_sequence, history_size: int = 3):
        """Roll out token dynamics for candidate action sequences."""
        assert "pixels" in info, "pixels not in info_dict"
        H = info["pixels"].size(2)
        B, S, T = action_sequence.shape[:3]
        act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        info["action"] = act_0
        n_steps = T - H

        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init = self.encode(_init)
        emb = info["emb"] = _init["emb"].unsqueeze(1).expand(B, S, -1, -1, -1)
        _init = {k: detach_clone(v) for k, v in _init.items()}

        emb = rearrange(emb, "b s ... -> (b s) ...").clone()
        act = rearrange(act_0, "b s ... -> (b s) ...")
        act_future = rearrange(act_future, "b s ... -> (b s) ...")

        HS = history_size
        for t in range(n_steps):
            act_emb = self.action_encoder(act)
            emb_trunc = emb[:, -HS:]
            act_trunc = act_emb[:, -HS:]
            pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]
            emb = torch.cat([emb, pred_emb], dim=1)

            next_act = act_future[:, t : t + 1, :]
            act = torch.cat([act, next_act], dim=1)

        act_emb = self.action_encoder(act)
        emb_trunc = emb[:, -HS:]
        act_trunc = act_emb[:, -HS:]
        pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]
        emb = torch.cat([emb, pred_emb], dim=1)

        info["predicted_emb"] = rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)
        return info

    def criterion(self, info_dict: dict):
        """Compute configurable goal distance for planning."""
        pred_emb = info_dict["predicted_emb"]
        goal_emb = info_dict["goal_emb"]

        pred_final = pred_emb[..., -1, :, :]
        goal_final = goal_emb[..., -1, :, :].detach()

        global_cost = F.mse_loss(
            pred_final[..., 0, :],
            goal_final[..., 0, :].expand_as(pred_final[..., 0, :]),
            reduction="none",
        ).sum(dim=-1)

        goal_entities = goal_final[..., 1:, :]
        while goal_entities.ndim < pred_final[..., 1:, :].ndim:
            goal_entities = goal_entities.unsqueeze(1)
        goal_entities = goal_entities.expand_as(pred_final[..., 1:, :])
        entity_cost = entity_set_chamfer(pred_final[..., 1:, :], goal_entities)

        entity_token_idx = int(getattr(self, "planning_entity_token_idx", 0))
        pred_entities = pred_final[..., 1:, :]
        if entity_token_idx < 0:
            entity_token_idx += pred_entities.size(-2)
        if not 0 <= entity_token_idx < pred_entities.size(-2):
            raise ValueError(
                f"planning_entity_token_idx must be in [0, {pred_entities.size(-2) - 1}], "
                f"got {entity_token_idx}"
            )

        goal_token = goal_final[..., 1 + entity_token_idx, :]
        pred_token = pred_final[..., 1 + entity_token_idx, :]
        while goal_token.ndim < pred_token.ndim:
            goal_token = goal_token.unsqueeze(1)
        entity_token_cost = F.mse_loss(
            pred_token,
            goal_token.expand_as(pred_token),
            reduction="none",
        ).sum(dim=-1)

        mode = getattr(self, "planning_cost_mode", "global_entity")
        global_weight = getattr(self, "planning_global_cost_weight", 1.0)
        entity_weight = getattr(
            self,
            "planning_entity_cost_weight",
            getattr(self, "entity_cost_weight", 1.0),
        )

        if mode in {"global", "global_only"}:
            return global_weight * global_cost
        if mode in {"entity", "entity_only"}:
            return entity_weight * entity_cost
        if mode in {"entity_token", "entity_token_only"}:
            return entity_weight * entity_token_cost
        if mode in {"global_entity", "global_plus_entity", "mixed"}:
            return global_weight * global_cost + entity_weight * entity_cost
        if mode in {"global_entity_token", "global_plus_entity_token"}:
            return global_weight * global_cost + entity_weight * entity_token_cost
        raise ValueError(f"Unknown WT planning cost mode: {mode}")

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        """Compute candidate action costs in world-token latent space."""
        assert "goal" in info_dict, "goal not in info_dict"

        device = next(self.parameters()).device
        action_candidates = action_candidates.to(device)
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]

        for k in list(info_dict.keys()):
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = goal.pop(k)

        if "action" in goal:
            goal.pop("action")
        goal = self.encode(goal)

        info_dict["goal_emb"] = goal["emb"]
        info_dict = self.rollout(info_dict, action_candidates)
        return self.criterion(info_dict)


class ProtectedWTJEPA(nn.Module):
    """WT-LeWM v2 MVP with a frozen public-LeWM global path and temporal slots."""

    def __init__(
        self,
        global_model,
        slot_tokenizer,
        slot_decoder,
        action_encoder=None,
        slot_predictor=None,
        patch_projector=None,
        freeze_global=True,
        num_object_slots=3,
        num_register_slots=1,
        slot_cost_weight=0.03,
    ):
        super().__init__()
        self.global_model = global_model
        self.slot_tokenizer = slot_tokenizer
        self.slot_decoder = slot_decoder
        self.action_encoder = action_encoder or global_model.action_encoder
        self.slot_predictor = slot_predictor
        self.patch_projector = patch_projector or nn.Identity()
        self.num_object_slots = num_object_slots
        self.num_register_slots = num_register_slots
        self.slot_cost_weight = slot_cost_weight

        if freeze_global:
            self.freeze_global()

    def freeze_global(self):
        self.global_model.eval()
        for param in self.global_model.parameters():
            param.requires_grad_(False)
        for param in self.action_encoder.parameters():
            param.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.global_model.eval()
        self.action_encoder.eval()
        return self

    @staticmethod
    def _tensor_copy_dict(info_dict):
        return {
            k: v.clone() if torch.is_tensor(v) else v
            for k, v in info_dict.items()
        }

    def encode(self, info):
        """Encode observations with frozen global path plus trainable temporal slots."""
        pixels = info["pixels"].float()
        b = pixels.size(0)
        pixels_flat = rearrange(pixels, "b t ... -> (b t) ...")

        self.global_model.eval()
        with torch.no_grad():
            output = self.global_model.encoder(
                pixels_flat,
                interpolate_pos_encoding=True,
            )
            hidden = output.last_hidden_state
            global_emb = self.global_model.projector(hidden[:, 0])
            teacher_patches = hidden[:, 1:].detach()

        projected_patches = self.patch_projector(
            rearrange(teacher_patches, "bt n d -> (bt n) d")
        )
        projected_patches = rearrange(
            projected_patches,
            "(b t n) d -> b t n d",
            b=b,
            t=pixels.size(1),
            n=teacher_patches.size(1),
        )

        slots, assignment = self.slot_tokenizer(projected_patches)
        recon, recon_masks = self.slot_decoder(slots)

        info["global_emb"] = rearrange(global_emb, "(b t) d -> b t d", b=b)
        info["slot_emb"] = slots
        info["object_slot_emb"] = slots[:, :, : self.num_object_slots]
        info["register_slot_emb"] = slots[:, :, self.num_object_slots :]
        info["assignment"] = assignment
        info["slot_recon"] = recon
        info["slot_recon_masks"] = recon_masks
        info["teacher_patches"] = rearrange(teacher_patches, "(b t) n d -> b t n d", b=b)

        # Compatibility for generic checkpoint scanners and visualizers.
        info["emb"] = torch.cat([info["global_emb"][:, :, None], slots], dim=2)

        if "action" in info:
            with torch.no_grad():
                info["act_emb"] = self.action_encoder(info["action"])

        return info

    def predict_slots(self, slot_emb, act_emb):
        if self.slot_predictor is None:
            raise RuntimeError("ProtectedWTJEPA was created without a slot predictor.")
        return self.slot_predictor(slot_emb, act_emb)

    def predict(self, emb, act_emb):
        """Compatibility wrapper for slot prediction."""
        return self.predict_slots(emb, act_emb)

    def rollout_slots(self, info, action_sequence, history_size: int = 3):
        """Roll out temporal slots for candidate action sequences."""
        assert "pixels" in info, "pixels not in info_dict"
        H = info["pixels"].size(2)
        B, S, T = action_sequence.shape[:3]
        act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        info["action"] = act_0
        n_steps = T - H

        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init = self.encode(_init)
        slots = _init["slot_emb"].unsqueeze(1).expand(B, S, -1, -1, -1)

        slots = rearrange(slots, "b s ... -> (b s) ...").clone()
        act = rearrange(act_0, "b s ... -> (b s) ...")
        act_future = rearrange(act_future, "b s ... -> (b s) ...")

        HS = history_size
        for t in range(n_steps):
            with torch.no_grad():
                act_emb = self.action_encoder(act)
            slot_trunc = slots[:, -HS:]
            act_trunc = act_emb[:, -HS:]
            pred_slots = self.predict_slots(slot_trunc, act_trunc)[:, -1:]
            slots = torch.cat([slots, pred_slots], dim=1)

            next_act = act_future[:, t : t + 1, :]
            act = torch.cat([act, next_act], dim=1)

        with torch.no_grad():
            act_emb = self.action_encoder(act)
        slot_trunc = slots[:, -HS:]
        act_trunc = act_emb[:, -HS:]
        pred_slots = self.predict_slots(slot_trunc, act_trunc)[:, -1:]
        slots = torch.cat([slots, pred_slots], dim=1)

        info["predicted_slot_emb"] = rearrange(slots, "(b s) ... -> b s ...", b=B, s=S)
        return info

    def slot_criterion(self, info_dict: dict):
        pred_slots = info_dict["predicted_slot_emb"][..., -1, :, :]
        goal_slots = info_dict["goal_slot_emb"][..., -1, :, :].detach()
        pred_objects = pred_slots[..., : self.num_object_slots, :]
        goal_objects = goal_slots[..., : self.num_object_slots, :]

        while goal_objects.ndim < pred_objects.ndim:
            goal_objects = goal_objects.unsqueeze(1)
        goal_objects = goal_objects.expand_as(pred_objects)

        slot_cost_mode = getattr(self, "planning_slot_cost_mode", "object_mse")
        if slot_cost_mode in {"object_chamfer", "chamfer"}:
            return entity_set_chamfer(pred_objects, goal_objects)

        if slot_cost_mode in {"single", "single_slot", "object_token"}:
            slot_idx = int(getattr(self, "planning_slot_idx", 0))
            if slot_idx < 0:
                slot_idx += self.num_object_slots
            if not 0 <= slot_idx < self.num_object_slots:
                raise ValueError(
                    f"planning_slot_idx must be in [0, {self.num_object_slots - 1}], "
                    f"got {slot_idx}"
                )
            return F.mse_loss(
                pred_objects[..., slot_idx, :],
                goal_objects[..., slot_idx, :],
                reduction="none",
            ).sum(dim=-1)

        return F.mse_loss(pred_objects, goal_objects, reduction="none").sum(dim=-1).mean(dim=-1)

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        """Compute CEM costs with protected global cost and optional object-slot cost."""
        mode = getattr(self, "planning_cost_mode", "global_only")

        global_cost = None
        if mode in {"global", "global_only", "global_slot", "global_plus_slot", "mixed"}:
            global_cost = self.global_model.get_cost(
                self._tensor_copy_dict(info_dict),
                action_candidates,
            )
            if mode in {"global", "global_only"}:
                return global_cost

        device = next(self.parameters()).device
        action_candidates = action_candidates.to(device)
        slot_info = self._tensor_copy_dict(info_dict)
        for k in list(slot_info.keys()):
            if torch.is_tensor(slot_info[k]):
                slot_info[k] = slot_info[k].to(device)

        goal = {k: v[:, 0] for k, v in slot_info.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]
        for k in list(slot_info.keys()):
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = goal.pop(k)
        if "action" in goal:
            goal.pop("action")
        goal = self.encode(goal)

        slot_info["goal_slot_emb"] = goal["slot_emb"]
        slot_info = self.rollout_slots(slot_info, action_candidates)
        slot_cost = self.slot_criterion(slot_info)

        slot_weight = getattr(
            self,
            "planning_slot_cost_weight",
            getattr(self, "planning_entity_cost_weight", self.slot_cost_weight),
        )

        if mode in {"slot", "slot_only", "object_slot", "object_slot_only"}:
            return slot_weight * slot_cost
        if mode in {"global_slot", "global_plus_slot", "mixed"}:
            return global_cost + slot_weight * slot_cost
        raise ValueError(f"Unknown ProtectedWTJEPA planning cost mode: {mode}")


class JointAdaptiveWTJEPA(nn.Module):
    """Joint adaptive-slot LeWM with trainable dense encoder and patch-map losses."""

    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        slot_tokenizer,
        slot_decoder,
        projector=None,
        patch_projector=None,
        adaptor=None,
        ema_adaptor=None,
        patch_target_mode="online",
        patch_target_ema_tau=0.996,
        num_object_slots=3,
        num_register_slots=1,
        slot_cost_weight=0.03,
        fuse_global_with_slots=True,
    ):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.slot_tokenizer = slot_tokenizer
        self.slot_decoder = slot_decoder
        self.projector = projector or nn.Identity()
        self.patch_projector = patch_projector or nn.Identity()
        self.adaptor = adaptor
        self.ema_adaptor = ema_adaptor
        self.patch_target_mode = str(patch_target_mode)
        self.patch_target_ema_tau = float(patch_target_ema_tau)
        if self.ema_adaptor is not None:
            self.ema_adaptor.eval()
            for param in self.ema_adaptor.parameters():
                param.requires_grad_(False)
        self.num_object_slots = num_object_slots
        self.num_register_slots = num_register_slots
        self.slot_cost_weight = slot_cost_weight
        self.fuse_global_with_slots = bool(fuse_global_with_slots)
        self.decode_current = True
        self.uses_gates = bool(getattr(slot_tokenizer, "uses_gates", True))
        object.__setattr__(
            self,
            "_slot_id_embedding_ref",
            getattr(slot_tokenizer, "slot_id_embedding", None),
        )
        self.gate_id_strength = getattr(slot_tokenizer, "slot_id_strength", 0.0)
        self.min_gate = float(getattr(slot_tokenizer, "min_gate", 0.02))
        embed_dim = getattr(self.projector.net[-1], "out_features", None) if hasattr(self.projector, "net") else None
        slot_dim = slot_tokenizer.slot_dim
        global_dim = embed_dim or slot_dim
        self.global_fusion = nn.Sequential(
            nn.LayerNorm(global_dim + 2 * slot_dim),
            nn.Linear(global_dim + 2 * slot_dim, global_dim),
            nn.GELU(),
            nn.Linear(global_dim, global_dim),
        )
        self.gate_predictor = nn.Sequential(
            nn.LayerNorm(2 * slot_dim),
            nn.Linear(2 * slot_dim, slot_dim),
            nn.GELU(),
            nn.Linear(slot_dim, 1),
        )
        if not self.uses_gates:
            for param in self.gate_predictor.parameters():
                param.requires_grad_(False)
        if not self.fuse_global_with_slots:
            for param in self.global_fusion.parameters():
                param.requires_grad_(False)

    def _fuse_global(self, cls_emb, slots, object_gate):
        if not self.fuse_global_with_slots:
            return cls_emb
        object_slots = slots[:, :, : self.num_object_slots]
        register_slots = slots[:, :, self.num_object_slots :]
        denom = object_gate.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        object_pool = (object_slots * object_gate.unsqueeze(-1)).sum(dim=2) / denom
        if register_slots.numel() == 0:
            register_pool = torch.zeros_like(object_pool)
        else:
            register_pool = register_slots.mean(dim=2)
        fused = self.global_fusion(torch.cat([cls_emb, object_pool, register_pool], dim=-1))
        return cls_emb + fused

    @staticmethod
    def _tensor_copy_dict(info_dict):
        return {
            k: v.clone() if torch.is_tensor(v) else v
            for k, v in info_dict.items()
        }

    @torch.no_grad()
    def update_patch_target_ema(self, tau=None):
        if self.adaptor is None or self.ema_adaptor is None:
            return
        tau = self.patch_target_ema_tau if tau is None else float(tau)
        for ema_param, param in zip(self.ema_adaptor.parameters(), self.adaptor.parameters()):
            ema_param.data.mul_(tau).add_(param.data, alpha=1.0 - tau)
        for ema_buffer, buffer in zip(self.ema_adaptor.buffers(), self.adaptor.buffers()):
            ema_buffer.copy_(buffer)
        self.ema_adaptor.eval()

    def encode(self, info):
        pixels = info["pixels"].float()
        b, t = pixels.shape[:2]
        pixels_flat = rearrange(pixels, "b t ... -> (b t) ...")

        output = self.encoder(pixels_flat, interpolate_pos_encoding=True)
        hidden = output.last_hidden_state
        concept_seeds = None
        raw_patch_features = hidden[:, 1:]
        if self.adaptor is None:
            cls_emb = self.projector(hidden[:, 0])
            cls_emb = rearrange(cls_emb, "(b t) d -> b t d", b=b, t=t)

            patches = raw_patch_features
            patches = self.patch_projector(rearrange(patches, "bt n d -> (bt n) d"))
            patches = rearrange(patches, "(b t n) d -> b t n d", b=b, t=t, n=hidden.size(1) - 1)
            adaptor_metrics = {}
        else:
            global_flat, patches_flat, concept_flat, adaptor_metrics = self.adaptor(
                hidden[:, 0],
                raw_patch_features,
            )
            cls_emb = rearrange(global_flat, "(b t) d -> b t d", b=b, t=t)
            patches = rearrange(
                patches_flat,
                "(b t) n d -> b t n d",
                b=b,
                t=t,
            )
            concept_seeds = rearrange(
                concept_flat,
                "(b t) k d -> b t k d",
                b=b,
                t=t,
            )

        target_patches = patches.detach()
        if self.adaptor is not None and self.ema_adaptor is not None:
            with torch.no_grad():
                _, target_patches_flat, _, _ = self.ema_adaptor(
                    hidden[:, 0],
                    raw_patch_features,
                )
                target_patches = rearrange(
                    target_patches_flat,
                    "(b t) n d -> b t n d",
                    b=b,
                    t=t,
                )

        slots, assignment, gate_prob, gate_hard, gate_logits = self.slot_tokenizer(
            patches,
            init_slots=concept_seeds,
        )
        global_emb = self._fuse_global(cls_emb, slots, gate_hard)

        info["patch_features"] = patches
        info["online_patch_features"] = patches
        info["target_patch_features"] = target_patches
        info["ema_patch_features"] = target_patches
        info["raw_patch_features"] = rearrange(
            raw_patch_features,
            "(b t) n d -> b t n d",
            b=b,
            t=t,
        )
        with torch.no_grad():
            online_patch = patches.detach().float()
            target_patch = target_patches.detach().float()
            info["online_to_target_patch_mse_metric"] = (
                online_patch - target_patch
            ).pow(2).mean()
            info["online_to_target_patch_cosine_metric"] = F.cosine_similarity(
                online_patch,
                target_patch,
                dim=-1,
            ).mean()
            info["online_patch_norm_mean_metric"] = online_patch.norm(dim=-1).mean()
            info["online_patch_norm_std_metric"] = online_patch.norm(dim=-1).std()
            info["target_patch_norm_mean_metric"] = target_patch.norm(dim=-1).mean()
            info["target_patch_norm_std_metric"] = target_patch.norm(dim=-1).std()
        if concept_seeds is not None:
            info["concept_seeds"] = concept_seeds
            seed = concept_seeds.float()
            seed_norm = seed.norm(dim=-1)
            seed_unit = F.normalize(seed, dim=-1)
            seed_cos = torch.einsum("btkd,btld->btkl", seed_unit, seed_unit)
            k_total = seed_cos.size(-1)
            offdiag = ~torch.eye(k_total, device=seed_cos.device, dtype=torch.bool)
            seed_cos_offdiag = seed_cos[..., offdiag]
            info["concept_seed_norm_mean_metric"] = seed_norm.mean()
            info["concept_seed_norm_std_metric"] = seed_norm.std()
            info["concept_seed_cosine_offdiag_mean_metric"] = seed_cos_offdiag.mean()
            info["concept_seed_cosine_offdiag_max_metric"] = seed_cos_offdiag.max()
            info.update(adaptor_metrics)
        info["global_emb"] = global_emb
        info["slot_emb"] = slots
        info["object_slot_emb"] = slots[:, :, : self.num_object_slots]
        info["register_slot_emb"] = slots[:, :, self.num_object_slots :]
        info["active_gate"] = gate_hard
        info["active_gate_prob"] = gate_prob
        info["active_gate_logits"] = gate_logits
        info["assignment"] = assignment
        if self.decode_current:
            recon, delta_recon, raw_recon, recon_masks = self.slot_decoder(global_emb, slots, gate_hard)
            info["slot_recon"] = recon
            info["slot_delta_recon"] = delta_recon
            if raw_recon is not None:
                info["slot_raw_recon"] = raw_recon
            info["slot_recon_masks"] = recon_masks
        if global_emb.size(-1) != slots.size(-1):
            raise ValueError(
                "JointAdaptiveWTJEPA requires global and slot token dimensions to match before "
                f"concatenation, got global_dim={global_emb.size(-1)} and slot_dim={slots.size(-1)}."
            )
        info["emb"] = torch.cat([global_emb[:, :, None], slots], dim=2)

        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])
        return info

    def predict(self, emb, act_emb):
        return self.predictor(emb, act_emb)

    def predict_gate_logits(self, pred_emb):
        if not self.uses_gates:
            shape = (*pred_emb.shape[:-2], self.num_object_slots)
            return pred_emb.new_zeros(shape)
        object_slots = pred_emb[..., 1 : 1 + self.num_object_slots, :]
        slot_id_embedding = getattr(self, "_slot_id_embedding_ref", None)
        if slot_id_embedding is None:
            object_id = torch.zeros_like(object_slots)
        else:
            object_id = slot_id_embedding[:, : self.num_object_slots].to(
                device=object_slots.device,
                dtype=object_slots.dtype,
            )
            while object_id.ndim < object_slots.ndim:
                object_id = object_id.unsqueeze(0)
            object_id = object_id.expand_as(object_slots)
        gate_input = torch.cat([object_slots, self.gate_id_strength * object_id], dim=-1)
        return self.gate_predictor(gate_input).squeeze(-1)

    def predict_gate(self, pred_emb):
        if not self.uses_gates:
            shape = (*pred_emb.shape[:-2], self.num_object_slots)
            return pred_emb.new_ones(shape)
        raw = torch.sigmoid(self.predict_gate_logits(pred_emb))
        return self.min_gate + (1.0 - 2.0 * self.min_gate) * raw

    def decode_tokens(self, emb, object_gate=None):
        global_token = emb[:, :, 0]
        slots = emb[:, :, 1:]
        return self.slot_decoder(global_token, slots, object_gate)

    ####################
    ## Inference only ##
    ####################

    def rollout(self, info, action_sequence, history_size: int = 3):
        assert "pixels" in info, "pixels not in info_dict"
        H = info["pixels"].size(2)
        B, S, T = action_sequence.shape[:3]
        act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        info["action"] = act_0
        n_steps = T - H

        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init = self.encode(_init)
        emb = _init["emb"].unsqueeze(1).expand(B, S, -1, -1, -1)

        emb = rearrange(emb, "b s ... -> (b s) ...").clone()
        act = rearrange(act_0, "b s ... -> (b s) ...")
        act_future = rearrange(act_future, "b s ... -> (b s) ...")

        HS = history_size
        for t in range(n_steps):
            act_emb = self.action_encoder(act)
            pred_emb = self.predict(emb[:, -HS:], act_emb[:, -HS:])[:, -1:]
            emb = torch.cat([emb, pred_emb], dim=1)
            act = torch.cat([act, act_future[:, t : t + 1]], dim=1)

        act_emb = self.action_encoder(act)
        pred_emb = self.predict(emb[:, -HS:], act_emb[:, -HS:])[:, -1:]
        emb = torch.cat([emb, pred_emb], dim=1)

        info["predicted_emb"] = rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)
        return info

    def criterion(self, info_dict: dict):
        pred_final = info_dict["predicted_emb"][..., -1, :, :]
        goal_emb = info_dict["goal_emb"][..., -1, :, :].detach()

        global_cost = F.mse_loss(
            pred_final[..., 0, :],
            goal_emb[..., 0, :].expand_as(pred_final[..., 0, :]),
            reduction="none",
        ).sum(dim=-1)

        pred_slots = pred_final[..., 1 : 1 + self.num_object_slots, :]
        goal_slots = goal_emb[..., 1 : 1 + self.num_object_slots, :]
        while goal_slots.ndim < pred_slots.ndim:
            goal_slots = goal_slots.unsqueeze(1)
        goal_slots = goal_slots.expand_as(pred_slots)
        goal_gate = info_dict.get("goal_active_gate_prob")
        if goal_gate is not None:
            goal_gate = goal_gate[..., -1, :].detach()
            while goal_gate.ndim < pred_slots.ndim - 1:
                goal_gate = goal_gate.unsqueeze(1)
            goal_gate = goal_gate.expand(pred_slots.shape[:-1])
        pred_gate = self.predict_gate(pred_final).detach()
        while pred_gate.ndim < pred_slots.ndim - 1:
            pred_gate = pred_gate.unsqueeze(1)
        pred_gate = pred_gate.expand(pred_slots.shape[:-1])

        same_index_err = (pred_slots.float() - goal_slots.float()).pow(2).sum(dim=-1)
        if goal_gate is None:
            alpha = torch.ones_like(same_index_err)
        else:
            alpha = goal_gate * pred_gate
        slot_cost_same = (same_index_err * alpha).sum(dim=-1) / alpha.sum(dim=-1).clamp_min(1e-6)
        slot_cost_chamfer = entity_set_chamfer(pred_slots, goal_slots)

        mode = getattr(self, "planning_cost_mode", "global_slot")
        slot_cost_mode = getattr(self, "planning_slot_cost_mode", "same_index")
        if slot_cost_mode in {"chamfer", "chamfer_ablation"}:
            slot_cost = slot_cost_chamfer
        elif slot_cost_mode in {"same_index", "fixed_index", "gate_weighted_same_index"}:
            slot_cost = slot_cost_same
        else:
            raise ValueError(f"Unknown planning_slot_cost_mode={slot_cost_mode}")
        slot_weight = getattr(self, "planning_slot_cost_weight", self.slot_cost_weight)
        if mode in {"global", "global_only"}:
            return global_cost
        if mode in {"slot", "slot_only"}:
            return slot_weight * slot_cost
        if mode in {"global_slot", "global_plus_slot", "mixed"}:
            return global_cost + slot_weight * slot_cost
        raise ValueError(f"Unknown JointAdaptiveWTJEPA planning cost mode: {mode}")

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        assert "goal" in info_dict, "goal not in info_dict"
        device = next(self.parameters()).device
        action_candidates = action_candidates.to(device)
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]
        for k in list(info_dict.keys()):
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = goal.pop(k)
        if "action" in goal:
            goal.pop("action")
        goal = self.encode(goal)

        info_dict["goal_emb"] = goal["emb"]
        info_dict["goal_active_gate_prob"] = goal.get("active_gate_prob")
        info_dict = self.rollout(info_dict, action_candidates)
        return self.criterion(info_dict)


class AttributableWTJEPA(nn.Module):
    """WT-LeWM v2.5 with attributable predictive global/spatial tokens."""

    def __init__(
        self,
        *,
        encoder,
        predictor,
        action_encoder,
        patch_basis_adaptor,
        tokenizer,
        attribution_decoder,
        ema_adaptor=None,
        patch_local_head=None,
        patch_target_ema_tau=0.996,
        num_spatial_tokens=8,
        spatial_cost_weight=0.03,
    ):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.adaptor = patch_basis_adaptor
        self.ema_adaptor = ema_adaptor
        self.patch_local_head = patch_local_head
        self.tokenizer = tokenizer
        self.attribution_decoder = attribution_decoder
        self.slot_decoder = attribution_decoder
        self.patch_target_ema_tau = float(patch_target_ema_tau)
        self.num_spatial_tokens = int(num_spatial_tokens)
        self.num_object_slots = self.num_spatial_tokens
        self.num_register_slots = 0
        self.spatial_cost_weight = float(spatial_cost_weight)
        self.slot_cost_weight = float(spatial_cost_weight)
        self.decode_current = True
        self.collect_diagnostics = True
        self.global_step = 0
        self.uses_gates = False
        self.min_gate = 0.0
        if self.ema_adaptor is not None:
            self.ema_adaptor.eval()
            for param in self.ema_adaptor.parameters():
                param.requires_grad_(False)

    @torch.no_grad()
    def update_patch_target_ema(self, tau=None):
        if self.adaptor is None or self.ema_adaptor is None:
            return
        tau = self.patch_target_ema_tau if tau is None else float(tau)
        for ema_param, param in zip(self.ema_adaptor.parameters(), self.adaptor.parameters()):
            ema_param.data.mul_(tau).add_(param.data, alpha=1.0 - tau)
        for ema_buffer, buffer in zip(self.ema_adaptor.buffers(), self.adaptor.buffers()):
            ema_buffer.copy_(buffer)
        self.ema_adaptor.eval()

    def encode(self, info):
        pixels = info["pixels"].float()
        b, t = pixels.shape[:2]
        pixels_flat = rearrange(pixels, "b t ... -> (b t) ...")

        output = self.encoder(pixels_flat, interpolate_pos_encoding=True)
        hidden = output.last_hidden_state
        raw_cls = hidden[:, 0]
        raw_patch_features = hidden[:, 1:]
        collect_diagnostics = bool(getattr(self, "collect_diagnostics", True))
        global_ctx_flat, patches_flat, adaptor_metrics = self.adaptor(
            raw_cls,
            raw_patch_features,
            return_diagnostics=collect_diagnostics,
        )
        global_ctx = rearrange(global_ctx_flat, "(b t) d -> b t d", b=b, t=t)
        patches = rearrange(patches_flat, "(b t) n d -> b t n d", b=b, t=t)

        target_patches = patches.detach()
        if self.ema_adaptor is not None:
            with torch.no_grad():
                _, target_flat, _ = self.ema_adaptor(
                    raw_cls,
                    raw_patch_features,
                    return_diagnostics=False,
                )
                target_patches = rearrange(target_flat, "(b t) n d -> b t n d", b=b, t=t)

        global_emb, spatial_emb, global_attr, spatial_attr, token_aux = self.tokenizer(
            patches,
            cls_context=global_ctx,
            global_step=getattr(self, "global_step", None),
        )
        assignment = rearrange(spatial_attr, "b t k n -> b t n k")
        gate = torch.ones(
            b,
            t,
            self.num_spatial_tokens,
            device=patches.device,
            dtype=patches.dtype,
        )
        gate_logits = torch.zeros_like(gate)

        info["patch_features"] = patches
        info["online_patch_features"] = patches
        info["target_patch_features"] = target_patches
        info["ema_patch_features"] = target_patches
        info["raw_patch_features"] = rearrange(raw_patch_features, "(b t) n d -> b t n d", b=b, t=t)
        info["global_context"] = global_ctx
        info["global_emb"] = global_emb
        info["spatial_emb"] = spatial_emb
        info["slot_emb"] = spatial_emb
        info["object_slot_emb"] = spatial_emb
        info["register_slot_emb"] = spatial_emb[:, :, :0]
        info["global_attr"] = global_attr
        info["spatial_attr"] = spatial_attr
        info["assignment"] = assignment
        info["active_gate"] = gate
        info["active_gate_prob"] = gate
        info["active_gate_logits"] = gate_logits
        if isinstance(token_aux, dict):
            for key, value in token_aux.items():
                info[key] = value
        elif token_aux is not None:
            info["token_contributions"] = token_aux

        if collect_diagnostics:
            with torch.no_grad():
                online_patch = patches.detach().float()
                target_patch = target_patches.detach().float()
                info["online_to_target_patch_mse_metric"] = (online_patch - target_patch).pow(2).mean()
                info["online_to_target_patch_cosine_metric"] = F.cosine_similarity(
                    online_patch,
                    target_patch,
                    dim=-1,
                ).mean()
                info["online_patch_norm_mean_metric"] = online_patch.norm(dim=-1).mean()
                info["online_patch_norm_std_metric"] = online_patch.norm(dim=-1).std()
                info["target_patch_norm_mean_metric"] = target_patch.norm(dim=-1).mean()
                info["target_patch_norm_std_metric"] = target_patch.norm(dim=-1).std()
                spatial_unit = F.normalize(spatial_emb.detach().float(), dim=-1)
                spatial_cos = torch.einsum("btkd,btld->btkl", spatial_unit, spatial_unit)
                eye = torch.eye(spatial_cos.size(-1), device=spatial_cos.device, dtype=torch.bool)
                offdiag = spatial_cos[..., ~eye]
                info["spatial_token_cosine_offdiag_mean_metric"] = offdiag.mean()
                info["spatial_token_cosine_offdiag_max_metric"] = offdiag.max()
                if "spatial_content_emb" in info:
                    content_unit = F.normalize(info["spatial_content_emb"].detach().float(), dim=-1)
                    content_cos = torch.einsum("btkd,btld->btkl", content_unit, content_unit)
                    content_offdiag = content_cos[..., ~eye]
                    info["spatial_content_token_cosine_offdiag_mean_metric"] = content_offdiag.mean()
                    info["spatial_content_token_cosine_offdiag_max_metric"] = content_offdiag.max()
                info["spatial_attr_area_min_metric"] = spatial_attr.detach().float().mean(dim=-1).amin()
                info["spatial_attr_area_max_metric"] = spatial_attr.detach().float().mean(dim=-1).amax()
            info.update(adaptor_metrics)

        if self.decode_current:
            decoder_kwargs = {}
            if getattr(self.attribution_decoder, "requires_current_patches", False):
                decoder_kwargs["current_patches"] = target_patches.detach()
            recon, masks, contrib = self.attribution_decoder(
                global_emb,
                spatial_emb,
                assignment=assignment,
                **decoder_kwargs,
            )
            info["slot_recon"] = recon
            info["slot_delta_recon"] = torch.zeros_like(recon)
            info["slot_recon_masks"] = masks
            info["attribution_decoder_masks"] = masks
            if contrib is not None:
                info["decoder_contributions"] = contrib

        info["emb"] = torch.cat([global_emb[:, :, None], spatial_emb], dim=2)
        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])
        return info

    def predict(self, emb, act_emb):
        return self.predictor(emb, act_emb)

    def decode_tokens(self, emb, assignment=None, current_patches=None):
        if emb.size(-2) == self.num_spatial_tokens:
            spatial_tokens = emb
            global_token = emb.new_zeros(*emb.shape[:2], emb.size(-1))
        elif emb.size(-2) == self.num_spatial_tokens + 1:
            global_token = emb[:, :, 0]
            spatial_tokens = emb[:, :, 1:]
        else:
            raise ValueError(
                f"Expected {self.num_spatial_tokens} spatial tokens or global + "
                f"{self.num_spatial_tokens} spatial tokens, got {emb.size(-2)}."
            )
        decoder_kwargs = {}
        if getattr(self.attribution_decoder, "requires_current_patches", False):
            decoder_kwargs["current_patches"] = current_patches
        return self.attribution_decoder(
            global_token,
            spatial_tokens,
            assignment=assignment,
            **decoder_kwargs,
        )

    def predict_gate_logits(self, pred_emb):
        return pred_emb.new_zeros((*pred_emb.shape[:-2], self.num_spatial_tokens))

    def predict_gate(self, pred_emb):
        return pred_emb.new_ones((*pred_emb.shape[:-2], self.num_spatial_tokens))

    def rollout(self, info, action_sequence, history_size: int = 3):
        assert "pixels" in info, "pixels not in info_dict"
        H = info["pixels"].size(2)
        B, S, T = action_sequence.shape[:3]
        act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        info["action"] = act_0
        n_steps = T - H

        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init = self.encode(_init)
        emb = _init["emb"].unsqueeze(1).expand(B, S, -1, -1, -1)
        emb = rearrange(emb, "b s ... -> (b s) ...").clone()
        act = rearrange(act_0, "b s ... -> (b s) ...")
        act_future = rearrange(act_future, "b s ... -> (b s) ...")

        HS = history_size
        for _ in range(n_steps):
            act_emb = self.action_encoder(act)
            pred_emb = self.predict(emb[:, -HS:], act_emb[:, -HS:])[:, -1:]
            emb = torch.cat([emb, pred_emb], dim=1)
            act = torch.cat([act, act_future[:, :1]], dim=1)
            act_future = act_future[:, 1:]

        info["predicted_emb"] = rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)
        return info

    def criterion(self, info_dict: dict):
        pred_final = info_dict["predicted_emb"][..., -1, :, :]
        goal_emb = info_dict["goal_emb"][..., -1, :, :].detach()
        global_cost = F.mse_loss(
            pred_final[..., 0, :],
            goal_emb[..., 0, :].expand_as(pred_final[..., 0, :]),
            reduction="none",
        ).sum(dim=-1)
        pred_spatial = pred_final[..., 1 : 1 + self.num_spatial_tokens, :]
        goal_spatial = goal_emb[..., 1 : 1 + self.num_spatial_tokens, :]
        while goal_spatial.ndim < pred_spatial.ndim:
            goal_spatial = goal_spatial.unsqueeze(1)
        goal_spatial = goal_spatial.expand_as(pred_spatial)
        spatial_cost = (pred_spatial.float() - goal_spatial.float()).pow(2).sum(dim=-1).mean(dim=-1)
        mode = getattr(self, "planning_cost_mode", "global_spatial")
        weight = getattr(self, "planning_spatial_cost_weight", self.spatial_cost_weight)
        if mode in {"global", "global_only"}:
            return global_cost
        if mode in {"spatial", "spatial_only"}:
            return weight * spatial_cost
        return global_cost + weight * spatial_cost

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        assert "goal" in info_dict, "goal not in info_dict"
        device = next(self.parameters()).device
        action_candidates = action_candidates.to(device)
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]
        for k in list(info_dict.keys()):
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = goal.pop(k)
        if "action" in goal:
            goal.pop("action")
        goal = self.encode(goal)
        info_dict["goal_emb"] = goal["emb"]
        info_dict = self.rollout(info_dict, action_candidates)
        return self.criterion(info_dict)
