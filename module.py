import math

import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange

def modulate(x, shift, scale):
    """AdaLN-zero modulation"""
    return x * (1 + scale) + shift

class SIGReg(torch.nn.Module):
    """Sketch Isotropic Gaussian Regularizer (single-GPU!)"""

    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        """
        proj: (T, B, D)
        """
        # sample random projections
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        # compute the epps-pulley statistic
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean() # average over projections and time
    
class FeedForward(nn.Module):
    """FeedForward network used in Transformers"""

    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    """Scaled dot-product attention with causal masking"""

    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head**-0.5
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x, causal=True):
        """
        x : (B, T, D)
        """
        x = self.norm(x)
        drop = self.dropout if self.training else 0.0
        qkv = self.to_qkv(x).chunk(3, dim=-1)  # q, k, v: (B, heads, T, dim_head)
        q, k, v = (rearrange(t, "b t (h d) -> b h t d", h=self.heads) for t in qkv)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=causal)
        out = rearrange(out, "b h t d -> b t (h d)")
        return self.to_out(out)


class ConditionalBlock(nn.Module):
    """Transformer block with AdaLN-zero conditioning"""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()

        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True)
        )

        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class Block(nn.Module):
    """Standard Transformer block"""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()

        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class Transformer(nn.Module):
    """Standard Transformer with support for AdaLN-zero blocks"""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        depth,
        heads,
        dim_head,
        mlp_dim,
        dropout=0.0,
        block_class=Block,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList([])

        self.input_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )

        self.cond_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )

        self.output_proj = (
            nn.Linear(hidden_dim, output_dim)
            if hidden_dim != output_dim
            else nn.Identity()
        )

        for _ in range(depth):
            self.layers.append(
                block_class(hidden_dim, heads, dim_head, mlp_dim, dropout)
            )

    def forward(self, x, c=None):

        if hasattr(self, "input_proj"):
            x = self.input_proj(x)

        if c is not None and hasattr(self, "cond_proj"):
            c = self.cond_proj(c)

        for block in self.layers:
            x = block(x) if isinstance(block, Block) else block(x, c)
        x = self.norm(x)

        if hasattr(self, "output_proj"):
            x = self.output_proj(x)
        return x

class Embedder(nn.Module):
    def __init__(
        self,
        input_dim=10,
        smoothed_dim=10,
        emb_dim=10,
        mlp_scale=4,
    ):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    def forward(self, x):
        """
        x: (B, T, D)
        """
        x = x.float()
        x = x.permute(0, 2, 1)
        x = self.patch_embed(x)
        x = x.permute(0, 2, 1)
        x = self.embed(x)
        return x


class MLP(nn.Module):
    """Simple MLP with optional normalization and activation"""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim=None,
        norm_fn=nn.LayerNorm,
        act_fn=nn.GELU,
    ):
        super().__init__()
        norm_fn = norm_fn(hidden_dim) if norm_fn is not None else nn.Identity()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            norm_fn,
            act_fn(),
            nn.Linear(hidden_dim, output_dim or input_dim),
        )

    def forward(self, x):
        """
        x: (B*T, D)
        """
        return self.net(x)


def entity_set_chamfer(pred, target):
    """
    Symmetric set distance for entity tokens.

    pred: (..., K, D)
    target: (..., K, D)
    returns: (...,)
    """
    dist = torch.cdist(pred.float(), target.float(), p=2).square()
    pred_to_target = dist.min(dim=-1).values.mean(dim=-1)
    target_to_pred = dist.min(dim=-2).values.mean(dim=-1)
    return 0.5 * (pred_to_target + target_to_pred)


class WorldTokenizerLite(nn.Module):
    """Softly group patch embeddings into a fixed number of entity tokens."""

    def __init__(self, input_dim, num_tokens=6, temperature=1.0):
        super().__init__()
        self.num_tokens = num_tokens
        self.temperature = temperature
        self.queries = nn.Parameter(torch.randn(num_tokens, input_dim) * 0.02)
        self.key_proj = nn.Linear(input_dim, input_dim)
        self.value_proj = nn.Linear(input_dim, input_dim)
        self.out_proj = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, input_dim))

    def forward(self, patches):
        """
        patches: (B, N, D)
        returns:
            entity_tokens: (B, K, D)
            assignment: (B, N, K)
        """
        keys = F.normalize(self.key_proj(patches), dim=-1)
        queries = F.normalize(self.queries, dim=-1)
        logits = torch.einsum("bnd,kd->bnk", keys, queries)
        assignment = torch.softmax(logits / self.temperature, dim=-1)

        values = self.value_proj(patches)
        denom = assignment.sum(dim=1).clamp_min(1e-6).unsqueeze(-1)
        entity_tokens = torch.einsum("bnk,bnd->bkd", assignment, values) / denom
        entity_tokens = self.out_proj(entity_tokens)
        return entity_tokens, assignment


class TemporalSlotTokenizer(nn.Module):
    """Temporal Slot Attention tokenizer with learned init and previous-slot carry."""

    def __init__(
        self,
        input_dim,
        slot_dim=None,
        num_object_slots=3,
        num_register_slots=1,
        iters=3,
        hidden_dim=None,
        eps=1e-8,
        init_scale=0.02,
        sample_init=False,
        logit_scale_init=1.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.slot_dim = slot_dim or input_dim
        self.num_object_slots = num_object_slots
        self.num_register_slots = num_register_slots
        self.num_slots = num_object_slots + num_register_slots
        self.iters = iters
        self.eps = eps
        self.sample_init = sample_init

        hidden_dim = hidden_dim or max(input_dim, self.slot_dim)
        self.slots_mu = nn.Parameter(torch.randn(1, self.num_slots, self.slot_dim) * init_scale)
        self.slots_logsigma = nn.Parameter(
            torch.full((1, self.num_slots, self.slot_dim), math.log(init_scale)),
            requires_grad=sample_init,
        )
        self.logit_scale = nn.Parameter(torch.tensor(float(logit_scale_init)).log())

        self.norm_inputs = nn.LayerNorm(input_dim)
        self.norm_slots = nn.LayerNorm(self.slot_dim)
        self.norm_mlp = nn.LayerNorm(self.slot_dim)
        self.to_q = nn.Linear(self.slot_dim, self.slot_dim, bias=False)
        self.to_k = nn.Linear(input_dim, self.slot_dim, bias=False)
        self.to_v = nn.Linear(input_dim, self.slot_dim, bias=False)
        self.gru = nn.GRUCell(self.slot_dim, self.slot_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.slot_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.slot_dim),
        )

    def _initial_slots(self, batch_size, device, dtype):
        mu = self.slots_mu.expand(batch_size, -1, -1).to(device=device, dtype=dtype)
        if self.training and self.sample_init:
            sigma = self.slots_logsigma.exp().expand(batch_size, -1, -1).to(device=device, dtype=dtype)
            return mu + sigma * torch.randn_like(mu)
        return mu

    def _refine_frame(self, inputs, slots):
        """
        inputs: (B, N, D_in)
        slots: (B, K, D_slot)
        returns slots, assignment (B, N, K)
        """
        inputs = self.norm_inputs(inputs)
        k = self.to_k(inputs)
        v = self.to_v(inputs)
        scale = self.logit_scale.exp().clamp(0.1, 100.0) * (self.slot_dim ** -0.5)

        assignment = None
        for _ in range(self.iters):
            slots_prev = slots
            q = self.to_q(self.norm_slots(slots))
            logits = torch.einsum("bkd,bnd->bkn", q, k) * scale
            attn = logits.softmax(dim=1) + self.eps
            attn_norm = attn / attn.sum(dim=-1, keepdim=True).clamp_min(self.eps)
            updates = torch.einsum("bkn,bnd->bkd", attn_norm, v)

            slots = self.gru(
                updates.reshape(-1, self.slot_dim),
                slots_prev.reshape(-1, self.slot_dim),
            ).reshape_as(slots_prev)
            slots = slots + self.mlp(self.norm_mlp(slots))
            assignment = attn.transpose(1, 2)

        return slots, assignment

    def forward(self, patches):
        """
        patches: (B, T, N, D)
        returns:
            slots: (B, T, K, D_slot)
            assignment: (B, T, N, K)
        """
        B, T = patches.shape[:2]
        slots = self._initial_slots(B, patches.device, patches.dtype)
        all_slots = []
        all_assignment = []
        for t in range(T):
            slots, assignment = self._refine_frame(patches[:, t], slots)
            all_slots.append(slots)
            all_assignment.append(assignment)
        return torch.stack(all_slots, dim=1), torch.stack(all_assignment, dim=1)


class AdaptiveTemporalSlotTokenizer(TemporalSlotTokenizer):
    """Temporal Slot Attention with learned active gates for object slots."""

    def __init__(self, *args, gate_hidden_dim=None, min_gate=0.02, **kwargs):
        super().__init__(*args, **kwargs)
        gate_hidden_dim = gate_hidden_dim or self.slot_dim
        self.min_gate = min_gate
        self.gate_mlp = nn.Sequential(
            nn.LayerNorm(self.slot_dim + 2),
            nn.Linear(self.slot_dim + 2, gate_hidden_dim),
            nn.GELU(),
            nn.Linear(gate_hidden_dim, 1),
        )
        nn.init.constant_(self.gate_mlp[-1].bias, 0.5)

    def _straight_through_gate(self, prob):
        if not self.training:
            return prob
        hard = (prob >= 0.5).to(prob.dtype)
        return hard.detach() - prob.detach() + prob

    def _gate_from_slots(self, slots, assignment):
        object_slots = slots[:, : self.num_object_slots]
        object_assignment = assignment[:, :, : self.num_object_slots]
        occupancy = object_assignment.mean(dim=1)
        assignment_safe = object_assignment.clamp_min(self.eps)
        entropy = -(assignment_safe * assignment_safe.log()).sum(dim=1)
        gate_input = torch.cat([object_slots, occupancy[..., None], entropy[..., None]], dim=-1)
        gate_logits = self.gate_mlp(gate_input).squeeze(-1)
        gate_prob = torch.sigmoid(gate_logits).clamp(self.min_gate, 1.0 - self.min_gate)
        gate_hard = self._straight_through_gate(gate_prob)
        return gate_prob, gate_hard, gate_logits

    def _refine_frame(self, inputs, slots, slot_mask=None):
        """
        inputs: (B, N, D_in)
        slots: (B, K, D_slot)
        slot_mask: optional (B, K), added to slot competition as log(mask)
        """
        inputs = self.norm_inputs(inputs)
        k = self.to_k(inputs)
        v = self.to_v(inputs)
        scale = self.logit_scale.exp().clamp(0.1, 20.0) * (self.slot_dim ** -0.5)

        assignment = None
        for _ in range(self.iters):
            slots_prev = slots
            q = self.to_q(self.norm_slots(slots))
            logits = torch.einsum("bkd,bnd->bkn", q, k) * scale
            if slot_mask is not None:
                logits = logits + slot_mask.clamp_min(self.eps).log().unsqueeze(-1)
            attn = logits.softmax(dim=1).clamp_min(self.eps)
            attn_norm = attn / attn.sum(dim=-1, keepdim=True).clamp_min(self.eps)
            updates = torch.einsum("bkn,bnd->bkd", attn_norm, v)

            slots = self.gru(
                updates.reshape(-1, self.slot_dim),
                slots_prev.reshape(-1, self.slot_dim),
            ).reshape_as(slots_prev)
            slots = slots + self.mlp(self.norm_mlp(slots))
            assignment = attn.transpose(1, 2)

        return slots, assignment

    def forward(self, patches):
        """
        patches: (B, T, N, D)
        returns slots, assignment, object gate probability, straight-through gate, gate logits
        """
        B, T = patches.shape[:2]
        slots = self._initial_slots(B, patches.device, patches.dtype)
        all_slots = []
        all_assignment = []
        all_gate_prob = []
        all_gate_hard = []
        all_gate_logits = []
        for t in range(T):
            coarse_slots, coarse_assignment = self._refine_frame(patches[:, t], slots)
            gate_prob, gate_hard, gate_logits = self._gate_from_slots(
                coarse_slots, coarse_assignment
            )
            register_gate = torch.ones(
                B,
                self.num_register_slots,
                device=patches.device,
                dtype=patches.dtype,
            )
            slot_mask = torch.cat([gate_hard, register_gate], dim=-1)
            slots, assignment = self._refine_frame(patches[:, t], coarse_slots, slot_mask)
            all_slots.append(slots)
            all_assignment.append(assignment)
            all_gate_prob.append(gate_prob)
            all_gate_hard.append(gate_hard)
            all_gate_logits.append(gate_logits)
        return (
            torch.stack(all_slots, dim=1),
            torch.stack(all_assignment, dim=1),
            torch.stack(all_gate_prob, dim=1),
            torch.stack(all_gate_hard, dim=1),
            torch.stack(all_gate_logits, dim=1),
        )


class SlotFeatureDecoder(nn.Module):
    """Decode slots into dense teacher patch features with per-slot masks."""

    def __init__(
        self,
        slot_dim,
        output_dim,
        num_patches,
        hidden_dim=None,
    ):
        super().__init__()
        hidden_dim = hidden_dim or max(slot_dim, output_dim)
        self.num_patches = num_patches
        self.pos_embedding = nn.Parameter(torch.randn(1, 1, num_patches, 1, slot_dim) * 0.02)
        self.decoder = nn.Sequential(
            nn.LayerNorm(slot_dim),
            nn.Linear(slot_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim + 1),
        )

    def forward(self, slots):
        """
        slots: (B, T, K, D)
        returns:
            recon: (B, T, N, output_dim)
            masks: (B, T, N, K)
        """
        B, T, K, D = slots.shape
        x = slots[:, :, None, :, :] + self.pos_embedding[:, :, : self.num_patches]
        decoded = self.decoder(x)
        feat, mask_logits = decoded[..., :-1], decoded[..., -1]
        masks = mask_logits.softmax(dim=-1)
        recon = (feat * masks.unsqueeze(-1)).sum(dim=-2)
        return recon, masks


class SlotConditionedPatchDecoder(nn.Module):
    """Decode global-conditioned slots into absolute and delta patch feature maps."""

    def __init__(
        self,
        slot_dim,
        global_dim,
        output_dim,
        num_patches,
        hidden_dim=None,
        global_bias_scale=0.1,
        eps=1e-6,
    ):
        super().__init__()
        hidden_dim = hidden_dim or max(slot_dim, output_dim)
        self.num_patches = num_patches
        self.global_bias_scale = global_bias_scale
        self.eps = eps
        self.pos_embedding = nn.Parameter(torch.randn(1, 1, num_patches, 1, slot_dim) * 0.02)
        self.global_bias = nn.Sequential(
            nn.LayerNorm(global_dim),
            nn.Linear(global_dim, slot_dim),
            nn.Tanh(),
        )
        self.decoder = nn.Sequential(
            nn.LayerNorm(slot_dim),
            nn.Linear(slot_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * output_dim + 1),
        )

    def forward(self, global_token, slots, object_gate=None):
        """
        global_token: (B, T, Dg)
        slots: (B, T, K, Ds)
        object_gate: optional (B, T, K_object)
        returns recon, delta, masks
        """
        B, T, K, _ = slots.shape
        bias = self.global_bias(global_token)[:, :, None, None, :] * self.global_bias_scale
        x = slots[:, :, None, :, :] + self.pos_embedding[:, :, : self.num_patches] + bias
        decoded = self.decoder(x)
        feat, delta, mask_logits = (
            decoded[..., : decoded.size(-1) // 2],
            decoded[..., decoded.size(-1) // 2 : -1],
            decoded[..., -1],
        )
        if object_gate is not None:
            if object_gate.size(-1) < K:
                register_gate = torch.ones(
                    *object_gate.shape[:-1],
                    K - object_gate.size(-1),
                    device=object_gate.device,
                    dtype=object_gate.dtype,
                )
                gate = torch.cat([object_gate, register_gate], dim=-1)
            else:
                gate = object_gate[..., :K]
            mask_logits = mask_logits + gate.clamp_min(self.eps).log().unsqueeze(2)
        masks = mask_logits.softmax(dim=-1)
        recon = (feat * masks.unsqueeze(-1)).sum(dim=-2)
        delta_recon = (delta * masks.unsqueeze(-1)).sum(dim=-2)
        return recon, delta_recon, masks


class FactorizedSlotPredictor(nn.Module):
    """Slot predictor with set mixing inside each frame and causal temporal dynamics."""

    def __init__(
        self,
        *,
        num_frames,
        num_slots,
        depth,
        heads,
        mlp_dim,
        input_dim,
        hidden_dim,
        output_dim=None,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
    ):
        super().__init__()
        self.num_slots = num_slots
        output_dim = output_dim or input_dim
        self.time_pos_embedding = nn.Parameter(torch.randn(1, num_frames, 1, input_dim) * 0.02)
        self.slot_pos_embedding = nn.Parameter(torch.randn(1, 1, num_slots, input_dim) * 0.02)
        self.dropout = nn.Dropout(emb_dropout)
        self.set_mixer = nn.Sequential(
            nn.LayerNorm(input_dim * 2),
            nn.Linear(input_dim * 2, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, input_dim),
        )
        self.temporal = Transformer(
            input_dim,
            hidden_dim,
            output_dim,
            depth,
            heads,
            dim_head,
            mlp_dim,
            dropout,
            block_class=ConditionalBlock,
        )

    def forward(self, x, c):
        """
        x: (B, T, K, D)
        c: (B, T, D_action)
        """
        B, T, K, D = x.shape
        if K != self.num_slots:
            raise ValueError(f"Expected {self.num_slots} slots, got {K}.")

        x = x + self.time_pos_embedding[:, :T] + self.slot_pos_embedding
        x = self.dropout(x)
        frame_context = x.mean(dim=2, keepdim=True).expand_as(x)
        x = x + self.set_mixer(torch.cat([x, frame_context], dim=-1))

        x = rearrange(x, "b t k d -> (b k) t d")
        c = c[:, :, None, :].expand(B, T, K, -1)
        c = rearrange(c, "b t k d -> (b k) t d")
        x = self.temporal(x, c)
        return rearrange(x, "(b k) t d -> b t k d", b=B, k=K)


class TokenARPredictor(nn.Module):
    """Autoregressive predictor over frame tokens flattened as a temporal sequence."""

    def __init__(
        self,
        *,
        num_frames,
        num_tokens,
        depth,
        heads,
        mlp_dim,
        input_dim,
        hidden_dim,
        output_dim=None,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.time_pos_embedding = nn.Parameter(torch.randn(1, num_frames, 1, input_dim))
        self.token_pos_embedding = nn.Parameter(torch.randn(1, 1, num_tokens, input_dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(
            input_dim,
            hidden_dim,
            output_dim or input_dim,
            depth,
            heads,
            dim_head,
            mlp_dim,
            dropout,
            block_class=ConditionalBlock,
        )

    def forward(self, x, c):
        """
        x: (B, T, M, D)
        c: (B, T, D)
        """
        B, T, M, D = x.shape
        if M != self.num_tokens:
            raise ValueError(f"Expected {self.num_tokens} tokens, got {M}.")

        x = x + self.time_pos_embedding[:, :T] + self.token_pos_embedding
        x = self.dropout(x)
        c = c[:, :, None, :].expand(B, T, M, -1)

        x = rearrange(x, "b t m d -> b (t m) d")
        c = rearrange(c, "b t m d -> b (t m) d")
        x = self.transformer(x, c)
        return rearrange(x, "b (t m) d -> b t m d", t=T, m=M)


class ARPredictor(nn.Module):
    """Autoregressive predictor for next-step embedding prediction."""

    def __init__(
        self,
        *,
        num_frames,
        depth,
        heads,
        mlp_dim,
        input_dim,
        hidden_dim,
        output_dim=None,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
    ):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, input_dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(
            input_dim,
            hidden_dim,
            output_dim or input_dim,
            depth,
            heads,
            dim_head,
            mlp_dim,
            dropout,
            block_class=ConditionalBlock,
        )

    def forward(self, x, c):
        """
        x: (B, T, d)
        c: (B, T, act_dim)
        """
        T = x.size(1)
        x = x + self.pos_embedding[:, :T]
        x = self.dropout(x)
        x = self.transformer(x, c)
        return x
