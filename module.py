import math
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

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
        compute_dtype = proj.dtype if proj.is_cuda and proj.is_floating_point() else torch.float32
        if compute_dtype == torch.float64:
            compute_dtype = torch.float32
        eps = torch.finfo(compute_dtype).eps
        proj = torch.nan_to_num(
            proj.to(dtype=compute_dtype),
            nan=0.0,
            posinf=1e4,
            neginf=-1e4,
        ).clamp(-1e4, 1e4)
        t = self.t.to(device=proj.device, dtype=compute_dtype)
        phi = self.phi.to(device=proj.device, dtype=compute_dtype)
        weights = self.weights.to(device=proj.device, dtype=compute_dtype)
        # sample random projections
        A = torch.randn(
            proj.size(-1),
            self.num_proj,
            device=proj.device,
            dtype=compute_dtype,
        )
        A = A.div_(A.norm(p=2, dim=0).clamp_min(eps))
        # compute the epps-pulley statistic
        x_t = (proj @ A).unsqueeze(-1) * t
        err = (x_t.cos().mean(-3) - phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ weights) * proj.size(-2)
        return torch.nan_to_num(statistic.mean(), nan=0.0, posinf=1e4, neginf=1e4) # average over projections and time
    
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


class FeatureAdaptor(nn.Module):
    """Map frozen visual features into the trainable world-model latent space."""

    def __init__(self, input_dim, output_dim, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, x):
        return self.net(x)


class NonCausalSelfAttention(nn.Module):
    """Self-attention for unordered image/adaptor tokens."""

    def __init__(self, dim, heads=6, dim_head=32, dropout=0.0):
        super().__init__()
        inner_dim = heads * dim_head
        self.heads = int(heads)
        self.dim_head = int(dim_head)
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )
        self.dropout = float(dropout)

    def forward(self, x):
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (
            rearrange(t, "b n (h d) -> b h n d", h=self.heads)
            for t in qkv
        )
        drop = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=False)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class NonCausalTransformerBlock(nn.Module):
    """Non-causal transformer block for visual token adaptation."""

    def __init__(self, dim, heads=6, dim_head=32, mlp_dim=None, dropout=0.0):
        super().__init__()
        mlp_dim = mlp_dim or dim * 4
        self.attn = NonCausalSelfAttention(
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
        )
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x


class ConceptQueryTransformerAdaptor(nn.Module):
    """Adapt EUPE cls/patch tokens with global, concept-query, and patch interaction."""

    def __init__(
        self,
        *,
        input_dim,
        world_dim=192,
        num_concept_tokens,
        num_patches=None,
        depth=6,
        heads=6,
        dim_head=32,
        mlp_ratio=4.0,
        dropout=0.0,
        emb_dropout=0.0,
        residual_scale_init=0.1,
        concept_init_scale=1.0,
        use_concept_queries=True,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.world_dim = int(world_dim)
        self.num_concept_tokens = int(num_concept_tokens)
        self.num_patches = None if num_patches is None else int(num_patches)
        if self.num_concept_tokens <= 0:
            raise ValueError("Concept adaptor requires at least one concept token.")
        if not use_concept_queries:
            raise ValueError("WT-LeWM v2.3 currently requires concept query tokens.")

        self.cls_proj = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, self.world_dim),
            nn.LayerNorm(self.world_dim),
        )
        self.patch_proj = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, self.world_dim),
            nn.LayerNorm(self.world_dim),
        )
        concept_tokens = torch.empty(self.num_concept_tokens, self.world_dim)
        nn.init.orthogonal_(concept_tokens)
        self.concept_tokens = nn.Parameter(
            concept_tokens.mul(float(concept_init_scale)).unsqueeze(0)
        )
        self.global_token_bias = nn.Parameter(torch.zeros(1, 1, self.world_dim))
        if self.num_patches is None:
            self.patch_pos_embedding = None
        else:
            self.patch_pos_embedding = nn.Parameter(
                torch.randn(1, self.num_patches, self.world_dim) * 0.02
            )
        mlp_dim = int(round(self.world_dim * float(mlp_ratio)))
        self.blocks = nn.ModuleList(
            [
                NonCausalTransformerBlock(
                    dim=self.world_dim,
                    heads=heads,
                    dim_head=dim_head,
                    mlp_dim=mlp_dim,
                    dropout=dropout,
                )
                for _ in range(int(depth))
            ]
        )
        self.out_norm = nn.LayerNorm(self.world_dim)
        self.emb_dropout = nn.Dropout(float(emb_dropout))
        self.res_scale = nn.Parameter(torch.tensor(float(residual_scale_init)))

    def forward(self, raw_cls, raw_patches):
        """
        raw_cls: (B, D_e)
        raw_patches: (B, N, D_e)
        returns global_init, patch_features, concept_seeds, diagnostics
        """
        if raw_cls.ndim != 2 or raw_patches.ndim != 3:
            raise ValueError(
                "Concept adaptor expects raw_cls=(B,D) and raw_patches=(B,N,D), "
                f"got {tuple(raw_cls.shape)} and {tuple(raw_patches.shape)}."
            )
        B, N = raw_patches.shape[:2]
        if self.num_patches is not None and N != self.num_patches:
            raise ValueError(f"Expected {self.num_patches} EUPE patches, got {N}.")

        global0 = self.cls_proj(raw_cls)[:, None, :] + self.global_token_bias
        patches0 = self.patch_proj(raw_patches)
        if self.patch_pos_embedding is not None:
            patches0 = patches0 + self.patch_pos_embedding[:, :N].to(
                device=patches0.device,
                dtype=patches0.dtype,
            )
        concepts0 = self.concept_tokens.expand(B, -1, -1).to(
            device=patches0.device,
            dtype=patches0.dtype,
        )
        tokens0 = torch.cat([global0, concepts0, patches0], dim=1)
        x = self.emb_dropout(tokens0)
        for block in self.blocks:
            x = block(x)
        delta = self.out_norm(x)
        res_scale = self.res_scale.tanh().to(dtype=tokens0.dtype)
        tokens = tokens0 + res_scale * delta

        global_init = tokens[:, 0]
        concept_seeds = tokens[:, 1 : 1 + self.num_concept_tokens]
        patch_features = tokens[:, 1 + self.num_concept_tokens :]
        diagnostics = {
            "adaptor_res_scale_metric": res_scale.detach().float(),
            "adaptor_output_norm_mean_metric": tokens.detach().float().norm(dim=-1).mean(),
            "adaptor_output_norm_std_metric": tokens.detach().float().norm(dim=-1).std(),
            "patch_feature_drift_metric": (
                patch_features.detach().float() - patches0.detach().float()
            ).pow(2).mean(),
            "raw_eupe_to_adapted_cosine_metric": F.cosine_similarity(
                patch_features.detach().float(),
                patches0.detach().float(),
                dim=-1,
            ).mean(),
        }
        return global_init, patch_features, concept_seeds, diagnostics


class LoRAQKVLinear(nn.Module):
    """LoRA adapter for a combined qkv projection, targeting q and/or v slices."""

    def __init__(self, base, rank=4, alpha=8.0, dropout=0.0, targets=("q", "v")):
        super().__init__()
        if base.out_features % 3 != 0:
            raise ValueError(f"Expected combined qkv out_features divisible by 3, got {base.out_features}.")
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.qkv_dim = base.out_features // 3
        self.rank = int(rank)
        if self.rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}.")
        self.scaling = float(alpha) / float(self.rank)
        self.targets = set(targets)
        self.dropout = nn.Dropout(float(dropout))
        self.active = False

        for param in self.base.parameters():
            param.requires_grad_(False)

        if "q" in self.targets:
            self.q_A = nn.Parameter(torch.empty(self.rank, self.in_features))
            self.q_B = nn.Parameter(torch.zeros(self.qkv_dim, self.rank))
        else:
            self.register_parameter("q_A", None)
            self.register_parameter("q_B", None)
        if "v" in self.targets:
            self.v_A = nn.Parameter(torch.empty(self.rank, self.in_features))
            self.v_B = nn.Parameter(torch.zeros(self.qkv_dim, self.rank))
        else:
            self.register_parameter("v_A", None)
            self.register_parameter("v_B", None)
        self.reset_parameters()

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def reset_parameters(self):
        if self.q_A is not None:
            nn.init.kaiming_uniform_(self.q_A, a=math.sqrt(5))
            nn.init.zeros_(self.q_B)
        if self.v_A is not None:
            nn.init.kaiming_uniform_(self.v_A, a=math.sqrt(5))
            nn.init.zeros_(self.v_B)

    def set_active(self, active: bool):
        self.active = bool(active)

    def _lora_delta(self, x, A, B):
        x = self.dropout(x)
        A = A.to(device=x.device, dtype=x.dtype)
        B = B.to(device=x.device, dtype=x.dtype)
        return F.linear(F.linear(x, A), B) * self.scaling

    def forward(self, x):
        out = self.base(x)
        if not self.active:
            return out

        deltas = []
        if self.q_A is not None:
            deltas.append(self._lora_delta(x, self.q_A, self.q_B))
        else:
            deltas.append(torch.zeros(*out.shape[:-1], self.qkv_dim, device=out.device, dtype=out.dtype))
        deltas.append(torch.zeros(*out.shape[:-1], self.qkv_dim, device=out.device, dtype=out.dtype))
        if self.v_A is not None:
            deltas.append(self._lora_delta(x, self.v_A, self.v_B))
        else:
            deltas.append(torch.zeros(*out.shape[:-1], self.qkv_dim, device=out.device, dtype=out.dtype))
        return out + torch.cat(deltas, dim=-1)


class EUPEViTWrapper(nn.Module):
    """EUPE ViT wrapper with a HuggingFace-ViT-like last_hidden_state output."""

    def __init__(
        self,
        repo_dir="third_party/EUPE",
        backbone="eupe_vitt16",
        pretrained=True,
        weights="LVD1689M",
        freeze=True,
        check_hash=False,
        lora_enabled=False,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        lora_layers="last_4",
        lora_targets=("q", "v"),
    ):
        super().__init__()
        repo_path = Path(repo_dir).expanduser().resolve()
        if not repo_path.exists():
            raise FileNotFoundError(f"EUPE repo_dir does not exist: {repo_path}")
        if str(repo_path) not in sys.path:
            sys.path.insert(0, str(repo_path))

        from eupe.hub import backbones as eupe_backbones

        if not hasattr(eupe_backbones, backbone):
            raise ValueError(f"Unknown EUPE backbone={backbone}")
        weights_arg = weights
        if isinstance(weights, str):
            key = weights.upper()
            if hasattr(eupe_backbones.Weights, key):
                weights_arg = getattr(eupe_backbones.Weights, key)
        factory = getattr(eupe_backbones, backbone)
        self.eupe = factory(
            pretrained=bool(pretrained),
            weights=weights_arg,
            check_hash=bool(check_hash),
        )
        hidden_size = int(getattr(self.eupe, "embed_dim", getattr(self.eupe, "num_features", 0)))
        if hidden_size <= 0:
            raise ValueError("Could not infer EUPE hidden size.")
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.freeze = bool(freeze)
        for param in self.eupe.parameters():
            param.requires_grad_(not self.freeze)
        self.lora_modules = nn.ModuleList()
        if lora_enabled:
            self._install_lora(
                layers=lora_layers,
                rank=lora_rank,
                alpha=lora_alpha,
                dropout=lora_dropout,
                targets=lora_targets,
            )
        self.set_lora_active(False)
        if self.freeze:
            self.eupe.eval()

    def _parse_lora_layers(self, layers):
        total = len(getattr(self.eupe, "blocks", []))
        if total <= 0:
            raise ValueError("EUPE model does not expose transformer blocks for LoRA.")
        if layers in {None, "none"}:
            return []
        if layers == "all":
            return list(range(total))
        if isinstance(layers, str) and layers.startswith("last_"):
            n = int(layers.split("_", 1)[1])
            return list(range(max(0, total - n), total))
        if isinstance(layers, int):
            return list(range(max(0, total - int(layers)), total))
        return [int(layer) for layer in layers]

    def _install_lora(self, *, layers, rank, alpha, dropout, targets):
        target_layers = set(self._parse_lora_layers(layers))
        for idx, block in enumerate(self.eupe.blocks):
            if idx not in target_layers:
                continue
            base_qkv = block.attn.qkv
            wrapped = LoRAQKVLinear(
                base_qkv,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                targets=tuple(targets),
            )
            block.attn.qkv = wrapped
            self.lora_modules.append(wrapped)
        if len(self.lora_modules) == 0:
            raise ValueError(f"LoRA enabled but no layers matched layers={layers}.")

    def set_lora_active(self, active: bool):
        active = bool(active)
        for module in self.lora_modules:
            module.set_active(active)
        self.lora_active = active and len(self.lora_modules) > 0

    def lora_parameter_count(self):
        return sum(
            p.numel()
            for module in self.lora_modules
            for name, p in module.named_parameters()
            if not name.startswith("base.")
        )

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.eupe.eval()
        return self

    def forward(self, x, interpolate_pos_encoding=True):
        del interpolate_pos_encoding
        context = torch.no_grad() if self.freeze and not self.lora_active else nullcontext()
        with context:
            out = self.eupe.forward_features(x)
            cls = out["x_norm_clstoken"]
            patches = out["x_norm_patchtokens"]
            hidden = torch.cat([cls[:, None], patches], dim=1)
        return SimpleNamespace(last_hidden_state=hidden)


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

    def __init__(
        self,
        *args,
        gate_hidden_dim=None,
        min_gate=0.02,
        slot_id_embedding=None,
        slot_id_strength=0.0,
        external_init_mix=0.5,
        hard_gate=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        gate_hidden_dim = gate_hidden_dim or self.slot_dim
        if not 0.0 <= float(min_gate) < 0.5:
            raise ValueError(f"min_gate must be in [0, 0.5), got {min_gate}.")
        self.min_gate = float(min_gate)
        self.hard_gate = bool(hard_gate)
        self.slot_id_strength = float(slot_id_strength)
        self.external_init_mix = float(external_init_mix)
        if not 0.0 <= self.external_init_mix <= 1.0:
            raise ValueError(
                f"external_init_mix must be in [0, 1], got {external_init_mix}."
            )
        if slot_id_embedding is None:
            self.slot_id_embedding = nn.Parameter(
                torch.randn(1, self.num_slots, self.slot_dim) * 0.02
            )
        else:
            self.slot_id_embedding = slot_id_embedding
        self.gate_mlp = nn.Sequential(
            nn.LayerNorm(2 * self.slot_dim + 2),
            nn.Linear(2 * self.slot_dim + 2, gate_hidden_dim),
            nn.GELU(),
            nn.Linear(gate_hidden_dim, 1),
        )
        nn.init.constant_(self.gate_mlp[-1].bias, 0.5)

    def _slot_id(self, batch_size, device, dtype):
        return self.slot_id_embedding.expand(batch_size, -1, -1).to(device=device, dtype=dtype)

    def _initial_slots(self, batch_size, device, dtype):
        slots = super()._initial_slots(batch_size, device, dtype)
        if self.slot_id_strength == 0.0:
            return slots
        return slots + self.slot_id_strength * self._slot_id(batch_size, device, dtype)

    def _straight_through_gate(self, prob):
        if not self.hard_gate:
            return prob
        hard = (prob >= 0.5).to(prob.dtype)
        if not self.training:
            return hard
        return hard.detach() - prob.detach() + prob

    def _gate_from_slots(self, slots, assignment):
        slot_id = self._slot_id(slots.size(0), slots.device, slots.dtype)
        object_slots = slots[:, : self.num_object_slots]
        object_id = slot_id[:, : self.num_object_slots]
        object_assignment = assignment[:, :, : self.num_object_slots]
        occupancy = object_assignment.mean(dim=1)
        assignment_safe = object_assignment.clamp_min(self.eps)
        entropy = -(assignment_safe * assignment_safe.log()).sum(dim=1)
        gate_input = torch.cat(
            [object_slots, object_id, occupancy[..., None], entropy[..., None]],
            dim=-1,
        )
        gate_logits = self.gate_mlp(gate_input).squeeze(-1)
        gate_raw = torch.sigmoid(gate_logits)
        gate_prob = self.min_gate + (1.0 - 2.0 * self.min_gate) * gate_raw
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
            q_input = slots
            if self.slot_id_strength != 0.0:
                q_input = q_input + self.slot_id_strength * self._slot_id(
                    slots.size(0), slots.device, slots.dtype
                )
            q = self.to_q(self.norm_slots(q_input))
            logits = torch.einsum("bkd,bnd->bkn", q, k) * scale
            if slot_mask is not None:
                logits = logits + slot_mask.clamp_min(self.eps).log().unsqueeze(-1)
            attn = logits.softmax(dim=1).clamp_min(self.eps)
            attn_norm = attn / attn.sum(dim=-1, keepdim=True).clamp_min(self.eps)
            updates = torch.einsum("bkn,bnd->bkd", attn_norm, v)

            updated_slots = self.gru(
                updates.reshape(-1, self.slot_dim),
                slots_prev.reshape(-1, self.slot_dim),
            ).reshape_as(slots_prev)
            updated_slots = updated_slots + self.mlp(self.norm_mlp(updated_slots))
            if slot_mask is not None:
                slot_mask_f = slot_mask[..., None].to(device=slots_prev.device, dtype=slots_prev.dtype)
                slots = slot_mask_f * updated_slots + (1.0 - slot_mask_f) * slots_prev
            else:
                slots = updated_slots
            assignment = attn.transpose(1, 2)

        return slots, assignment

    def _external_slots(self, init_slots, prev_slots, frame_idx):
        if init_slots is None:
            return prev_slots
        if init_slots.ndim == 4:
            frame_init = init_slots[:, frame_idx]
        elif init_slots.ndim == 3:
            frame_init = init_slots
        else:
            raise ValueError(
                "init_slots must have shape (B,T,K,D) or (B,K,D), "
                f"got {tuple(init_slots.shape)}."
            )
        if frame_init.shape != prev_slots.shape:
            raise ValueError(
                f"init_slots frame shape {tuple(frame_init.shape)} does not match "
                f"slot shape {tuple(prev_slots.shape)}."
            )
        frame_init = frame_init.to(device=prev_slots.device, dtype=prev_slots.dtype)
        if self.slot_id_strength != 0.0:
            frame_init = frame_init + self.slot_id_strength * self._slot_id(
                prev_slots.size(0), prev_slots.device, prev_slots.dtype
            )
        if frame_idx == 0:
            return frame_init
        beta = self.external_init_mix
        return beta * prev_slots + (1.0 - beta) * frame_init

    def forward(self, patches, init_slots=None):
        """
        patches: (B, T, N, D)
        init_slots: optional image-conditioned concept seeds, (B, T, K, D) or (B, K, D)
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
            slots = self._external_slots(init_slots, slots, t)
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
        slot_id_embedding=None,
        slot_id_strength=0.0,
        eps=1e-6,
    ):
        super().__init__()
        hidden_dim = hidden_dim or max(slot_dim, output_dim)
        self.num_patches = num_patches
        self.global_bias_scale = global_bias_scale
        self.slot_id_strength = float(slot_id_strength)
        self.eps = eps
        object.__setattr__(self, "_slot_id_embedding_ref", slot_id_embedding)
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
        slot_id_embedding = getattr(self, "_slot_id_embedding_ref", None)
        if slot_id_embedding is not None and self.slot_id_strength != 0.0:
            slot_id = slot_id_embedding[:, :K].to(device=slots.device, dtype=slots.dtype)
            x = x + self.slot_id_strength * slot_id[:, None, None, :, :]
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
        slot_id_embedding=None,
        slot_id_strength=0.0,
    ):
        super().__init__()
        self.num_slots = num_slots
        object.__setattr__(self, "_slot_id_embedding_ref", slot_id_embedding)
        self.slot_id_strength = float(slot_id_strength)
        output_dim = output_dim or input_dim
        self.time_pos_embedding = nn.Parameter(torch.randn(1, num_frames, 1, input_dim) * 0.02)
        if slot_id_embedding is None:
            self.slot_pos_embedding = nn.Parameter(torch.randn(1, 1, num_slots, input_dim) * 0.02)
            self.global_id_embedding = None
        else:
            self.slot_pos_embedding = None
            self.global_id_embedding = nn.Parameter(torch.randn(1, 1, input_dim) * 0.02)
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

        x = x + self.time_pos_embedding[:, :T]
        slot_id_embedding = getattr(self, "_slot_id_embedding_ref", None)
        if slot_id_embedding is None:
            x = x + self.slot_pos_embedding
        else:
            if K != slot_id_embedding.size(1) + 1:
                raise ValueError(
                    "Shared slot_id_embedding predictor expects global token plus "
                    f"{slot_id_embedding.size(1)} slots, got {K} tokens."
                )
            slot_id = slot_id_embedding.to(device=x.device, dtype=x.dtype)
            global_id = self.global_id_embedding.to(device=x.device, dtype=x.dtype)
            token_id = torch.cat([global_id, slot_id], dim=1)[:, None]
            x = x + self.slot_id_strength * token_id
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
