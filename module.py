import math
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint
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

    def forward(self, raw_cls, raw_patches, *, return_diagnostics: bool = True):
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


class QFormerQueryTokenizer(nn.Module):
    """Use adaptor query tokens directly as world tokens, without slot attention."""

    uses_gates = False

    def __init__(
        self,
        *,
        input_dim,
        slot_dim,
        num_object_slots,
        num_register_slots=0,
        slot_id_embedding=None,
        assignment_temperature=1.0,
        refine_queries=True,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.slot_dim = int(slot_dim)
        self.num_object_slots = int(num_object_slots)
        self.num_register_slots = int(num_register_slots)
        self.num_slots = self.num_object_slots + self.num_register_slots
        if self.num_slots <= 0:
            raise ValueError("QFormerQueryTokenizer requires at least one query token.")
        self.min_gate = 0.0
        self.slot_id_strength = 0.0
        self.assignment_temperature = max(float(assignment_temperature), 1e-6)
        if slot_id_embedding is None:
            self.slot_id_embedding = nn.Parameter(
                torch.randn(1, self.num_slots, self.slot_dim) * 0.02
            )
        else:
            self.slot_id_embedding = slot_id_embedding
        self.patch_norm = nn.LayerNorm(self.input_dim, elementwise_affine=False)
        self.slot_norm = nn.LayerNorm(self.slot_dim, elementwise_affine=False)
        self.patch_to_slot = (
            nn.Linear(self.input_dim, self.slot_dim)
            if self.input_dim != self.slot_dim
            else nn.Identity()
        )
        self.query_refine = (
            nn.Sequential(
                nn.LayerNorm(self.slot_dim),
                nn.Linear(self.slot_dim, 4 * self.slot_dim),
                nn.GELU(),
                nn.Linear(4 * self.slot_dim, self.slot_dim),
            )
            if refine_queries
            else nn.Identity()
        )

    def _base_queries(self, batch_size, device, dtype):
        return self.slot_id_embedding.expand(batch_size, -1, -1).to(device=device, dtype=dtype)

    def forward(self, patches, init_slots=None):
        """
        patches: (B, T, N, D)
        init_slots: optional adaptor query tokens, (B, T, K, D)
        returns query tokens plus diagnostic patch-to-query assignment.
        """
        B, T, N, _ = patches.shape
        if init_slots is None:
            slots = self._base_queries(B, patches.device, patches.dtype)[:, None].expand(B, T, -1, -1)
        else:
            if init_slots.ndim != 4:
                raise ValueError(
                    "QFormerQueryTokenizer expects init_slots=(B,T,K,D), "
                    f"got {tuple(init_slots.shape)}."
                )
            slots = init_slots.to(device=patches.device, dtype=patches.dtype)
        if slots.shape[:3] != (B, T, self.num_slots):
            raise ValueError(
                f"Expected query tokens with shape (B,T,{self.num_slots},D), "
                f"got {tuple(slots.shape)}."
            )
        slots = slots + self.query_refine(slots)
        patch_proj = self.patch_to_slot(self.patch_norm(patches))
        slot_proj = self.slot_norm(slots)
        logits = torch.einsum("btnd,btkd->btnk", patch_proj, slot_proj)
        logits = logits / math.sqrt(float(self.slot_dim)) / self.assignment_temperature
        assignment = logits.softmax(dim=-1)
        object_gate = torch.ones(
            B,
            T,
            self.num_object_slots,
            device=patches.device,
            dtype=patches.dtype,
        )
        gate_logits = torch.zeros_like(object_gate)
        return slots, assignment, object_gate, object_gate, gate_logits


class ConceptQueryStateBuilder(nn.Module):
    """Build fixed-index query state from adaptor query seeds.

    This is the slim v2.4 query path: adaptor owns query identity and image
    interaction; this module only refines query seeds and emits diagnostics in
    the legacy slot-tokenizer return format.
    """

    uses_gates = False

    def __init__(
        self,
        *,
        input_dim,
        query_dim,
        num_queries,
        assignment_temperature=1.0,
        refine_queries=True,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.slot_dim = int(query_dim)
        self.num_object_slots = int(num_queries)
        self.num_register_slots = 0
        self.num_slots = self.num_object_slots
        if self.num_slots <= 0:
            raise ValueError("ConceptQueryStateBuilder requires at least one query token.")
        self.min_gate = 0.0
        self.slot_id_strength = 0.0
        self.assignment_temperature = max(float(assignment_temperature), 1e-6)
        self.patch_norm = nn.LayerNorm(self.input_dim, elementwise_affine=False)
        self.query_norm = nn.LayerNorm(self.slot_dim, elementwise_affine=False)
        self.patch_to_query = (
            nn.Linear(self.input_dim, self.slot_dim)
            if self.input_dim != self.slot_dim
            else nn.Identity()
        )
        self.query_refine = (
            nn.Sequential(
                nn.LayerNorm(self.slot_dim),
                nn.Linear(self.slot_dim, 4 * self.slot_dim),
                nn.GELU(),
                nn.Linear(4 * self.slot_dim, self.slot_dim),
            )
            if refine_queries
            else nn.Identity()
        )

    def forward(self, patches, init_slots=None):
        """
        patches: (B, T, N, D)
        init_slots: adaptor query seeds, (B, T, K, D)
        returns query tokens plus diagnostic patch-to-query assignment.
        """
        if init_slots is None:
            raise ValueError(
                "ConceptQueryStateBuilder requires adaptor query seeds; "
                "got init_slots=None."
            )
        B, T, N, _ = patches.shape
        if init_slots.ndim != 4:
            raise ValueError(
                "ConceptQueryStateBuilder expects init_slots=(B,T,K,D), "
                f"got {tuple(init_slots.shape)}."
            )
        queries = init_slots.to(device=patches.device, dtype=patches.dtype)
        if queries.shape[:3] != (B, T, self.num_slots):
            raise ValueError(
                f"Expected query tokens with shape (B,T,{self.num_slots},D), "
                f"got {tuple(queries.shape)}."
            )
        queries = queries + self.query_refine(queries)
        patch_proj = self.patch_to_query(self.patch_norm(patches))
        query_proj = self.query_norm(queries)
        logits = torch.einsum("btnd,btkd->btnk", patch_proj, query_proj)
        logits = logits / math.sqrt(float(self.slot_dim)) / self.assignment_temperature
        assignment = logits.softmax(dim=-1)
        query_gate = torch.ones(
            B,
            T,
            self.num_object_slots,
            device=patches.device,
            dtype=patches.dtype,
        )
        gate_logits = torch.zeros_like(query_gate)
        return queries, assignment, query_gate, query_gate, gate_logits


class PatchBasisTransformerAdaptor(nn.Module):
    """Adapt visual cls/patch tokens into a contextual patch basis for APT."""

    def __init__(
        self,
        *,
        input_dim,
        world_dim=192,
        num_patches=None,
        depth=4,
        heads=6,
        dim_head=32,
        mlp_ratio=4.0,
        dropout=0.0,
        emb_dropout=0.0,
        residual_scale_init=0.1,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.world_dim = int(world_dim)
        self.num_patches = None if num_patches is None else int(num_patches)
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

    def forward(self, raw_cls, raw_patches, *, return_diagnostics: bool = True):
        """
        raw_cls: (B, D_enc)
        raw_patches: (B, N, D_enc)
        returns global_context, patch_basis, diagnostics
        """
        if raw_cls.ndim != 2 or raw_patches.ndim != 3:
            raise ValueError(
                "PatchBasisTransformerAdaptor expects raw_cls=(B,D) and "
                f"raw_patches=(B,N,D), got {tuple(raw_cls.shape)} and "
                f"{tuple(raw_patches.shape)}."
            )
        B, N = raw_patches.shape[:2]
        if self.num_patches is not None and N != self.num_patches:
            raise ValueError(f"Expected {self.num_patches} patches, got {N}.")

        global0 = self.cls_proj(raw_cls)[:, None, :]
        patches0 = self.patch_proj(raw_patches)
        if self.patch_pos_embedding is not None:
            patches0 = patches0 + self.patch_pos_embedding[:, :N].to(
                device=patches0.device,
                dtype=patches0.dtype,
            )
        tokens0 = torch.cat([global0, patches0], dim=1)
        x = self.emb_dropout(tokens0)
        for block in self.blocks:
            x = block(x)
        delta = self.out_norm(x)
        res_scale = self.res_scale.tanh().to(dtype=tokens0.dtype)
        tokens = tokens0 + res_scale * delta
        global_context = tokens[:, 0]
        patch_basis = tokens[:, 1:]
        diagnostics = {}
        if return_diagnostics:
            diagnostics = {
                "patch_basis_res_scale_metric": res_scale.detach().float(),
                "patch_basis_norm_mean_metric": patch_basis.detach().float().norm(dim=-1).mean(),
                "patch_basis_norm_std_metric": patch_basis.detach().float().norm(dim=-1).std(),
                "patch_basis_drift_metric": (
                    patch_basis.detach().float() - patches0.detach().float()
                ).pow(2).mean(),
                "raw_to_patch_basis_cosine_metric": F.cosine_similarity(
                    patch_basis.detach().float(),
                    patches0.detach().float(),
                    dim=-1,
                ).mean(),
            }
        return global_context, patch_basis, diagnostics


class AttributablePredictiveTokenizer(nn.Module):
    """Pool contextual patch basis into attributable global and spatial tokens."""

    uses_gates = False

    def __init__(
        self,
        *,
        dim,
        num_spatial_tokens,
        num_patches,
        global_temperature=1.0,
        spatial_temperature=1.0,
        lambda_cls=0.0,
        pos_strength=1.0,
        value_pos_strength=0.25,
        attr_logit_scale_init=5.0,
        attr_logit_scale_max=None,
        attr_logit_warmup_steps=50000,
        assignment="balanced_softmax",
        sinkhorn_iters=5,
        token_id_strength=0.05,
        anchor_enabled=True,
        anchor_layout="grid_2x4",
        anchor_lambda_max=2.0,
        anchor_lambda_min=0.25,
        anchor_decay_steps=20000,
        anchor_sigma_init=0.45,
        trainable_anchor_centers=False,
        trainable_anchor_sigma=False,
        global_logit_scale_init=0.1,
        global_logit_scale_max=1.0,
        global_logit_warmup_steps=20000,
    ):
        super().__init__()
        self.slot_dim = int(dim)
        self.num_object_slots = int(num_spatial_tokens)
        self.num_register_slots = 0
        self.num_slots = self.num_object_slots
        self.num_patches = int(num_patches)
        if self.num_slots <= 0:
            raise ValueError("AttributablePredictiveTokenizer requires spatial tokens.")
        self.min_gate = 0.0
        self.slot_id_strength = 0.0
        self.global_temperature = max(float(global_temperature), 1e-6)
        self.spatial_temperature = max(float(spatial_temperature), 1e-6)
        self.lambda_cls = float(lambda_cls)
        self.pos_strength = float(pos_strength)
        self.value_pos_strength = float(value_pos_strength)
        self.token_id_strength = float(token_id_strength)
        self.assignment = str(assignment)
        self.sinkhorn_iters = max(int(sinkhorn_iters), 1)
        self.attr_logit_scale_init = float(attr_logit_scale_init)
        self.attr_logit_scale_max = float(
            attr_logit_scale_init if attr_logit_scale_max is None else attr_logit_scale_max
        )
        self.attr_logit_scale_max = max(self.attr_logit_scale_max, self.attr_logit_scale_init)
        self.attr_logit_warmup_steps = max(int(attr_logit_warmup_steps), 1)
        self.anchor_enabled = bool(anchor_enabled)
        self.anchor_lambda_max = float(anchor_lambda_max)
        self.anchor_lambda_min = float(anchor_lambda_min)
        self.anchor_decay_steps = max(int(anchor_decay_steps), 1)
        self.global_logit_scale_init = float(global_logit_scale_init)
        self.global_logit_scale_max = float(global_logit_scale_max)
        self.global_logit_warmup_steps = max(int(global_logit_warmup_steps), 1)

        self.register_buffer("patch_positions", _make_grid_positions(self.num_patches), persistent=False)
        self.register_buffer(
            "patch_positions_norm",
            _normalize_grid_positions(_make_grid_positions(self.num_patches)),
            persistent=False,
        )
        anchor_centers = self._make_anchor_centers(self.num_slots, layout=str(anchor_layout))
        if trainable_anchor_centers:
            self.anchor_centers = nn.Parameter(anchor_centers)
        else:
            self.register_buffer("anchor_centers", anchor_centers, persistent=False)
        anchor_log_sigma = torch.full(
            (self.num_slots,),
            math.log(max(float(anchor_sigma_init), 1e-3)),
            dtype=torch.float32,
        )
        if trainable_anchor_sigma:
            self.anchor_log_sigma = nn.Parameter(anchor_log_sigma)
        else:
            self.register_buffer("anchor_log_sigma", anchor_log_sigma, persistent=False)
        self.attr_logit_scale = nn.Parameter(
            torch.tensor(math.log(max(float(attr_logit_scale_init), 1e-3)), dtype=torch.float32)
        )
        self.pos_proj = nn.Sequential(
            nn.Linear(2, self.slot_dim),
            nn.SiLU(),
            nn.Linear(self.slot_dim, self.slot_dim),
        )
        self.global_score = nn.Sequential(
            nn.LayerNorm(self.slot_dim),
            nn.Linear(self.slot_dim, self.slot_dim),
            nn.GELU(),
            nn.Linear(self.slot_dim, 1),
        )
        self.global_value = nn.Sequential(
            nn.LayerNorm(self.slot_dim),
            nn.Linear(self.slot_dim, self.slot_dim),
        )
        self.cls_proj = (
            nn.Sequential(
                nn.LayerNorm(self.slot_dim),
                nn.Linear(self.slot_dim, self.slot_dim),
            )
            if self.lambda_cls != 0.0
            else None
        )
        prototypes = torch.empty(self.num_slots, self.slot_dim)
        nn.init.orthogonal_(prototypes)
        self.spatial_prototypes = nn.Parameter(prototypes.unsqueeze(0))
        token_id = torch.empty(self.num_slots, self.slot_dim)
        nn.init.orthogonal_(token_id)
        self.register_buffer("token_id_embedding", token_id.unsqueeze(0), persistent=True)
        self.spatial_token_bias = nn.Parameter(torch.zeros(self.num_slots))
        self.patch_key = nn.Sequential(
            nn.LayerNorm(self.slot_dim),
            nn.Linear(self.slot_dim, self.slot_dim),
            nn.GELU(),
            nn.Linear(self.slot_dim, self.slot_dim),
        )
        self.spatial_value = nn.Sequential(
            nn.LayerNorm(self.slot_dim),
            nn.Linear(self.slot_dim, self.slot_dim),
        )
        self.spatial_token_out = nn.Sequential(
            nn.LayerNorm(2 * self.slot_dim + 1),
            nn.Linear(2 * self.slot_dim + 1, self.slot_dim),
        )
        self.global_spatial_fuse = nn.Sequential(
            nn.LayerNorm(2 * self.slot_dim),
            nn.Linear(2 * self.slot_dim, self.slot_dim),
            nn.GELU(),
            nn.Linear(self.slot_dim, self.slot_dim),
        )
        self.global_norm = nn.LayerNorm(self.slot_dim)
        self.global_fuse_norm = nn.LayerNorm(self.slot_dim)
        self.spatial_norm = nn.LayerNorm(self.slot_dim)

    @staticmethod
    def _make_anchor_centers(num_slots: int, *, layout: str = "grid_2x4") -> torch.Tensor:
        num_slots = int(num_slots)
        if num_slots <= 0:
            return torch.empty(0, 2, dtype=torch.float32)
        if layout == "grid_2x4" and num_slots == 8:
            xs = torch.linspace(-0.75, 0.75, 4, dtype=torch.float32)
            ys = torch.linspace(-0.5, 0.5, 2, dtype=torch.float32)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            return torch.stack([xx.flatten(), yy.flatten()], dim=-1)
        return _normalize_grid_positions(_make_grid_positions(num_slots))

    def _scheduled_anchor_lambda(self, global_step: int | None, *, device, dtype):
        step = 0 if global_step is None else max(int(global_step), 0)
        progress = min(float(step) / float(self.anchor_decay_steps), 1.0)
        value = self.anchor_lambda_max + (self.anchor_lambda_min - self.anchor_lambda_max) * progress
        return torch.as_tensor(value, device=device, dtype=dtype)

    def _scheduled_global_logit_scale(self, global_step: int | None, *, device, dtype):
        step = 0 if global_step is None else max(int(global_step), 0)
        progress = min(float(step) / float(self.global_logit_warmup_steps), 1.0)
        value = self.global_logit_scale_init + (
            self.global_logit_scale_max - self.global_logit_scale_init
        ) * progress
        return torch.as_tensor(value, device=device, dtype=dtype)

    def _scheduled_attr_logit_scale_cap(self, global_step: int | None, *, device, dtype):
        step = 0 if global_step is None else max(int(global_step), 0)
        progress = min(float(step) / float(self.attr_logit_warmup_steps), 1.0)
        value = self.attr_logit_scale_init + (
            self.attr_logit_scale_max - self.attr_logit_scale_init
        ) * progress
        return torch.as_tensor(value, device=device, dtype=dtype)

    @staticmethod
    def _sinkhorn_assignment(logits, iters: int = 5):
        """Return A_{n,k} with per-patch mass 1 and roughly balanced token mass."""
        log_a = rearrange(logits.float(), "b t n k -> b t k n")
        n_patches = log_a.size(-1)
        n_tokens = log_a.size(-2)
        log_row_target = math.log(float(n_patches) / float(n_tokens))
        for _ in range(int(iters)):
            log_a = log_a - torch.logsumexp(log_a, dim=-1, keepdim=True) + log_row_target
            log_a = log_a - torch.logsumexp(log_a, dim=-2, keepdim=True)
        return rearrange(log_a.exp(), "b t k n -> b t n k")

    def forward(self, patches, cls_context=None, global_step: int | None = None):
        """
        patches: (B, T, N, D)
        cls_context: optional (B, T, D)
        """
        B, T, N, D = patches.shape
        if N != self.num_patches:
            raise ValueError(f"Expected {self.num_patches} patches, got {N}.")
        pos = self.patch_positions_norm.to(device=patches.device, dtype=patches.dtype)
        pos_emb = self.pos_proj(pos).to(dtype=patches.dtype)
        patch_with_pos = patches + self.pos_strength * pos_emb[None, None]

        global_logits = self.global_score(patch_with_pos).squeeze(-1)
        global_scale = self._scheduled_global_logit_scale(
            global_step,
            device=patches.device,
            dtype=torch.float32,
        )
        global_attr = (global_logits.float() * global_scale / self.global_temperature).softmax(dim=-1)
        global_attr = global_attr.to(dtype=patches.dtype)
        global_values = self.global_value(patches)
        global_token = torch.einsum("btn,btnd->btd", global_attr, global_values)
        global_token = self.global_norm(global_token)
        if cls_context is not None and self.cls_proj is not None:
            global_token = global_token + self.lambda_cls * self.cls_proj(cls_context)

        patch_key = self.patch_key(patch_with_pos)
        proto = self.spatial_prototypes.to(device=patches.device, dtype=patches.dtype)
        patch_key_unit = F.normalize(patch_key.float(), dim=-1)
        proto_unit = F.normalize(proto.squeeze(0).float(), dim=-1)
        logit_scale_cap = self._scheduled_attr_logit_scale_cap(
            global_step,
            device=patches.device,
            dtype=torch.float32,
        )
        logit_scale = self.attr_logit_scale.float().exp().clamp(1e-3, logit_scale_cap)
        logits = torch.einsum("b t n d, k d -> b t n k", patch_key_unit, proto_unit)
        logits = logits * (logit_scale / self.spatial_temperature)
        logits = logits + self.spatial_token_bias.float()[None, None, None, :]
        anchor_logits = None
        anchor_lambda = torch.zeros((), device=patches.device, dtype=torch.float32)
        if self.anchor_enabled:
            centers = self.anchor_centers.to(device=patches.device, dtype=torch.float32)
            sigma = self.anchor_log_sigma.to(device=patches.device, dtype=torch.float32).exp().clamp_min(1e-3)
            pos_f = pos.float()
            dist2 = (pos_f[None, :, :] - centers[:, None, :]).pow(2).sum(dim=-1)
            anchor_logits = -dist2 / (2.0 * sigma[:, None].pow(2))
            anchor_lambda = self._scheduled_anchor_lambda(
                global_step,
                device=patches.device,
                dtype=torch.float32,
            )
            logits = logits + anchor_lambda * anchor_logits.transpose(0, 1)[None, None]
        if self.assignment in {"balanced_softmax", "softmax"}:
            spatial_attr_ntk = logits.softmax(dim=-1)
        elif self.assignment == "sinkhorn":
            spatial_attr_ntk = self._sinkhorn_assignment(logits, iters=self.sinkhorn_iters)
        else:
            raise ValueError(f"Unknown attribution assignment mode: {self.assignment}")
        spatial_attr_ntk = spatial_attr_ntk.to(dtype=patches.dtype)
        spatial_attr = rearrange(spatial_attr_ntk, "b t n k -> b t k n")
        spatial_value_input = patches + self.value_pos_strength * pos_emb[None, None]
        spatial_values = self.spatial_value(spatial_value_input)
        denom = spatial_attr.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        pooled_spatial_tokens = torch.einsum("btkn,btnd->btkd", spatial_attr, spatial_values) / denom
        spatial_content_tokens = self.spatial_norm(pooled_spatial_tokens)
        token_area = (denom / float(N)).to(dtype=patches.dtype)
        log_area = token_area.clamp_min(1e-6).log()
        token_id = F.normalize(
            self.token_id_embedding[:, : self.num_slots].to(device=patches.device, dtype=torch.float32),
            dim=-1,
        ).to(dtype=patches.dtype)
        token_id = self.token_id_strength * math.sqrt(float(self.slot_dim)) * token_id[:, None]
        token_id = token_id.expand(B, T, self.num_slots, self.slot_dim)
        spatial_tokens = self.spatial_token_out(
            torch.cat([pooled_spatial_tokens, log_area, token_id], dim=-1)
        )
        spatial_tokens = self.spatial_norm(spatial_tokens)
        spatial_summary = spatial_tokens.mean(dim=2)
        global_update = self.global_spatial_fuse(torch.cat([global_token, spatial_summary], dim=-1))
        global_token = self.global_fuse_norm(global_token + global_update)
        aux = {
            "spatial_content_emb": spatial_content_tokens,
            "token_area": token_area.squeeze(-1),
            "attr_logits": rearrange(logits.to(dtype=patches.dtype), "b t n k -> b t k n"),
            "anchor_lambda_metric": anchor_lambda.detach(),
            "attr_logit_scale_metric": logit_scale.detach(),
            "attr_logit_scale_cap_metric": logit_scale_cap.detach(),
            "global_attr_logit_scale_metric": global_scale.detach(),
            "spatial_token_bias_absmax_metric": self.spatial_token_bias.detach().float().abs().amax(),
            "anchor_sigma_mean_metric": self.anchor_log_sigma.detach().float().exp().mean(),
            "anchor_sigma_std_metric": self.anchor_log_sigma.detach().float().exp().std(unbiased=False),
        }
        if anchor_logits is not None:
            aux["anchor_prior_logits"] = anchor_logits.detach()
        return global_token, spatial_tokens, global_attr, spatial_attr, aux


class AttributionDecoder(nn.Module):
    """Decode dense patch features from attributable global/spatial tokens."""

    def __init__(
        self,
        *,
        token_dim,
        output_dim,
        num_patches,
        num_spatial_tokens,
        hidden_dim=None,
        global_bias_scale=0.05,
        position_strength=1.0,
        token_id_embedding=None,
        token_id_strength=0.0,
        mask_source="learned",
        mask_eps=1e-6,
        use_global_context=True,
        use_checkpoint=False,
        content_residual_enabled=False,
        content_residual_scale_init=0.0,
        content_residual_trainable_scale=True,
    ):
        super().__init__()
        self.token_dim = int(token_dim)
        self.output_dim = int(output_dim)
        self.num_patches = int(num_patches)
        self.num_spatial_tokens = int(num_spatial_tokens)
        self.global_bias_scale = float(global_bias_scale)
        self.position_strength = float(position_strength)
        self.token_id_strength = float(token_id_strength)
        self.mask_source = str(mask_source)
        self.mask_eps = float(mask_eps)
        self.use_global_context = bool(use_global_context)
        self.use_checkpoint = bool(use_checkpoint)
        self.content_residual_enabled = bool(content_residual_enabled)
        object.__setattr__(self, "_token_id_embedding_ref", token_id_embedding)
        hidden_dim = int(hidden_dim or 4 * self.token_dim)

        self.register_buffer("patch_positions", _make_grid_positions(self.num_patches), persistent=False)
        self.register_buffer(
            "patch_positions_norm",
            _normalize_grid_positions(_make_grid_positions(self.num_patches)),
            persistent=False,
        )
        self.pos_proj = nn.Sequential(
            nn.Linear(2, self.token_dim),
            nn.SiLU(),
            nn.Linear(self.token_dim, self.token_dim),
        )
        self.global_proj = (
            nn.Sequential(
                nn.LayerNorm(self.token_dim),
                nn.Linear(self.token_dim, self.token_dim),
            )
            if self.use_global_context
            else None
        )
        self.mask_head = nn.Sequential(
            nn.LayerNorm(self.token_dim),
            nn.Linear(self.token_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.contrib_head = nn.Sequential(
            nn.LayerNorm(self.token_dim),
            nn.Linear(self.token_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.output_dim),
        )
        self.content_residual_head = (
            nn.Sequential(
                nn.LayerNorm(self.token_dim),
                nn.Linear(self.token_dim, self.output_dim),
            )
            if self.content_residual_enabled
            else None
        )
        content_scale = torch.tensor(float(content_residual_scale_init))
        if self.content_residual_enabled and bool(content_residual_trainable_scale):
            self.content_residual_scale = nn.Parameter(content_scale)
        else:
            self.register_buffer("content_residual_scale", content_scale, persistent=True)
        if self.mask_source in {"assignment", "shared_assignment", "external"}:
            for param in self.mask_head.parameters():
                param.requires_grad_(False)

    def _maybe_checkpoint(self, module, x):
        if self.use_checkpoint and self.training and torch.is_grad_enabled() and x.requires_grad:
            return activation_checkpoint(module, x, use_reentrant=False)
        return module(x)

    def _normalize_assignment(self, assignment, *, B, T, N, K, dtype, device):
        if assignment is None:
            return None
        if assignment.ndim != 4:
            raise ValueError(f"Expected assignment with 4 dims, got shape={tuple(assignment.shape)}.")
        if assignment.shape[0] != B or assignment.shape[1] != T:
            raise ValueError(
                f"Assignment batch/time shape must match tokens: "
                f"assignment={tuple(assignment.shape)}, expected B={B}, T={T}."
            )
        if assignment.shape[-2:] == (N, K):
            masks = assignment
        elif assignment.shape[-2:] == (K, N):
            masks = rearrange(assignment, "b t k n -> b t n k")
        else:
            raise ValueError(
                f"Assignment must end with (N,K)=({N},{K}) or (K,N)=({K},{N}), "
                f"got shape={tuple(assignment.shape)}."
            )
        masks = masks.to(device=device, dtype=dtype).clamp_min(0.0)
        return masks / masks.sum(dim=-1, keepdim=True).clamp_min(self.mask_eps)

    def forward(self, global_token, spatial_tokens, assignment=None, return_contrib: bool = False):
        """
        global_token: (B, T, D)
        spatial_tokens: (B, T, K, D)
        assignment: optional shared tokenizer responsibility, (B, T, N, K)
            or (B, T, K, N). When mask_source="assignment", this is the
            decoder mask instead of a learned free mask.
        returns recon, masks, contributions. Contributions are materialized only
        when requested because (B, T, K, N, D) is expensive at train batch size.
        """
        B, T, K, D = spatial_tokens.shape
        if K != self.num_spatial_tokens:
            raise ValueError(f"Expected {self.num_spatial_tokens} tokens, got {K}.")
        pos = self.patch_positions_norm.to(device=spatial_tokens.device, dtype=spatial_tokens.dtype)
        pos_emb = self.pos_proj(pos).to(dtype=spatial_tokens.dtype)
        token_id_embedding = getattr(self, "_token_id_embedding_ref", None)
        token_ctx = spatial_tokens
        if token_id_embedding is not None and self.token_id_strength != 0.0:
            token_id = token_id_embedding[:, :K].to(
                device=spatial_tokens.device,
                dtype=spatial_tokens.dtype,
            )
            token_ctx = token_ctx + self.token_id_strength * token_id[:, None]
        patch_ctx = self.position_strength * pos_emb[None, None, :, :]
        if self.global_proj is not None and self.global_bias_scale != 0.0:
            patch_ctx = patch_ctx + self.global_proj(global_token)[:, :, None, :] * self.global_bias_scale

        use_assignment = self.mask_source in {"assignment", "shared_assignment", "external"}
        masks = self._normalize_assignment(
            assignment,
            B=B,
            T=T,
            N=self.num_patches,
            K=K,
            dtype=spatial_tokens.dtype,
            device=spatial_tokens.device,
        )
        if masks is not None and use_assignment:
            masks_k_n = rearrange(masks, "b t n k -> b t k n")
        else:
            mask_logits = []
            for token_idx in range(K):
                features = token_ctx[:, :, token_idx, None, :] + patch_ctx
                mask_logits.append(self._maybe_checkpoint(self.mask_head, features).squeeze(-1))
            mask_logits = torch.stack(mask_logits, dim=2)
            masks_k_n = mask_logits.softmax(dim=2)
            masks = rearrange(masks_k_n, "b t k n -> b t n k")

        recon = None
        contrib_chunks = [] if return_contrib else None
        content_residual = (
            self.content_residual_head(token_ctx) if self.content_residual_head is not None else None
        )
        content_scale = self.content_residual_scale.to(device=spatial_tokens.device, dtype=spatial_tokens.dtype)
        for token_idx in range(K):
            features = token_ctx[:, :, token_idx, None, :] + patch_ctx
            proposal = self._maybe_checkpoint(self.contrib_head, features)
            if content_residual is not None:
                proposal = proposal + content_scale * content_residual[:, :, token_idx, None, :]
            weighted = masks_k_n[:, :, token_idx, :, None] * proposal
            recon = weighted if recon is None else recon + weighted
            if contrib_chunks is not None:
                contrib_chunks.append(weighted)
        contributions = torch.stack(contrib_chunks, dim=2) if contrib_chunks is not None else None
        return recon, masks, contributions


class PatchResidualAttributionDecoder(nn.Module):
    """Decode next dense patch features as current patch basis plus token-conditioned residuals."""

    requires_current_patches = True

    def __init__(
        self,
        *,
        token_dim,
        output_dim,
        num_patches,
        num_spatial_tokens,
        hidden_dim=None,
        position_strength=0.5,
        current_strength=1.0,
        residual_scale_init=0.25,
        residual_scale_trainable=True,
        mask_eps=1e-6,
    ):
        super().__init__()
        self.token_dim = int(token_dim)
        self.output_dim = int(output_dim)
        self.num_patches = int(num_patches)
        self.num_spatial_tokens = int(num_spatial_tokens)
        self.position_strength = float(position_strength)
        self.current_strength = float(current_strength)
        self.mask_eps = float(mask_eps)
        hidden_dim = int(hidden_dim or 2 * self.token_dim)

        self.register_buffer(
            "patch_positions_norm",
            _normalize_grid_positions(_make_grid_positions(self.num_patches)),
            persistent=False,
        )
        self.pos_proj = nn.Sequential(
            nn.Linear(2, self.token_dim),
            nn.SiLU(),
            nn.Linear(self.token_dim, self.token_dim),
        )
        self.current_proj = nn.Sequential(
            nn.LayerNorm(self.output_dim),
            nn.Linear(self.output_dim, self.token_dim),
        )
        self.delta_head = nn.Sequential(
            nn.LayerNorm(self.token_dim),
            nn.Linear(self.token_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.output_dim),
        )
        residual_scale = torch.tensor(float(residual_scale_init))
        if bool(residual_scale_trainable):
            self.residual_scale = nn.Parameter(residual_scale)
        else:
            self.register_buffer("residual_scale", residual_scale, persistent=True)

    def _normalize_assignment(self, assignment, *, B, T, N, K, dtype, device):
        if assignment is None:
            return torch.full((B, T, N, K), 1.0 / float(K), device=device, dtype=dtype)
        if assignment.ndim != 4:
            raise ValueError(f"Expected assignment with 4 dims, got shape={tuple(assignment.shape)}.")
        if assignment.shape[0] != B or assignment.shape[1] != T:
            raise ValueError(
                f"Assignment batch/time shape must match tokens: "
                f"assignment={tuple(assignment.shape)}, expected B={B}, T={T}."
            )
        if assignment.shape[-2:] == (N, K):
            masks = assignment
        elif assignment.shape[-2:] == (K, N):
            masks = rearrange(assignment, "b t k n -> b t n k")
        else:
            raise ValueError(
                f"Assignment must end with (N,K)=({N},{K}) or (K,N)=({K},{N}), "
                f"got shape={tuple(assignment.shape)}."
            )
        masks = masks.to(device=device, dtype=dtype).clamp_min(0.0)
        return masks / masks.sum(dim=-1, keepdim=True).clamp_min(self.mask_eps)

    def forward(
        self,
        global_token,
        spatial_tokens,
        assignment=None,
        current_patches=None,
        return_contrib: bool = False,
    ):
        """
        spatial_tokens: (B, T, K, D)
        current_patches: (B, T, N, output_dim), the dense patch basis to be updated.

        The decoder deliberately ignores global_token. Dense appearance stays in
        current_patches, while spatial tokens explain the residual change.
        """
        if current_patches is None:
            raise ValueError("PatchResidualAttributionDecoder requires current_patches.")
        B, T, K, D = spatial_tokens.shape
        if K != self.num_spatial_tokens:
            raise ValueError(f"Expected {self.num_spatial_tokens} tokens, got {K}.")
        if current_patches.shape[:3] != (B, T, self.num_patches):
            raise ValueError(
                f"current_patches must have shape (B,T,{self.num_patches},D), "
                f"got {tuple(current_patches.shape)} for B={B}, T={T}."
            )
        current_patches = current_patches.to(device=spatial_tokens.device, dtype=spatial_tokens.dtype)
        masks = self._normalize_assignment(
            assignment,
            B=B,
            T=T,
            N=self.num_patches,
            K=K,
            dtype=spatial_tokens.dtype,
            device=spatial_tokens.device,
        )
        token_patch_ctx = torch.einsum("btnk,btkd->btnd", masks, spatial_tokens)
        pos = self.patch_positions_norm.to(device=spatial_tokens.device, dtype=spatial_tokens.dtype)
        pos_ctx = self.pos_proj(pos)[None, None]
        current_ctx = self.current_proj(current_patches)
        residual_input = (
            token_patch_ctx
            + self.position_strength * pos_ctx
            + self.current_strength * current_ctx
        )
        residual_scale = self.residual_scale.to(device=spatial_tokens.device, dtype=spatial_tokens.dtype)
        delta = residual_scale * self.delta_head(residual_input)
        recon = current_patches + delta
        return recon, masks, None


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
    """Decode global-conditioned slots into patch feature maps."""

    def __init__(
        self,
        slot_dim,
        global_dim,
        output_dim,
        num_patches,
        aux_output_dim=0,
        hidden_dim=None,
        global_bias_scale=0.1,
        slot_id_embedding=None,
        slot_id_strength=0.0,
        eps=1e-6,
    ):
        super().__init__()
        hidden_dim = hidden_dim or max(slot_dim, output_dim)
        self.num_patches = num_patches
        self.output_dim = int(output_dim)
        self.aux_output_dim = int(aux_output_dim or 0)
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
            nn.Linear(hidden_dim, 2 * self.output_dim + 1),
        )
        self.aux_head = (
            nn.Linear(self.output_dim, self.aux_output_dim)
            if self.aux_output_dim > 0
            else None
        )

    def forward(self, global_token, slots, object_gate=None):
        """
        global_token: (B, T, Dg)
        slots: (B, T, K, Ds)
        object_gate: optional (B, T, K_object)
        returns recon, delta, aux_recon, masks
        """
        B, T, K, _ = slots.shape
        bias = self.global_bias(global_token)[:, :, None, None, :] * self.global_bias_scale
        x = slots[:, :, None, :, :] + self.pos_embedding[:, :, : self.num_patches] + bias
        slot_id_embedding = getattr(self, "_slot_id_embedding_ref", None)
        if slot_id_embedding is not None and self.slot_id_strength != 0.0:
            slot_id = slot_id_embedding[:, :K].to(device=slots.device, dtype=slots.dtype)
            x = x + self.slot_id_strength * slot_id[:, None, None, :, :]
        decoded = self.decoder(x)
        feat_end = self.output_dim
        delta_end = feat_end + self.output_dim
        feat, delta, mask_logits = (
            decoded[..., :feat_end],
            decoded[..., feat_end:delta_end],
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
        aux_recon = None if self.aux_head is None else self.aux_head(recon)
        return recon, delta_recon, aux_recon, masks


def _make_grid_positions(num_tokens: int, *, extent: float | None = None) -> torch.Tensor:
    """Return roughly square 2D coordinates for token anchors."""
    num_tokens = int(num_tokens)
    if num_tokens <= 0:
        return torch.empty(0, 2, dtype=torch.float32)
    cols = int(math.ceil(math.sqrt(num_tokens)))
    rows = int(math.ceil(num_tokens / cols))
    ys, xs = torch.meshgrid(
        torch.arange(rows, dtype=torch.float32),
        torch.arange(cols, dtype=torch.float32),
        indexing="ij",
    )
    coords = torch.stack([xs.flatten(), ys.flatten()], dim=-1)[:num_tokens]
    if extent is not None:
        extent = float(extent)
        if cols > 1:
            coords[:, 0] = coords[:, 0] / float(cols - 1) * extent
        else:
            coords[:, 0] = 0.5 * extent
        if rows > 1:
            coords[:, 1] = coords[:, 1] / float(rows - 1) * extent
        else:
            coords[:, 1] = 0.5 * extent
    return coords


def _normalize_grid_positions(coords: torch.Tensor) -> torch.Tensor:
    if coords.numel() == 0:
        return coords
    mins = coords.amin(dim=0, keepdim=True)
    maxs = coords.amax(dim=0, keepdim=True)
    span = (maxs - mins).clamp_min(1e-6)
    return 2.0 * (coords - mins) / span - 1.0


def _apply_1d_rope(x: torch.Tensor, pos: torch.Tensor, *, base: float) -> torch.Tensor:
    rot_dim = (x.size(-1) // 2) * 2
    if rot_dim < 2:
        return x
    x_rot = x[..., :rot_dim]
    x_pass = x[..., rot_dim:]
    inv_freq = torch.pow(
        torch.tensor(float(base), device=x.device, dtype=torch.float32),
        -torch.arange(0, rot_dim, 2, device=x.device, dtype=torch.float32) / float(rot_dim),
    )
    angles = pos.to(device=x.device, dtype=torch.float32)[:, None] * inv_freq[None, :]
    cos = angles.cos().to(dtype=x.dtype)[None, None, :, :]
    sin = angles.sin().to(dtype=x.dtype)[None, None, :, :]
    x_even = x_rot[..., 0::2]
    x_odd = x_rot[..., 1::2]
    x_rotated = torch.stack(
        [x_even * cos - x_odd * sin, x_even * sin + x_odd * cos],
        dim=-1,
    ).flatten(-2)
    return torch.cat([x_rotated, x_pass], dim=-1) if x_pass.numel() else x_rotated


def _apply_2d_rope(x: torch.Tensor, positions: torch.Tensor, *, base: float) -> torch.Tensor:
    if positions is None or positions.size(0) != x.size(-2):
        return x
    axis_dim = ((x.size(-1) // 2) // 2) * 2
    if axis_dim < 2:
        return x
    x_axis = _apply_1d_rope(x[..., :axis_dim], positions[:, 0], base=base)
    y_axis = _apply_1d_rope(
        x[..., axis_dim : 2 * axis_dim],
        positions[:, 1],
        base=base,
    )
    rest = x[..., 2 * axis_dim :]
    return torch.cat([x_axis, y_axis, rest], dim=-1) if rest.numel() else torch.cat([x_axis, y_axis], dim=-1)


class PatchQueryCrossAttentionBlock(nn.Module):
    """Patch queries cross-attend to global/query state tokens."""

    def __init__(
        self,
        dim,
        heads=6,
        dim_head=32,
        mlp_dim=None,
        dropout=0.0,
        query_residual_scale=1.0,
        use_rope=False,
        rope_base=10000.0,
    ):
        super().__init__()
        inner_dim = int(heads) * int(dim_head)
        self.heads = int(heads)
        self.scale = float(dim_head) ** -0.5
        self.query_residual_scale = float(query_residual_scale)
        self.use_rope = bool(use_rope)
        self.rope_base = float(rope_base)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_ctx = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
        mlp_dim = mlp_dim or dim * 4
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, context, context_gate=None, query_positions=None, context_positions=None):
        q = self.to_q(self.norm_q(x))
        k, v = self.to_kv(self.norm_ctx(context)).chunk(2, dim=-1)
        q = rearrange(q, "b n (h d) -> b h n d", h=self.heads)
        k = rearrange(k, "b m (h d) -> b h m d", h=self.heads)
        v = rearrange(v, "b m (h d) -> b h m d", h=self.heads)
        if self.use_rope:
            q = _apply_2d_rope(q, query_positions, base=self.rope_base)
            k = _apply_2d_rope(k, context_positions, base=self.rope_base)
        scores = torch.einsum("bhnd,bhmd->bhnm", q, k) * self.scale
        if context_gate is not None:
            scores = scores + context_gate.clamp_min(1e-6).log()[:, None, None, :]
        attn = scores.softmax(dim=-1)
        attn_drop = self.dropout(attn) if self.training else attn
        out = torch.einsum("bhnm,bhmd->bhnd", attn_drop, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        x = x * self.query_residual_scale + self.to_out(out)
        x = x + self.mlp(x)
        return x, attn


class PatchQueryCrossAttentionDecoder(nn.Module):
    """Decode patch features by attending learned patch queries to state tokens."""

    def __init__(
        self,
        slot_dim,
        global_dim,
        output_dim,
        num_patches,
        aux_output_dim=0,
        hidden_dim=None,
        depth=1,
        heads=6,
        dim_head=32,
        dropout=0.0,
        include_global=True,
        global_context_scale=1.0,
        query_residual_scale=1.0,
        learned_patch_queries=True,
        patch_pos_strength=1.0,
        use_rope=False,
        rope_base=10000.0,
        num_context_tokens=None,
        learned_query_positions=True,
        slot_id_embedding=None,
        slot_id_strength=0.0,
    ):
        super().__init__()
        self.num_patches = int(num_patches)
        self.output_dim = int(output_dim)
        self.aux_output_dim = int(aux_output_dim or 0)
        self.include_global = bool(include_global)
        self.global_context_scale = float(global_context_scale)
        self.query_residual_scale = float(query_residual_scale)
        self.learned_patch_queries = bool(learned_patch_queries)
        self.patch_pos_strength = float(patch_pos_strength)
        self.use_rope = bool(use_rope)
        self.rope_base = float(rope_base)
        self.slot_id_strength = float(slot_id_strength)
        object.__setattr__(self, "_slot_id_embedding_ref", slot_id_embedding)
        patch_side = int(round(math.sqrt(self.num_patches)))
        patch_extent = float(max(patch_side - 1, 1))
        patch_positions = _make_grid_positions(self.num_patches)
        patch_positions = patch_positions if patch_side * patch_side == self.num_patches else _make_grid_positions(self.num_patches)
        self.register_buffer("patch_positions", patch_positions, persistent=False)
        self.register_buffer("patch_positions_norm", _normalize_grid_positions(patch_positions), persistent=False)
        if self.learned_patch_queries:
            self.patch_queries = nn.Parameter(torch.randn(1, self.num_patches, slot_dim) * 0.02)
        else:
            self.patch_queries = nn.Parameter(torch.zeros(1, 1, slot_dim))
        self.patch_pos_proj = nn.Sequential(
            nn.Linear(2, slot_dim),
            nn.SiLU(),
            nn.Linear(slot_dim, slot_dim),
        )
        self.num_context_tokens = None if num_context_tokens is None else int(num_context_tokens)
        if self.num_context_tokens is not None and self.num_context_tokens > 0:
            query_positions = _make_grid_positions(self.num_context_tokens, extent=patch_extent)
            if bool(learned_query_positions):
                self.query_positions = nn.Parameter(query_positions)
            else:
                self.register_buffer("query_positions", query_positions, persistent=False)
        else:
            self.query_positions = None
        self.register_buffer(
            "global_position",
            torch.tensor([[0.5 * patch_extent, 0.5 * patch_extent]], dtype=torch.float32),
            persistent=False,
        )
        self.global_proj = (
            nn.Sequential(
                nn.LayerNorm(global_dim),
                nn.Linear(global_dim, slot_dim),
                nn.LayerNorm(slot_dim),
            )
            if self.include_global
            else nn.Identity()
        )
        hidden_dim = hidden_dim or 4 * slot_dim
        self.blocks = nn.ModuleList(
            [
                PatchQueryCrossAttentionBlock(
                    dim=slot_dim,
                    heads=heads,
                    dim_head=dim_head,
                    mlp_dim=hidden_dim,
                    dropout=dropout,
                    query_residual_scale=self.query_residual_scale,
                    use_rope=self.use_rope,
                    rope_base=self.rope_base,
                )
                for _ in range(int(depth))
            ]
        )
        self.out = nn.Sequential(
            nn.LayerNorm(slot_dim),
            nn.Linear(slot_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * self.output_dim),
        )
        self.aux_head = (
            nn.Linear(self.output_dim, self.aux_output_dim)
            if self.aux_output_dim > 0
            else None
        )

    def forward(self, global_token, slots, object_gate=None):
        """
        global_token: (B, T, Dg)
        slots: (B, T, K, Ds), query tokens in qformer mode
        returns recon, delta, aux_recon, diagnostic patch-to-query masks
        """
        B, T, K, D = slots.shape
        BT = B * T
        slots_flat = rearrange(slots, "b t k d -> (b t) k d")
        slot_id_embedding = getattr(self, "_slot_id_embedding_ref", None)
        if slot_id_embedding is not None and self.slot_id_strength != 0.0:
            slot_id = slot_id_embedding[:, :K].to(device=slots.device, dtype=slots.dtype)
            slots_flat = slots_flat + self.slot_id_strength * slot_id

        context_parts = []
        gate_parts = []
        if self.include_global:
            global_flat = rearrange(global_token, "b t d -> (b t) d")
            global_ctx = self.global_proj(global_flat)[:, None, :] * self.global_context_scale
            context_parts.append(global_ctx)
            gate_parts.append(torch.ones(BT, 1, device=slots.device, dtype=slots.dtype))
        context_parts.append(slots_flat)
        if object_gate is None:
            slot_gate = torch.ones(B, T, K, device=slots.device, dtype=slots.dtype)
        else:
            if object_gate.size(-1) < K:
                register_gate = torch.ones(
                    *object_gate.shape[:-1],
                    K - object_gate.size(-1),
                    device=object_gate.device,
                    dtype=object_gate.dtype,
                )
                slot_gate = torch.cat([object_gate, register_gate], dim=-1)
            else:
                slot_gate = object_gate[..., :K]
        gate_parts.append(rearrange(slot_gate, "b t k -> (b t) k"))
        context = torch.cat(context_parts, dim=1)
        context_gate = torch.cat(gate_parts, dim=1)

        patch_pos = self.patch_positions.to(device=slots.device)
        patch_pos_norm = self.patch_positions_norm.to(device=slots.device, dtype=slots.dtype)
        patch_pos_emb = self.patch_pos_proj(patch_pos_norm).to(dtype=slots.dtype)
        patch_query = self.patch_queries.to(device=slots.device, dtype=slots.dtype)
        if self.learned_patch_queries:
            x = patch_query.expand(BT, -1, -1)
        else:
            x = patch_query.expand(BT, self.num_patches, -1)
        x = x + self.patch_pos_strength * patch_pos_emb[None, :, :]
        query_positions = patch_pos if self.use_rope else None
        context_positions = None
        if self.use_rope:
            if self.query_positions is None or self.query_positions.size(0) < K:
                query_pos = _make_grid_positions(K, extent=float(max(int(round(math.sqrt(self.num_patches))) - 1, 1))).to(
                    device=slots.device
                )
            else:
                query_pos = self.query_positions[:K].to(device=slots.device)
            if self.include_global:
                context_positions = torch.cat(
                    [self.global_position.to(device=slots.device), query_pos],
                    dim=0,
                )
            else:
                context_positions = query_pos
        attn = None
        for block in self.blocks:
            x, attn = block(
                x,
                context,
                context_gate=context_gate,
                query_positions=query_positions,
                context_positions=context_positions,
            )

        decoded = self.out(x)
        feat, delta = decoded.chunk(2, dim=-1)
        recon = rearrange(feat, "(b t) n d -> b t n d", b=B, t=T)
        delta_recon = rearrange(delta, "(b t) n d -> b t n d", b=B, t=T)
        if attn is None:
            masks = torch.full(
                (BT, self.num_patches, K),
                1.0 / float(K),
                device=slots.device,
                dtype=slots.dtype,
            )
        else:
            query_attn = attn.mean(dim=1)
            if self.include_global:
                query_attn = query_attn[..., 1 : 1 + K]
            else:
                query_attn = query_attn[..., :K]
            masks = query_attn / query_attn.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        masks = rearrange(masks, "(b t) n k -> b t n k", b=B, t=T)
        aux_recon = None if self.aux_head is None else self.aux_head(recon)
        return recon, delta_recon, aux_recon, masks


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
            if K == slot_id_embedding.size(1):
                token_id = slot_id_embedding.to(device=x.device, dtype=x.dtype)[:, None]
            elif K == slot_id_embedding.size(1) + 1:
                slot_id = slot_id_embedding.to(device=x.device, dtype=x.dtype)
                global_id = self.global_id_embedding.to(device=x.device, dtype=x.dtype)
                token_id = torch.cat([global_id, slot_id], dim=1)[:, None]
            else:
                raise ValueError(
                    "Shared slot_id_embedding predictor expects either "
                    f"{slot_id_embedding.size(1)} spatial tokens or global token plus "
                    f"{slot_id_embedding.size(1)} spatial tokens, got {K} tokens."
                )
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
