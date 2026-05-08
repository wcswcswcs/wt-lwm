# WT-LeWM v2.5.5 Patch Target Health

Date: 2026-05-07

v2.5.5 keeps the v2.5.4 residual patch dynamics architecture and adds one
missing guarantee: the patch target feature map should not silently collapse
into a constant, low-rank field, or pure position template.

The target patch feature is still produced by an EMA copy of the online patch
adaptor. The new rule is:

```text
Do not regularize the detached EMA target directly.
Regularize the online patch feature that feeds the EMA target.
```

This makes the target coordinate system healthier without backpropagating
through the EMA branch.

## Code Map

```text
config/train/wt_lewm_v2_5_5.yaml
  v2.5.5 training config

train.py:1644
  _patch_target_health_loss()

train.py:2569
  patch_target_health config read and patch_local_head activation

train.py:2831
  patch target health loss application

train.py:3170
  patch_target_health_loss enters total loss

jepa.py:932
  AttributableWTJEPA wrapper

module.py:1177
  PatchBasisTransformerAdaptor

module.py:1281
  AttributablePredictiveTokenizer

module.py:1749
  PatchResidualAttributionDecoder

module.py:2331
  FactorizedSlotPredictor
```

## High-Level Pipeline

```text
RGB frames x_{0:T}
  -> ViT-tiny/14, 12 layers
       raw cls token
       raw patch tokens, 16x16 = 256 patches
  -> PatchBasisTransformerAdaptor
       online patch basis P_t
       online global context G_t
  -> PatchTargetHealthLoss on online P_t
       spatial residual SIGReg-like constraint
       spatial variance floor
       per-dimension variance floor
       local RGB/edge descriptor anchor
  -> EMA PatchBasisTransformerAdaptor
       target patch basis P*_t
  -> AttributablePredictiveTokenizer
       shared assignment A_t
       spatial tokens S_t
  -> FactorizedSlotPredictor
       predicted next spatial tokens S_hat_{t+1}
  -> PatchResidualAttributionDecoder
       P_hat_{t+1} = P*_t + Delta(P*_t, A_{t+1}, S_hat_{t+1}, pos)
  -> losses and diagnostics
```

## Tensor Shapes

For PushT:

```text
B = 128
T = history_size + num_preds = 4
H = W = 224
patch_size = 14
patch grid = 16 x 16
N = 256 patches
D = 192
K = 8 spatial tokens
```

Main tensors:

```text
pixels:             (B, T, C, H, W)
online patches P:   (B, T, N, D)
target patches P*:  (B, T, N, D)
assignment A:       (B, T, N, K)
spatial tokens S:   (B, T, K, D)
pred tokens S_hat:  (B, T_pred, K, D)
pred patches P_hat: (B, T_pred, N, D)
```

## Module Design

### 1. Visual Encoder

Implementation:

```text
train.py model construction
jepa.py AttributableWTJEPA.encode()
```

Network:

```text
ViT-tiny/14
12 transformer layers
hidden dim 192
```

Output:

```text
raw_cls:     (B*T, D)
raw_patches: (B*T, N, D)
```

The encoder is trainable in v2.5.5 stage 1.

### 2. PatchBasisTransformerAdaptor

Implementation:

```text
module.py:1177 PatchBasisTransformerAdaptor
```

Input:

```text
raw_cls:     (B*T, D)
raw_patches: (B*T, N, D)
```

Network:

```text
cls_proj:
  LayerNorm -> Linear -> LayerNorm

patch_proj:
  LayerNorm -> Linear -> LayerNorm

patch_pos_embedding:
  learned (1, N, D)

optional transformer adaptor blocks:
  current config adaptor_depth = 0
```

Output:

```text
online global G_t: (B, T, D)
online patches P_t: (B, T, N, D)
```

### 3. PatchTargetHealthLoss

Implementation:

```text
train.py:1644 _patch_target_health_loss()
```

Input:

```text
online patches P_t: (B, T, N, D)
local descriptor target from RGB image
```

The health loss is applied to online patches, not detached EMA target patches.
The EMA target follows the online adaptor after each update.

Step 1: normalize and remove per-frame patch mean:

```text
Z_t = LayerNorm(P_t)
R_t = Z_t - mean_patch(Z_t)
```

`R_t` is the spatial residual. If all patches become identical within a frame,
`R_t` becomes zero and the health loss becomes large.

Step 2: residual SIGReg:

```text
L_res_sig = SIGReg(sample_patch(R_t))
```

This prevents the residual patch field from becoming low rank.

Step 3: spatial variance floor:

```text
std_spatial = std_patch(R_t)
L_spatial_floor = mean ReLU(spatial_std_floor - std_spatial)^2
```

This prevents all patches in a frame from becoming too similar.

Step 4: dimension variance floor:

```text
std_dim = std_{B,T,N}(R_t[..., d])
L_dim_floor = mean_d ReLU(dim_std_floor - std_dim)^2
```

This prevents individual feature dimensions from dying.

Step 5: local RGB/edge descriptor anchor:

```text
local_desc = RGB local 2x2 pooled values
           + RGB patch mean/std
           + Sobel edge mean/max

local_pred = patch_local_head(P_t)
L_local = SmoothL1(local_pred, stopgrad(local_desc))
```

This prevents the patch feature from satisfying only statistical constraints
while forgetting local image evidence.

Total:

```text
L_patch_target_health =
  residual_sig_weight * L_res_sig
+ spatial_var_weight * L_spatial_floor
+ dim_var_weight * L_dim_floor
+ local_weight * L_local
```

v2.5.5 config:

```yaml
loss:
  patch_local:
    weight: 0.0
  patch_target_health:
    enabled: true
    residual_sig_weight: 0.005
    spatial_var_weight: 0.05
    dim_var_weight: 0.05
    local_weight: 5.0
    spatial_std_floor: 0.25
    dim_std_floor: 0.05
    num_patches: 16
```

`patch_local.weight` is zero because the local anchor is now part of
`patch_target_health_loss`; this avoids double-counting the same local
descriptor objective.

### 4. EMA Patch Target

Implementation:

```text
jepa.py AttributableWTJEPA.update_patch_target_ema()
jepa.py AttributableWTJEPA.encode()
```

The EMA branch outputs:

```text
target patches P*_t: (B, T, N, D)
```

The EMA target is used for:

```text
patch_next target
current patch basis in residual decoder
visual diagnostics
```

The target itself is not directly optimized by SIGReg.

### 5. AttributablePredictiveTokenizer

Implementation:

```text
module.py:1281 AttributablePredictiveTokenizer
```

Input:

```text
online patches P_t: (B, T, N, D)
```

Outputs:

```text
assignment A_t: (B, T, N, K)
spatial tokens S_t: (B, T, K, D)
global diagnostic token g_t: (B, T, D)
```

The same assignment is reused by:

```text
token pooling
decoder mask
patch-loss responsibility
```

### 6. Predictor

Implementation:

```text
module.py:2331 FactorizedSlotPredictor
```

Input:

```text
context spatial tokens S_{0:h}: (B, h, K, D)
context actions a_{0:h}:       (B, h, A)
```

Output:

```text
predicted next spatial tokens S_hat: (B, num_preds, K, D)
```

The global token is not trained as a predictive state.

### 7. Residual Patch Decoder

Implementation:

```text
module.py:1749 PatchResidualAttributionDecoder
```

Input:

```text
current target patch basis P*_t
next assignment A_{t+1}
predicted spatial tokens S_hat_{t+1}
patch positions
```

Output:

```text
predicted next patch features P_hat_{t+1}
predicted delta features Delta_hat
decoder masks
```

The decoder predicts a residual over current dense patch features instead of
reconstructing the full patch map from tokens alone.

## Losses

Active training losses in v2.5.5:

```text
structured_pred_loss:
  spatial_next.weight * MSE(S_hat, S_target)
  patch_next.weight * responsibility-weighted patch feature loss

sigreg_loss:
  spatial token SIGReg only

attr_reg_loss:
  area balance
  entropy band
  overlap
  prototype diversity
  token decorrelation
  anchor prior

patch_target_health_loss:
  residual patch SIGReg
  spatial variance floor
  dimension variance floor
  local RGB/edge descriptor anchor
```

Inactive by default:

```text
global_next
patch_current
patch_tf_next
delta_patch
patch target SIGReg
patch recon SIGReg
patch stat loss
decoder shortcut training
```

## What To Monitor

Patch target health:

```text
target_patch_near_constant_metric
target_patch_variance_per_dim_mean_metric
target_patch_variance_per_dim_min_metric
target_patch_norm_std_metric
patch_spatial_residual_std_mean_metric
patch_spatial_residual_std_min_metric
patch_residual_dim_std_min_metric
patch_target_health_near_constant_metric
patch_target_health_loss
```

Token health:

```text
effective_token_count_metric
spatial_dead_token_rate_metric
spatial_area_min_metric
spatial_area_max_metric
spatial_token_cosine_offdiag_mean_metric
```

Dynamics:

```text
spatial_next_loss
patch_next_loss
pred_spatial_variance_ratio_metric
spatial_next_cosine_metric
```

The target patch feature should not be accepted as healthy only because PCA
looks colorful. It should also keep nonzero spatial residual variance and be
able to predict local RGB/edge descriptors.
