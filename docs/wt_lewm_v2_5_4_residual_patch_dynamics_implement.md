# WT-LeWM v2.5.4 Residual Patch Dynamics

Date: 2026-05-07

This document describes the implemented v2.5.4 model, not just the design
intent. The key change from v2.5.3 is:

```text
Do not force a small set of tokens to regenerate the whole patch feature map.
Keep local appearance in a dense current patch basis.
Use attributable tokens to predict the residual patch change.
```

The goal is to keep token attribution meaningful while avoiding the decoder
shortcut where patch reconstruction becomes a low-frequency position template.

## Code Map

```text
config/train/wt_lewm_v2_5_4.yaml
  stage 1 base config

config/train/wt_lewm_v2_5_4_stage2.yaml
  stage 2 fine-tune config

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

train.py:2450
  attributable_wtlejepa_v25_forward loss/prediction path

train.py:3388
  v2.5.x model construction branch

train.py:3730
  stage 2 init_model_object_ckpt loader

train.py:3754
  split decoder optimizer / model optimizer setup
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
  -> EMA PatchBasisTransformerAdaptor
       target patch basis P*_t
  -> AttributablePredictiveTokenizer
       assignment A_t
       spatial tokens S_t
       diagnostic global token g_t
  -> FactorizedSlotPredictor
       predicted next spatial tokens S_hat_{t+1}
  -> PatchResidualAttributionDecoder
       P_hat_{t+1} = P*_t + Delta(P*_t, A_{t+1}, S_hat_{t+1}, pos)
  -> losses and diagnostics
```

Important architectural boundaries:

```text
global token:
  encoded for compatibility/diagnostics
  not optimized as a predictive token
  not used by the residual patch decoder

spatial tokens:
  only predictive state used by the world model
  K = 8, D = 192

assignment:
  produced by tokenizer
  reused as decoder mask
  reused as patch-loss responsibility
```

## Tensor Shapes

For the current PushT config:

```text
image size:     224 x 224
patch size:     14
patch grid:     16 x 16
num patches N:  256
embed dim D:    192
tokens K:       8
history size:   3
num preds:      1
batch size:     128
```

Main tensors:

```text
pixels:             (B, T, C, H, W)
raw_patch_tokens:   (B*T, N, D_vit)
online patches P:   (B, T, N, D)
target patches P*:  (B, T, N, D)
assignment A:       (B, T, N, K)
spatial tokens S:   (B, T, K, D)
pred tokens S_hat:  (B, T_pred, K, D)
pred patches P_hat: (B, T_pred, N, D)
```

## Module Design

### 1. Visual Encoder

Config:

```yaml
encoder_scale: tiny
encoder:
  num_hidden_layers: 12
img_size: 224
patch_size: 14
```

Implementation:

```text
train.py model construction creates a ViT-tiny/14 encoder.
jepa.py:987 encodes pixels and splits cls/patch tokens.
```

The encoder is trainable. EUPE is not used in v2.5.4.

### 2. PatchBasisTransformerAdaptor

Implementation:

```text
module.py:1177 PatchBasisTransformerAdaptor
train.py:3388 constructs it
```

Inputs:

```text
raw_cls:     (B*T, D_vit)
raw_patches: (B*T, N, D_vit)
```

Network:

```text
cls_proj:
  LayerNorm(D_vit) -> Linear(D_vit, D) -> LayerNorm(D)

patch_proj:
  LayerNorm(D_vit) -> Linear(D_vit, D) -> LayerNorm(D)

patch_pos_embedding:
  learned (1, N, D)

transformer blocks:
  depth = adaptor_depth

output:
  tokens = tokens0 + tanh(res_scale) * LayerNorm(blocks(tokens0))
```

Current v2.5.4 config uses `adaptor_depth: 0`, so the adaptor is deliberately
lightweight: projection + learned patch position + residual normalization. This
keeps the patch basis close to local visual evidence instead of allowing a deep
adaptor to invent its own abstract target too quickly.

Outputs:

```text
global_context: (B*T, D)
patch_basis:    (B*T, N, D)
```

### 3. EMA Patch Target

Implementation:

```text
jepa.py:976 update_patch_target_ema()
jepa.py:1005 target patch extraction
```

Config:

```yaml
wm:
  patch_basis:
    mode: ema_adaptor
    ema_tau: 0.996
  patch_target:
    mode: ema_adaptor
    ema_tau: 0.996
```

The online adaptor produces `P_t`. A frozen EMA copy produces `P*_t`, the target
patch feature map. Patch SIGReg is disabled; local RGB supervision is used to
keep patch features tied to local image content.

### 4. AttributablePredictiveTokenizer

Implementation:

```text
module.py:1281 AttributablePredictiveTokenizer
jepa.py:1015 tokenization call
```

Inputs:

```text
patch basis P_t:       (B, T, N, D)
global context G_t:    (B, T, D)
patch positions:       fixed normalized xy grid
```

Network and assignment:

```text
patch_with_pos = P_t + pos_strength * pos_proj(xy)
patch_key      = MLP(LN(patch_with_pos))
prototype_k    = learned orthogonal token prototype
logits_i,k     = cosine(patch_key_i, prototype_k) * scheduled_logit_scale
               + token_bias_k
               + anchor_lambda * anchor_prior_i,k
A_i,k          = softmax_k(logits_i,k)
```

Notes:

```text
assignment: balanced_softmax
```

In the current implementation, `balanced_softmax` follows the softmax path over
tokens. Balance is encouraged by area/entropy/overlap/prototype/token decorrelation
regularizers and spatial anchors, not by a hard Sinkhorn constraint.

Spatial token pooling:

```text
spatial_values = MLP(P_t + value_pos_strength * pos_emb)
pooled_k       = sum_i A_i,k * spatial_values_i / sum_i A_i,k
area_k         = sum_i A_i,k / N
token_id_k     = fixed orthogonal id embedding
S_k            = LN(Linear(LN([pooled_k, log(area_k), token_id_k])))
```

Outputs:

```text
global token g_t:      (B, T, D)
spatial tokens S_t:    (B, T, K, D)
assignment A_t:        (B, T, N, K)
token area:            (B, T, K)
```

Global-token note:

```text
spatial_only_prediction: True
disable_global_token_training: True
```

The global-token submodules are frozen in the v2.5 construction path. The global
token remains in `emb = [global, spatial_0, ...]` for compatibility and metrics,
but prediction and residual patch reconstruction use spatial tokens only.

### 5. FactorizedSlotPredictor

Implementation:

```text
module.py:2331 FactorizedSlotPredictor
train.py:3509 constructs it
jepa.py:1105 delegates prediction
```

Inputs:

```text
context spatial tokens: (B, history_size, K, D)
context actions:        (B, history_size, D_action)
```

Network:

```text
add time embedding
add shared token-id embedding
set mixer:
  frame_context = mean over K tokens
  token = token + MLP([token, frame_context])
temporal transformer:
  ConditionalBlock transformer over time for each token index
  action embedding conditions the temporal dynamics
```

Config:

```yaml
predictor:
  depth: 1
  heads: 8
  mlp_dim: 384
  dim_head: 64
  dropout: 0.1
```

Output:

```text
predicted spatial tokens S_hat_{t+1}: (B, 1, K, D)
```

### 6. PatchResidualAttributionDecoder

Implementation:

```text
module.py:1749 PatchResidualAttributionDecoder
jepa.py:1108 decode_tokens()
train.py:2640 predicted next decode path
```

Inputs:

```text
predicted spatial tokens S_hat: (B, 1, K, D)
current target patch basis P*_t: (B, 1, N, D)
target next assignment A_{t+1}:  (B, 1, N, K)
```

During training, v2.5.4 decodes predicted tokens with the encoded next-frame
assignment:

```text
decoder_next_assignment = assignment[:, n_preds:]
target_assignment_stopgrad = True
```

So the decoder mask is not separately learned and does not choose whether to
use a token. It reuses tokenizer responsibility. The assignment is detached in
fit mode, which keeps patch loss from directly rewriting the target assignment
for the next frame.

Network:

```text
M_i,k            = normalize(A_{t+1, i,k})
token_patch_i    = sum_k M_i,k * S_hat_k
current_ctx_i    = Linear(LayerNorm(P*_t_i))
pos_ctx_i        = MLP(xy_i)
residual_input_i = token_patch_i
                 + current_strength * current_ctx_i
                 + position_strength * pos_ctx_i
Delta_i          = residual_scale * MLP(LayerNorm(residual_input_i))
P_hat_{t+1,i}    = P*_t_i + Delta_i
```

Config:

```yaml
wm:
  decoder:
    type: patch_residual_attribution_decoder
    hidden_dim: 256
    position_strength: 0.35
    current_strength: 1.0
    residual_scale_init: 0.25
    residual_scale_trainable: True
    mask_eps: 1e-6
```

The decoder deliberately ignores `global_token`. Dense appearance comes from
the current patch basis, and spatial tokens explain the change.

### 7. Patch Local Head

Implementation:

```text
train.py:3496 constructs patch_local_head
train.py:2498 computes patch_local_loss
```

Network:

```text
LayerNorm(D) -> Linear(D, hidden_dim) -> GELU -> Linear(hidden_dim, local_rgb_descriptor_dim)
```

Target:

```text
local RGB descriptor from each image patch
local_grid = 2
```

Purpose:

```text
Keep online patch basis P_t tied to local RGB/edge/object information.
Prevent target patch features from becoming purely self-defined abstract codes.
```

## Loss Design

The total fit loss is:

```text
loss =
  structured_pred_loss
  + sigreg_loss
  + attr_reg_loss
  + decoder_shortcut_weighted_loss
  + patch_local_weighted_loss
```

Implementation:

```text
train.py:3004 structured_pred_loss
train.py:3025 sigreg_loss
train.py:3032 attr_reg_loss
train.py:3042 patch_local_weighted_loss
train.py:3045 total loss
```

### Structured Prediction

```text
structured_pred_loss =
  spatial_next.weight * spatial_next_loss
  + patch_next.weight * patch_next_loss
```

Active in v2.5.4:

```text
spatial_next_loss:
  MSE(S_hat_{t+1}, stopgrad(S_{t+1}))

patch_next_loss:
  assignment-responsibility patch feature loss
```

Patch feature loss uses:

```text
SmoothL1(P_hat, P*) + cosine_weight * (1 - cosine(P_hat, P*))
```

with focal weighting and assignment responsibility:

```text
patch_responsibility.enabled: True
patch_focal.mode: additive
patch_focal.cosine_weight: 0.5
```

Inactive in v2.5.4 fit:

```text
global_next
patch_current
patch_tf_next
delta_patch
decoder_shortcut
patch target SIGReg
patch recon SIGReg
patch stat loss
joint SIGReg
```

### Attribution Regularization

Config:

```yaml
loss:
  attr_reg:
    sharp_weight: 0.0
    entropy_band_weight: 0.02
    overlap_weight: 0.05
    area_weight: 0.12
    proto_weight: 0.01
    token_decorr_weight: 0.05
    token_decorr_rho: 0.3
    anchor_weight: 0.02
    pi_min: 0.025
    pi_max: 0.45
    entropy_min: 0.20
    entropy_max: 1.25
    dead_pi_threshold: 0.01
    dominant_pi_threshold: 0.50
```

Interpretation:

```text
area:
  discourage dead or dominant tokens

entropy band:
  avoid both fully uniform and overly hard assignment

overlap:
  discourage tokens from taking the same patches

prototype/token decorrelation:
  discourage token content collapse

anchor:
  keep the 2x4 spatial prior available without forcing trainable centers
```

### SIGReg

Stage 1 and stage 2 both use SIGReg only on spatial tokens for training.

```yaml
loss:
  sigreg:
    global_weight: 0.0
    patch_target_weight: 0.0
    patch_recon_weight: 0.0
    patch_stat_weight: 0.0
    joint_weight: 0.0
    patch_num_patches: 16
    kwargs:
      knots: 17
      num_proj: 64
```

Training signal:

```text
sig_spatial_loss = SIGReg(rearrange(spatial_emb, "b t k d -> t (b k) d"))
```

Validation may still log metric-only SIGReg values for global/patch/joint, but
they do not contribute to fit loss when their weights are zero.

## Stage 1

Stage 1 is the base v2.5.4 run.

Config:

```text
config/train/wt_lewm_v2_5_4.yaml
```

Run:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v254-residual-patch-dynamics-bs128-p14-vit12-pusht-wandb

Output dir:
/workspace/stable_worldmodel/wt-v254-residual-patch-dynamics-bs128-p14-vit12-pusht-wandb
```

Core settings:

```yaml
trainer:
  max_epochs: 10
  precision: bf16
  gradient_clip_val: null

loader:
  batch_size: 128

optimizer:
  type: AdamW
  lr: 5e-5
  decoder_lr: 1e-4
  weight_decay: 1e-3

wm:
  type: wt_lewm_v2_5_4_attributable
  representation: residual_patch_dynamics_attributable_tokens
  history_size: 3
  num_preds: 1
  embed_dim: 192
  num_spatial_tokens: 8
  spatial_only_prediction: True
  disable_global_token_training: True
  target_assignment_stopgrad: True

loss:
  spatial_next:
    weight: 0.25
  patch_next:
    weight: 1.0
  patch_local:
    weight: 5.0
  sigreg:
    spatial_weight: 0.02
```

Stage 1 was treated as the first six epochs of this run. The epoch 6 object
checkpoint became the stage 2 initialization point:

```text
/workspace/stable_worldmodel/wt-v254-residual-patch-dynamics-bs128-p14-vit12-pusht-wandb/wt_lewm_v2_5_4_residual_patch_dynamics_p14_vit12_pusht_epoch_6_object.ckpt
```

Stage 1 interpretation:

```text
Good:
  target and teacher-forced PCA became visually much cleaner than earlier v2.5.3
  residual patch design avoided the broad-template failure

Limitation:
  next patch / next spatial losses reached a plateau after about epoch 5-6
```

## Stage 2

Stage 2 is a fine-tune from the stage 1 epoch 6 model-object checkpoint.
It is not a Lightning optimizer resume. The model weights are loaded strictly,
then optimizer and LR scheduler start fresh.

Implementation:

```text
train.py:3730 loads wm.init_model_object_ckpt
train.py:3754 creates fresh optimizers
```

Config:

```text
config/train/wt_lewm_v2_5_4_stage2.yaml
```

Current kept run:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v254-stage2-e6-lr15e5-dec2e5-sig001-pnext15-wandb

Local log:
/workspace/stable_worldmodel/wt-v254-stage2-e6-lr15e5-dec2e5-sig001-pnext15-wandb.log

tmux:
wt_v254_stage2_lr15e5
```

Stage 2 settings:

```yaml
defaults:
  - wt_lewm_v2_5_4
  - _self_

trainer:
  max_epochs: 4

optimizer:
  lr: 1.5e-5
  decoder_lr: 2e-5

wm:
  init_model_object_ckpt: /workspace/stable_worldmodel/wt-v254-residual-patch-dynamics-bs128-p14-vit12-pusht-wandb/wt_lewm_v2_5_4_residual_patch_dynamics_p14_vit12_pusht_epoch_6_object.ckpt

loss:
  spatial_next:
    weight: 0.25
  patch_next:
    weight: 1.5
  patch_local:
    weight: 1.0
  sigreg:
    spatial_weight: 0.01
```

Stage 2 rationale:

```text
patch_next.weight: 1.0 -> 1.5
  put more pressure on next patch prediction after stage 1 reached a plateau

sigreg.spatial_weight: 0.02 -> 0.01
  keep token health constraint, but reduce chance of SIGReg dominating fine-tune

patch_local.weight: 5.0 -> 1.0
  stage 2 observed local-loss spikes when this stayed high

lr / decoder_lr lowered
  fine-tuning from epoch 6 did not benefit from restarting near 1e-4
```

Short LR probes before the current kept run:

```text
lr=2e-5, decoder_lr=3e-5:
  stable, but early structured loss drifted up toward 0.18-0.19

lr=1e-5, decoder_lr=1.5e-5:
  more conservative, but no clear descent by about global_step=3100

lr=1.5e-5, decoder_lr=2e-5:
  current compromise; kept for epoch 1 validation rather than continuing
  frequent early restarts
```

## Diagnostics To Watch

Primary convergence metrics:

```text
fit/patch_next_loss
fit/spatial_next_loss
fit/structured_pred_loss
validate/patch_next_loss_epoch
validate/spatial_next_loss_epoch
validate/structured_pred_loss_epoch
```

Token health:

```text
effective_token_count_metric
spatial_area_min_metric
spatial_area_max_metric
dead_token_rate_metric
dominant_token_rate_metric
spatial_content_token_cosine_offdiag_mean_metric
spatial_token_cosine_offdiag_mean_metric
```

Patch feature health:

```text
target_patch_near_constant_metric
target_patch_variance_per_dim_mean_metric
pred_next_patch_recon_near_constant_metric
pred_next_patch_recon_variance_per_dim_mean_metric
patch_local_loss_metric
patch_local_weighted_loss
```

Visualizations:

```text
teacher-forced next PCA:
  should preserve local object shape and not collapse into a broad position template

prediction panel:
  predicted next feature PCA should retain object-local structure
  delta error should concentrate near moving/contact regions

slot identity panel:
  tokens can be sparse, but should not die down to only 1-2 active channels
```

## Current Interpretation

v2.5.4 is the cleanest version so far because it separates:

```text
local appearance:
  current dense patch basis P*_t

dynamics:
  predicted residual from spatial tokens

responsibility:
  tokenizer assignment A_t reused by decoder and patch loss
```

The current open question is not numerical stability. Training is stable. The
open question is whether stage 2 can reduce `patch_next` and `spatial_next`
after the epoch 6 plateau without damaging token health.
