# WT-LeWM v2.5.1 Shared-Responsibility Attributable Tokens

Date: 2026-05-06

## Current Update

This version keeps the v2.5.1 idea that attribution must be owned by one
responsibility map, but removes the memory-heavy fit-time decoder graph.

Latest implementation changes:

```text
1. Global token is not used by patch reconstruction.
2. Decoder mask is the tokenizer assignment, not a learned mask.
3. Patch loss is normalized per token using that same assignment.
4. Patch target features are anchored by local RGB/edge supervision.
5. Fit-time dense decoder now trains only predicted next reconstruction.
6. Current reconstruction and teacher-forced next reconstruction are validation diagnostics.
7. Predicted-next decoder uses stop-gradient target assignment in fit.
8. Batch size remains 128.
9. Encoder and decoder activation checkpointing are disabled by default.
```

The memory issue was not batch size 128 itself. It came from running three dense
decoder paths during training:

```text
current recon + teacher-forced next recon + predicted next recon
```

With the structural simplification above, a no-checkpoint batch-128 probe passed
to `global_step=720` with about `0.405s/step` and about `17GB` reserved GPU
memory.

## Goal

v2.5.1 makes attributable tokens actually attributable:

```text
assignment A -> token pooling
assignment A -> decoder mask
assignment A -> per-token normalized patch loss
```

This prevents the decoder from freely choosing whether to use a token. If a token
owns a patch region, the same ownership controls the pooled token content, the
patch proposal mixture, and the loss charged to that token.

The model does not require perfectly equal token areas. The acceptable condition
is simpler:

```text
tokenizer assignment should not collapse,
tokens should not die until only one or two remain,
and predicted patch features should keep local object/edge information.
```

## Pipeline

Fit-time pipeline:

```text
RGB frames x: (B, T, 3, 224, 224)
  -> ViT-Tiny/14, 12 layers
       raw cls:   (B, T, H)
       raw patch: (B, T, N, H), N = 16 x 16 = 256
  -> PatchBasisTransformerAdaptor + EMA target adaptor
       online patch feat: (B, T, N, D)
       target patch feat: (B, T, N, D)
  -> local RGB/edge head on online patch feat
       local descriptor pred: (B, T, N, 20)
  -> AttributablePredictiveTokenizer
       global token:   (B, T, D)
       spatial tokens: (B, T, K, D), K = 8
       assignment A:   (B, T, N, K)
  -> FactorizedSlotPredictor
       predicted next tokens: (B, T-1, 1+K, D)
  -> AttributionDecoder
       predicted next patch recon only in fit: D(pred spatial, stopgrad(A_next))
  -> losses and metrics
```

Validation adds diagnostic decoder paths:

```text
current recon:       D(spatial_t, A_t)
teacher-forced next: D(spatial_{t+1}, A_{t+1})
decoder shortcut tests
visualizations
```

## Module Details

### Patch Feature Basis

Code:

```text
module.py: PatchBasisTransformerAdaptor
jepa.py:932 AttributableWTJEPA
train.py: model construction branch for wt_lewm_v2_5_1_attributable
```

Input:

```text
raw cls token:    (B*T, H)
raw patch tokens: (B*T, N, H)
```

Output:

```text
online global context: (B*T, D)
online patch feature:  (B*T, N, D)
target patch feature:  (B*T, N, D), from EMA adaptor
```

Patch-feature SIGReg is disabled. The patch feature space is instead constrained
by direct local RGB/edge supervision from the input image.

### Local RGB/Edge Anchor

Code:

```text
train.py:310 _local_patch_descriptor
train.py:2494 patch_local loss
train.py:3400 patch_local_head construction
jepa.py:945 patch_local_head storage
```

Descriptor per ViT patch:

```text
2 x 2 local RGB cell means: 12 dims
whole patch RGB mean:        3 dims
whole patch RGB std:         3 dims
Sobel edge mean/max:         2 dims
total:                      20 dims
```

Head:

```text
patch feature z_i
  -> LayerNorm
  -> Linear(D, hidden)
  -> GELU
  -> Linear(hidden, 20)
```

Loss:

```text
SmoothL1(local_head(z_i), fixed_rgb_edge_descriptor_i)
```

This is not an external model. It is a local pixel-information anchor that keeps
target patch features from becoming a closed-loop smooth template.

### AttributablePredictiveTokenizer

Code:

```text
module.py:1281 AttributablePredictiveTokenizer
jepa.py:932 AttributableWTJEPA.encode
```

Input:

```text
online patch feature: (B, T, N, D)
global context:       (B, T, D)
```

Network:

```text
patch/key projection + 2D position
  -> prototype logits
  -> anchor prior logits
  -> balanced assignment A
```

Pooling:

```text
S_k = sum_i A_{i,k} V_i / (sum_i A_{i,k} + eps)
```

Output:

```text
global_emb:   (B, T, D)
spatial_emb:  (B, T, K, D)
assignment:   (B, T, N, K)
spatial_attr: (B, T, K, N)
emb:          (B, T, 1+K, D)
```

### Predictor

Code:

```text
module.py: FactorizedSlotPredictor
train.py: model construction branch for wt_lewm_v2_5_1_attributable
```

Input:

```text
context tokens:  (B, history_size=3, 1+K, D)
context actions: encoded action sequence
```

Output:

```text
predicted next global/spatial tokens: (B, T-1, 1+K, D)
```

The global token is still predicted and regularized, but it does not participate
in patch reconstruction.

### AttributionDecoder

Code:

```text
module.py:1568 AttributionDecoder
jepa.py:1104 AttributableWTJEPA.decode_tokens
train.py:2574 decoder_next_assignment stop-gradient fit target
```

Input:

```text
spatial tokens: (B, T, K, D)
assignment A:   (B, T, N, K)
```

v2.5.1 decoder settings:

```yaml
wm.decoder.use_global_context: false
wm.decoder.global_bias_scale: 0.0
wm.decoder.mask_source: assignment
wm.decoder.use_checkpoint: false
```

Network:

```text
spatial token s_k + patch position p_i
  -> contribution head
  -> per-token patch proposal y_{i,k}
```

Mixture:

```text
M_{i,k} = A_{i,k}
recon_i = sum_k M_{i,k} y_{i,k}
```

The learned decoder `mask_head` is frozen when `mask_source=assignment`, because
it is not used in this path.

### Stop-Gradient Target Assignment

Code:

```text
train.py:2572 target_assignment_stopgrad
train.py:2574 decoder_next_assignment
```

In fit:

```text
A_next_target = stopgrad(A_next)
pred_next_recon = D(pred_tokens, A_next_target)
patch_next_loss = responsibility_loss(pred_next_recon, target_patch_next, A_next_target)
```

This keeps assignment as the shared responsibility target without letting
`patch_next` backprop through the future-frame label-side assignment graph.

In validation, assignment is not detached for diagnostics, but gradients are off.

## Losses

Active fit losses:

```text
global_next_loss
spatial_next_loss
patch_next_loss
patch_local_loss
attr_reg losses
SIGReg on global token
SIGReg on spatial tokens
```

Validation-only or metric-only:

```text
patch_current_loss
patch_tf_next_loss
decoder shortcut diagnostics
patch target/recon/stat SIGReg metrics
```

Disabled in fit:

```text
patch_current.weight = 0.0
patch_tf_next.weight = 0.0
delta_patch.weight = 0.0
sigreg.patch_target_weight = 0.0
sigreg.patch_recon_weight = 0.0
sigreg.patch_stat_weight = 0.0
decoder_shortcut.weight = 0.0
```

Shared-responsibility patch loss:

```text
e_i = patch_feature_error(pred_i, target_i)
L_k = sum_i A_{i,k} w_i e_i / (sum_i A_{i,k} w_i + eps)
L_patch = mean_k L_k
```

Each active token receives its own normalized patch loss. Small object tokens are
not washed out by background area.

## Configuration

Code:

```text
config/train/wt_lewm_v2_5_1.yaml
```

Key settings:

```yaml
loader:
  batch_size: 128

wm:
  type: wt_lewm_v2_5_1_attributable
  num_spatial_tokens: 8
  target_assignment_stopgrad: true
  encoder_gradient_checkpointing: false
  decoder:
    mask_source: assignment
    global_bias_scale: 0.0
    use_global_context: false
    use_checkpoint: false

loss:
  patch_next:
    weight: 0.25
  patch_current:
    weight: 0.0
  patch_tf_next:
    weight: 0.0
  patch_local:
    weight: 1.0
  sigreg:
    global_weight: 0.09
    spatial_weight: 0.01
    patch_target_weight: 0.0
    patch_recon_weight: 0.0
    patch_stat_weight: 0.0
```

## Smoke Tests

No-checkpoint batch-128 memory probe:

```text
config: wt_lewm_v2_5_1
wandb: disabled
eval visualization: disabled
limit_train_batches: 360
result: passed
global_step: 720
step_time: about 0.405-0.413 s
reserved GPU memory at checkpoint: about 17.37 GB
```

Stop-gradient assignment smoke test:

```text
limit_train_batches: 20
result: passed
global_step: 40
step_time: about 0.401-0.402 s
reserved GPU memory at checkpoint: about 17.05 GB
```

These tests show that the current v2.5.1 graph can run at batch size 128 without
activation checkpointing. The remaining question is not runtime stability, but
whether epoch-1 learning avoids token/representation collapse.

## Epoch-1 Collapse Monitoring

The run is acceptable through epoch 1 if:

```text
nonfinite_any_loss_metric = 0
effective_token_count_metric stays clearly above 2
dead_token_rate_metric does not trend toward most tokens dead
slot_area_max_metric does not approach one-token dominance
assignment_entropy_metric does not go to uniform or near-zero pathology
spatial_content_token_cosine_offdiag_mean_metric does not return to 1
target_global_variance_metric does not collapse toward 1e-7
target_spatial_variance_metric remains nontrivial
patch_next_loss and visualizations improve without becoming position-only templates
```

The watcher should inspect both logs and validation visualizations at epoch 1.
A low patch loss alone is not enough; predicted feature PCA and responsibility
maps must remain meaningful.
