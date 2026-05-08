# WT-LeWM v2.5.2 No-Global Shared Responsibility

Date: 2026-05-06

## Goal

v2.5.2 keeps the v2.5.1 shared-responsibility idea, but removes the collapsed
global token from the training path.

The model must carry predictive state through attributable spatial tokens:

```text
assignment -> token pooling -> decoder mask -> per-token patch loss
```

The decoder is not allowed to learn an independent mask, and patch feature targets
are anchored to local RGB/edge information from the image.

## Pipeline

```text
RGB frames x_{0:T}
  -> ViT-tiny/14, 12 layers
  -> raw patch tokens
  -> PatchBasisTransformerAdaptor
       online patch feature map P
  -> EMA PatchBasisTransformerAdaptor
       target patch feature map P_ema
  -> AttributablePredictiveTokenizer
       spatial assignment A: (B, T, N, K)
       spatial tokens S: (B, T, K, D)
  -> FactorizedSlotPredictor
       input state: S only, no global token
       action-conditioned next spatial tokens S_hat
  -> AttributionDecoder
       global input is zero placeholder
       decoder mask is A, not learned
       predicted next patch features P_hat
  -> losses
       spatial next token loss
       shared-responsibility patch next loss
       local RGB/edge anchor
       spatial-token SIGReg only
       attribution balance/decorrelation regularizers
```

## Module Design

### Encoder

Code:

```text
train.py model construction branch for wm.type=wt_lewm_v2_5_2_attributable
jepa.py AttributableWTJEPA.encode()
```

Input:

```text
pixels: (B, T, 3, H, W)
```

Output:

```text
raw_cls:          (B*T, D_vit)
raw_patch_tokens: (B*T, N, D_vit)
```

The ViT is trainable. Patch size is 14 at image size 224, so `N=16*16=256`.

### PatchBasisTransformerAdaptor

Code:

```text
module.py PatchBasisTransformerAdaptor
```

Input:

```text
raw_cls:          (B*T, D_vit)
raw_patch_tokens: (B*T, N, D_vit)
```

Output:

```text
global_context: (B*T, D)
patch_features: (B*T, N, D)
```

For v2.5.2, `global_context` is still computed for diagnostics/tokenizer
compatibility, but the global token is not used by predictor, decoder, or
SIGReg loss.

### EMA Target Adaptor

Code:

```text
jepa.py AttributableWTJEPA.update_patch_target_ema()
jepa.py AttributableWTJEPA.encode()
```

Output:

```text
target_patch_features: (B, T, N, D)
```

The target patch map is EMA-smoothed from the online patch adaptor. It is used as
the patch prediction target and is detached from the online gradient path.

### AttributablePredictiveTokenizer

Code:

```text
module.py AttributablePredictiveTokenizer
```

Input:

```text
patch_features: (B, T, N, D)
```

Output:

```text
spatial_tokens: (B, T, K, D)
assignment:     (B, T, N, K)
token_area:     (B, T, K)
```

The tokenizer builds `K=8` spatial tokens by assigning every patch to one token
with a balanced/anchored soft assignment. Token pooling uses the same assignment
that later becomes the decoder mask.

The global token output still exists as a diagnostic field for compatibility, but
v2.5.2 sets:

```yaml
wm.spatial_only_prediction: true
wm.disable_global_token_training: true
```

### FactorizedSlotPredictor

Code:

```text
module.py FactorizedSlotPredictor
train.py attributable_wtlejepa_v25_forward()
```

Input:

```text
ctx_spatial_tokens: (B, history_size, K, D)
ctx_actions:        (B, history_size, action_dim)
```

Output:

```text
pred_spatial_tokens: (B, num_preds, K, D)
```

There is no global token in the predictor input or output.

The predictor was updated to accept either:

```text
K spatial token ids
```

or the old:

```text
1 global id + K spatial token ids
```

so v2.5.1 remains compatible.

### AttributionDecoder

Code:

```text
module.py AttributionDecoder
jepa.py AttributableWTJEPA.decode_tokens()
```

Input:

```text
global_token:    zero placeholder, (B, T, D)
spatial_tokens:  (B, T, K, D)
assignment mask: (B, T, N, K)
```

Output:

```text
patch_recon: (B, T, N, D)
mask:        (B, T, N, K)
```

Config:

```yaml
wm.decoder.use_global_context: false
wm.decoder.global_bias_scale: 0.0
wm.decoder.mask_source: assignment
```

The decoder can produce token-conditioned per-patch feature proposals, but the
responsibility mask is the tokenizer assignment. It cannot choose to ignore token
responsibility through a learned mask.

### Local RGB/Edge Anchor

Code:

```text
train.py _local_patch_descriptor()
train.py attributable_wtlejepa_v25_forward()
```

Target descriptor per patch:

```text
local RGB cells
RGB mean
RGB std
Sobel edge mean
Sobel edge max
```

The online patch feature map is passed through `patch_local_head` and supervised
with Smooth L1 against this descriptor.

Config:

```yaml
loss.patch_local.weight: 5.0
```

This is not an image decoder. It is a local-information constraint so the learned
patch target cannot become an arbitrary smooth latent map disconnected from RGB,
edges, and object boundaries.

## Losses

Training loss:

```text
L =
  spatial_next_weight * L_spatial_next
  + patch_next_weight * L_patch_next_shared_resp
  + patch_local_weight * L_local_rgb_edge
  + spatial_sigreg_weight * L_sigreg_spatial
  + L_attr_balance
```

Disabled:

```text
global_next_loss weight = 0
global SIGReg weight = 0
patch target/recon/stat SIGReg weights = 0
current patch recon training weight = 0
teacher-forced next recon training weight = 0
```

The teacher-forced/current decoder paths still run in validation for diagnostics
and visualization.

## Config

Code:

```text
config/train/wt_lewm_v2_5_2.yaml
```

Important settings:

```yaml
wm:
  type: wt_lewm_v2_5_2_attributable
  spatial_only_prediction: true
  disable_global_token_training: true
  planning_cost_mode: spatial

loss:
  global_next:
    weight: 0.0
  spatial_next:
    weight: 0.5
  patch_next:
    weight: 0.25
  patch_local:
    weight: 5.0
  sigreg:
    global_weight: 0.0
    spatial_weight: 0.005
    patch_target_weight: 0.0
    patch_recon_weight: 0.0
    patch_stat_weight: 0.0
```

## Collapse Criteria For Epoch 1

Acceptable:

```text
effective_token_count >= 5.5
dead_token_rate <= 0.25
dominant_token_rate = 0
slot_area_max < 0.45
nonfinite_any_loss_metric = 0
```

Bad:

```text
effective_token_count < 4
dead_token_rate > 0.25
slot_area_max > 0.50
spatial_content_token_cosine_offdiag_mean -> 1.0
pred_spatial_variance_ratio << 1
patch recon visualizations become pure smooth templates
```

Global variance is diagnostic only in v2.5.2 and is not a stop criterion. The
epoch-1 watcher should be launched with:

```text
--ignore-global-collapse
```
