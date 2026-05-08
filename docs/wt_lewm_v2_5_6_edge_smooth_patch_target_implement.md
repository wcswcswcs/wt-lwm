# WT-LeWM v2.5.6 Edge-Smooth Patch Target Health

Date: 2026-05-08

## Motivation

v2.5.5 fixed target patch collapse, but epoch 5 target PCA became visually
noisy: high-variance, non-constant, and very decorrelated, yet less cleanly
object-aligned. v2.5.6 keeps the successful anti-collapse part, but changes the
health objective from "make patch targets diverse" to:

```text
different enough to avoid collapse
bounded enough to avoid noisy over-decorrelation
smooth where RGB/edge evidence says the image is locally smooth
free to jump at object/contact boundaries
```

## Pipeline

The model pipeline is unchanged from v2.5.5:

```text
RGB frames
  -> ViT-tiny/14, 12-layer encoder
  -> online patch adaptor
  -> balanced attributable spatial tokens
  -> spatial-only predictor with action conditioning
  -> residual attribution patch decoder
  -> EMA adaptor target patch features
  -> losses and diagnostics
```

The architectural modules remain in:

```text
train.py
  attributable_wtlejepa_v25_forward()
  _patch_target_health_loss()

module.py
  AttributablePredictiveTokenizer
  PatchResidualAttributionDecoder

config/train/wt_lewm_v2_5_6.yaml
```

## Patch Target Health v2.5.6

Let online patch features be:

```text
P: (B, T, N, D)
```

The health loss first layer-normalizes each patch feature and removes the
spatial mean per frame:

```text
Z = LayerNorm(P)
R = Z - mean_N(Z)
```

v2.5.6 uses four terms.

### 1. Weak Residual SIGReg

This is retained only as a weak anti-collapse term:

```yaml
residual_sig_weight: 0.001
```

It is much weaker than v2.5.5 because patch targets already have enough
variance and should not be pushed toward noisy full decorrelation.

### 2. Variance Band

v2.5.5 only penalized too-low variance. v2.5.6 uses lower and upper bands:

```text
L_spatial_var =
  ReLU(spatial_std_floor - std_N(R))^2
  + ReLU(std_N(R) - spatial_std_ceil)^2

L_dim_var =
  ReLU(dim_std_floor - std_batch(R))^2
  + ReLU(std_batch(R) - dim_std_ceil)^2
```

Config:

```yaml
spatial_std_floor: 0.20
spatial_std_ceil: 0.65
dim_std_floor: 0.04
dim_std_ceil: 1.25
spatial_var_weight: 0.03
dim_var_weight: 0.03
```

The goal is to avoid both constant features and noisy over-expanded features.

### 3. Local RGB/Edge Anchor

The existing patch-local descriptor is still used:

```text
local RGB cells
RGB mean/std
Sobel edge mean/max
```

The learned patch feature must remain predictive of this local descriptor via
the patch-local head:

```yaml
local_weight: 5.0
```

This keeps the target features connected to RGB, edge, and object-local
information without introducing an external model.

### 4. Edge-Aware Smoothness

v2.5.6 adds smoothness only between neighboring patches whose RGB/edge
descriptors indicate the same local region.

For horizontal and vertical neighboring patches:

```text
feature_diff = ||Z_i - Z_j||^2
rgb_weight   = exp(-||rgb_i - rgb_j||^2 / (2 sigma_rgb^2))
edge_weight  = exp(-edge_strength * edge_ij / mean(edge))
weight       = rgb_weight * edge_weight

L_edge_smooth = weighted_mean(feature_diff)
```

Config:

```yaml
edge_smooth_weight: 0.02
smooth_rgb_sigma: 0.15
smooth_edge_strength: 1.0
```

This encourages smooth features inside background/object regions, while still
allowing discontinuities at visible edges and contact boundaries.

## Active Losses

v2.5.6 inherits v2.5.5/v2.5.4 dynamics losses:

```yaml
patch_next.weight: 1.0
spatial_next.weight: 0.25
patch_current.weight: 0.0
patch_tf_next.weight: 0.0
sigreg.patch_target_weight: 0.0
sigreg.patch_recon_weight: 0.0
sigreg.patch_stat_weight: 0.0
```

SIGReg remains on spatial tokens, not raw patch targets. Patch target health is
the only direct target-patch regularizer.

## Main Diagnostics

Monitor:

```text
patch_target_health_edge_smooth_loss_metric
patch_target_health_spatial_low_loss_metric
patch_target_health_spatial_high_loss_metric
patch_target_health_dim_low_loss_metric
patch_target_health_dim_high_loss_metric
patch_spatial_residual_std_mean_metric
patch_spatial_residual_std_max_metric
patch_residual_dim_std_mean_metric
target_patch_near_constant_metric
target_patch_variance_per_dim_mean_metric
target_patch_variance_per_dim_min_metric
target_patch_cosine_offdiag_mean_metric
patch_next_loss
spatial_next_loss
effective_token_count
spatial_dead_token_rate
```

Expected improvement over v2.5.5:

```text
target PCA should become less checkerboard/noisy,
while near_constant remains 0 and token usage remains healthy.
```
