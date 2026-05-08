# WT-LeWM v2.5 Anchored Attributable Tokens: Epoch 1 Report

Date: 2026-05-05

Run:

```text
W&B:
https://wandb.ai/edward20121127/lewm/runs/wt-v25-anchored-p14-vit12-pusht-wandb

Local log:
/workspace/stable_worldmodel/wt-v25-anchored-p14-vit12-pusht-wandb.log

Checkpoint:
/workspace/stable_worldmodel/wt-v25-anchored-p14-vit12-pusht-wandb/wt_lewm_v2_5_anchored_p14_vit12_pusht_epoch_1_object.ckpt

Validation visualizations:
/workspace/stable_worldmodel/wt-v25-anchored-p14-vit12-pusht-wandb/visualizations/epoch_1_step_13933_batch_0_sample_0_slot_identity.png
/workspace/stable_worldmodel/wt-v25-anchored-p14-vit12-pusht-wandb/visualizations/epoch_1_step_13933_batch_0_sample_0_prediction.png
/workspace/stable_worldmodel/wt-v25-anchored-p14-vit12-pusht-wandb/visualizations/epoch_1_step_13933_batch_0_sample_0_teacher_forced_next.png
/workspace/stable_worldmodel/wt-v25-anchored-p14-vit12-pusht-wandb/visualizations/epoch_1_step_13933_batch_0_sample_0_decoder_shortcut.png
/workspace/stable_worldmodel/wt-v25-anchored-p14-vit12-pusht-wandb/visualizations/epoch_1_step_13933_batch_0_sample_0_feature_sanity.png
```

The run completed epoch 1 validation at `global_step=13933`. It automatically entered epoch 2 and was manually stopped at about `global_step=14000` after the epoch 1 evidence was collected.

## Verdict

Stop this run and adjust before continuing.

This run fixed the original all-token collapse, but it developed a different failure mode: token usage collapse. The attribution maps became sharp and the tokens did not all become identical, but one or more tokens were driven almost empty while another token dominated a large fraction of the patch grid.

This is not a NaN/runtime failure. It is a model-objective failure.

## What Worked

Training was numerically stable:

```text
nonfinite_any_loss_metric = 0
GPU memory ~= 21.1 GB
step_time ~= 0.41 s at batch_size=128
grad_norm fell from early ~50-70 range to mostly < 20 after the first half epoch
```

The original v2.5 collapse signature was fixed:

```text
assignment_pmax_mean: 0.624 -> 0.902
assignment_entropy:   0.882 -> 0.276
spatial_content_token_cosine_offdiag_mean: 1.000 -> 0.239
spatial_token_cosine_offdiag_mean:         0.992 -> 0.229
```

So the anchored tokenizer did make tokens different, and it avoided the old `assignment ~= uniform, token cosine ~= 1` failure.

Loss also improved substantially:

```text
fit/loss:         12.01 -> 0.83
fit/sigreg_loss:  11.64 -> 0.29
fit/patch_next_loss: 1.01 -> 0.73
```

Decoder anti-shortcut validation margins were positive:

```text
zero-token margin:    1.066
pos-only margin:      1.231
shuffle-token margin: 0.320
```

This suggests the decoder is not purely position-only, although the visual output is still too smooth.

## What Failed

The slot area distribution collapsed.

Training metrics:

```text
slot_area_min: 0.0929 -> 0.00042
slot_area_max: 0.162  -> 0.461
max observed slot_area_max: 0.543
```

Validation metrics:

```text
validate/slot_area_min_metric_epoch = 0.0010
validate/slot_area_max_metric_epoch = 0.4789
validate/assignment_pmax_mean_metric_epoch = 0.8984
validate/assignment_entropy_metric_epoch = 0.2830
```

Interpretation:

The model learned very sharp attribution, but not balanced attribution. At least one token is nearly dead, and one token explains too much of the spatial field. This violates the v2.5 tokenizer success criteria:

```text
slot_area_min should be > 0.02
slot_area_max should be < 0.45, preferably < 0.35
```

Validation visualization confirms the same pattern:

```text
slot_identity panel:
- tokenizer assignments are sharp and spatially partitioned
- several slots are tiny point/edge responses
- large slots consume broad background-like regions
- decoder masks and predicted masks are still smoother than tokenizer assignments

prediction panel:
- predicted next PCA is still broad and smooth
- next prediction error remains structured around object/contact regions
- patch prediction is learning, but not yet a crisp object-level future explanation
```

The next-token losses are not evidence of healthy dynamics by themselves. They became low early, then rose into a nontrivial range:

```text
validate/global_next_loss_epoch  = 0.3107
validate/spatial_next_loss_epoch = 0.3095
validate/token_next_loss_epoch   = 0.3200
validate/patch_next_loss_epoch   = 0.7243
```

So this is not simply a trivial constant-prediction collapse. The stronger problem is that the tokenizer is not preserving all eight attributable tokens as active channels.

## Selected Timeline

| step | loss | sigreg | patch_next | pmax | entropy | content cosine | area min | area max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 99 | 12.012 | 11.637 | 1.010 | 0.624 | 0.882 | 1.000 | 0.0929 | 0.162 |
| 599 | 8.775 | 8.511 | 0.765 | 0.734 | 0.654 | 0.625 | 0.0205 | 0.316 |
| 2099 | 5.654 | 5.379 | 0.869 | 0.820 | 0.471 | -0.123 | 0.0695 | 0.203 |
| 4299 | 2.054 | 1.681 | 0.739 | 0.797 | 0.544 | -0.096 | 0.0304 | 0.299 |
| 6999 | 1.243 | 0.716 | 0.758 | 0.849 | 0.435 | 0.102 | 0.0043 | 0.303 |
| 8399 | 1.117 | 0.505 | 0.713 | 0.830 | 0.471 | 0.240 | 0.0031 | 0.360 |
| 10599 | 0.847 | 0.330 | 0.636 | 0.855 | 0.403 | 0.305 | 0.0006 | 0.426 |
| 12799 | 0.902 | 0.325 | 0.724 | 0.885 | 0.321 | 0.252 | 0.0006 | 0.492 |
| 13899 | 0.832 | 0.291 | 0.730 | 0.902 | 0.276 | 0.239 | 0.0004 | 0.461 |

## Decision

Do not resume this run.

The current run is useful as a diagnostic success: it proves anchors and token decorrelation can break the original uniform-token collapse. But it should be stopped because the token usage imbalance is persistent and appears in validation.

## Recommended Adjustment

For the next run, keep the anchored tokenizer and ViT-tiny 12-layer setup, but change the tokenizer objective/schedule:

```yaml
wm:
  attribution:
    attr_logit_scale_init: 3.0
    anchor:
      lambda_max: 2.0
      lambda_min: 0.75
      decay_steps: 50000
      sigma_init: 0.45

loss:
  attr_reg:
    sharp_weight: 0.005
    area_weight: 0.10
    overlap_weight: 0.05
    proto_weight: 0.01
    token_decorr_weight: 0.05
    pi_min: 0.05
    pi_max: 0.35
```

Rationale:

```text
1. Reduce early sharpening pressure.
2. Make empty-token penalty much stronger.
3. Keep anchor prior strong for longer, so tokens cannot be competed away too early.
4. Keep decorrelation, because it fixed the original cosine collapse.
```

If this still produces dead tokens, the next structural change should be a target-area or batch-occupancy loss rather than more predictor capacity.
