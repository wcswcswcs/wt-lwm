# WT-LeWM v2.5.3 Content-Bound Shared Responsibility

Date: 2026-05-06

This variant keeps the v2.5.2 no-global design and changes only the decoder
path so dense reconstruction must depend on token content.

## Goal

v2.5.2 had acceptable token count for this stage, but decoder shortcut
diagnostics showed almost no penalty after shuffling tokens:

```text
validate/decoder_shortcut_shuffle_margin ~= 0.006
```

That means shared masks were aligned with tokenizer assignment, but decoded
patch features could still be explained mostly by position plus assignment
templates. v2.5.3 directly targets that failure.

## Pipeline

```text
RGB frames
  -> ViT-tiny/12 encoder
  -> EMA patch-basis adaptor target
  -> balanced attributable tokenizer
       spatial tokens S_t: (B, T, K, D)
       assignment A_t: (B, T, N, K)
  -> spatial-only predictor
       predicted next tokens S_hat_{t+1}
  -> attribution decoder with shared assignment
       decoder mask is A_{t+1}
       token content residual is added per token
  -> patch next loss + spatial SIGReg + local patch descriptor loss
  -> sparse decoder shuffle-margin loss
```

No global token is used for prediction, patch reconstruction, or SIGReg.

## Modules

### Patch Basis

Code:

```text
module.py: PatchBasisTransformerAdaptor
jepa.py: AttributableWTJEPA.encode
```

Input:

```text
raw ViT cls:   (B*T, D)
raw patches:   (B*T, N, D)
```

Output:

```text
online patches: (B, T, N, D)
EMA target:     (B, T, N, D)
```

The adaptor depth is currently `0`, so this stays close to the ViT patch basis
while still allowing EMA target tracking.

### Tokenizer

Code:

```text
module.py: BalancedAttributableTokenizer
jepa.py: AttributableWTJEPA.encode
```

Input:

```text
patch basis: (B, T, N, D)
```

Output:

```text
spatial tokens: (B, T, K, D)
assignment:     (B, T, N, K)
spatial_attr:   (B, T, K, N)
```

The assignment is still the single responsibility signal shared by pooling,
decoder masks, and responsibility-weighted patch diagnostics.

### Predictor

Code:

```text
module.py: FactorizedSlotPredictor
train.py: protected_wtlejepa_v25_forward
```

Input:

```text
context tokens: (B, H, K, D)
context actions: (B, H, A)
```

Output:

```text
predicted next spatial tokens: (B, 1, K, D)
```

There is no global token in the predictor state.

### Content-Bound Attribution Decoder

Code:

```text
module.py: AttributionDecoder
train.py: build_model attribution_decoder construction
```

Inputs:

```text
spatial tokens: (B, T, K, D)
assignment:     (B, T, N, K)
position grid:  (N, 2)
```

Design:

```text
patch_ctx_i = position MLP(pos_i)
proposal_{k,i} = contrib_head(S_k + patch_ctx_i)
content_residual_k = content_residual_head(S_k)
proposal_{k,i} += alpha * content_residual_k
recon_i = sum_k assignment_{i,k} * proposal_{k,i}
```

`content_residual_head` is intentionally light:

```text
LayerNorm(D) -> Linear(D, D)
```

The scalar `alpha` is initialized from config:

```yaml
wm.decoder.content_residual_enabled: True
wm.decoder.content_residual_scale_init: 0.5
wm.decoder.content_residual_trainable_scale: True
```

The key behavior is that if `S_k` is shuffled across samples while assignment is
held fixed, the decoded feature should become worse.

## Losses

Main losses:

```text
spatial_next:    same-index next-token prediction
patch_next:      responsibility-weighted next patch feature reconstruction
patch_local:     local RGB descriptor constraint for patch targets
sigreg:          spatial/token only
attr_reg:        area, entropy band, overlap, prototype, token decorrelation
decoder_shortcut sparse anti-shortcut
```

Decoder shortcut training:

```yaml
loss.decoder_shortcut:
  weight: 0.5
  margin: 0.05
  train_every_n_steps: 20
  eval: True
  detach_inputs: True
```

This keeps the extra decoder passes sparse while making shuffle margin a real
training constraint.

`detach_inputs=True` makes the shortcut branch decoder-local:

```text
S_shortcut = stopgrad(S)
A_shortcut = stopgrad(A)
g_shortcut = stopgrad(g)
```

The normal, zero-token, pos-only, and shuffled-token reconstructions used by the
shortcut loss are all decoded from these detached inputs. Gradients therefore
train the attribution decoder to use token content, but they do not directly
pull the tokenizer, patch adaptor, or predictor state. This is the fix for the
first v2.5.3 run, where shuffle margin improved but predicted spatial token
variance collapsed during epoch 1.

## Config

```text
config/train/wt_lewm_v2_5_3.yaml
```

Run name:

```text
wt-v253-content-decoder-bs128-p14-vit12-pusht-wandb
```
