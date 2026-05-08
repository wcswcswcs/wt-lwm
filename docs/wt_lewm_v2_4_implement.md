# WT-LeWM v2.4 Query-Dynamics 实现说明

本文档记录当前 v2.4 的真实实现，而不是最初设计草案。当前 v2.4 的核心方向是：**弃用 slot-attention / adaptive slot 那套机制，改成 query token 表征；保留 LWM 风格的 trainable ViT 前端；打开 dynamics patch-next 训练；用 EMA adaptor 作为 patch reconstruction target；用 decoder anti-shortcut 诊断和稀疏训练约束 decoder 必须使用 query content。**

当前主配置：

```text
config/train/wt_lewm_v2_4.yaml
```

当前实验名：

```text
wt_lewm_v2_4_query_dynamics_sep_rope_sigreg
```

注意：代码中很多变量仍然叫 `slot_emb`、`slot_next_loss`、`slot_recon_masks`。在 v2.4 query 模式下，这些名字基本是历史遗留，语义上应该读作：

```text
slot == query token
slot_next_loss == query_next_loss
slot_recon_masks == patch-to-query attention masks
active_gate == all-one query gate
```

---

## 1. v2.4 要解决的问题

v2.3 EUPE + slot 路线里，实验暴露了两个主要问题：

```text
1. slot identity / slot assignment 不稳定，slot index 很难成为可预测概念。
2. decoder 容易学成位置模板，current recon 和 next recon 都不够可靠。
```

v2.4 的调整是：

```text
1. 不再用 slot attention 迭代竞争 patch。
2. 用 ConceptQueryTransformerAdaptor 直接产出固定 index 的 query tokens。
3. global token 和 query token 明确分工，global 不再 fuse queries。
4. decoder 不再使用 global shortcut，只让 patch queries cross-attend 到 query tokens。
5. patch target 使用 EMA adaptor，降低 target adaptor 漂移。
6. dynamics patch-next、teacher-forced next、delta prediction 全部保持训练。
7. 加强 SIGReg / patch statistics，约束 global、queries、patch target、recon feature 的分布健康。
```

---

## 2. 总 Pipeline

输入：

```text
pixels: (B, T, 3, 224, 224)
action: (B, T, A)
```

当前配置：

```text
history_size = 3
num_preds = 1
patch_size = 14
num_patches = (224 / 14)^2 = 256
embed_dim = slot_dim = 192
num_queries = 8
```

必要主干 pipeline：

```text
RGB frames
  -> trainable ViT encoder
  -> ConceptQueryTransformerAdaptor
       global token + query tokens + online patch features
  -> FactorizedSlotPredictor(action)
       predicted next global/query tokens
  -> PatchQueryCrossAttentionDecoder
       patch feature recon / next prediction / delta
  -> training losses
```

训练时还有两条辅助旁路，但它们不是 state 主干：

```text
EMA adaptor:
  只产生 patch reconstruction target。

ConceptQueryStateBuilder:
  只做 diagnostic assignment + 旧接口兼容。
```

---

## 3. Frontend Encoder

实现位置：

```text
train.py
run()
encoder = spt.backbone.utils.vit_hf(...)
```

v2.4 不使用 EUPE。它走原 LWM 风格的 trainable ViT：

```python
encoder = spt.backbone.utils.vit_hf(
    cfg.encoder_scale,
    patch_size=cfg.patch_size,
    image_size=cfg.img_size,
    pretrained=False,
    use_mask_token=False,
)
```

当前配置：

```text
encoder_scale = tiny
patch_size = 14
img_size = 224
pretrained = False
```

输入输出：

```text
input:
  pixels_flat: (B*T, 3, 224, 224)

output:
  hidden.last_hidden_state: (B*T, 1+N, D_enc)
  raw_cls: (B*T, D_enc)
  raw_patches: (B*T, N, D_enc)
```

当前 tiny ViT 下，通常：

```text
D_enc = 192
N = 256
```

重要限制：

```text
v2.4 不是 frozen EUPE。
v2.4 也不是外部预训练 visual feature teacher。
patch target 来自当前 trainable encoder hidden，再经过 EMA adaptor。
```

这意味着 EMA 只稳定 adaptor，不稳定整个 encoder。encoder 本身仍然在线更新。

---

## 4. ConceptQueryTransformerAdaptor

实现位置：

```text
module.py
class ConceptQueryTransformerAdaptor
```

职责：

```text
把 ViT raw cls/patch tokens 转成 world-model 空间的：
1. global token
2. dense patch feature map
3. fixed-index concept/query seed tokens
```

输入：

```text
raw_cls: (B*T, D_enc)
raw_patches: (B*T, N, D_enc)
```

输出：

```text
global_init: (B*T, D)
patch_features: (B*T, N, D)
concept_seeds: (B*T, K, D)
diagnostics: dict
```

当前配置：

```text
D = 192
K = 8
depth = 6
heads = 6
dim_head = 32
mlp_ratio = 4.0
residual_scale_init = 0.1
concept_init_scale = 1.0
```

内部结构：

```text
raw_cls
  -> LayerNorm
  -> Linear(D_enc -> D)
  -> LayerNorm
  -> global0 + global_token_bias

raw_patches
  -> LayerNorm
  -> Linear(D_enc -> D)
  -> LayerNorm
  -> patches0 + learned_patch_pos_embedding

learned concept_tokens: (1, K, D)

tokens0 = concat(global0, concept_tokens, patches0)
tokens0 -> depth 个 NonCausalTransformerBlock
delta = out_norm(x)
tokens = tokens0 + tanh(res_scale) * delta
```

这里的 concept/query tokens 和 patch tokens 在 adaptor 内部做 full self-attention。因此 query token 获取图像信息的主要地方是 adaptor，而不是后面的 tokenizer。

输出切分：

```text
global_init = tokens[:, 0]
concept_seeds = tokens[:, 1 : 1+K]
patch_features = tokens[:, 1+K :]
```

关键诊断：

```text
adaptor_res_scale_metric
adaptor_output_norm_mean_metric
adaptor_output_norm_std_metric
patch_feature_drift_metric
raw_eupe_to_adapted_cosine_metric
```

注：`raw_eupe_to_adapted_cosine_metric` 是历史命名，在 v2.4 中实际是 raw ViT projected patch 与 adapted patch 的 cosine。

---

## 5. EMA Target Adaptor

实现位置：

```text
jepa.py
JointAdaptiveWTJEPA.update_patch_target_ema()

train.py
class PatchTargetEMACallback
```

配置：

```yaml
wm:
  patch_target:
    mode: ema_adaptor
    ema_tau: 0.996
```

机制：

```text
online adaptor: A_theta
EMA adaptor: A_bar
```

训练开始：

```text
A_bar <- A_theta
```

每个 train batch 结束：

```text
A_bar <- tau * A_bar + (1 - tau) * A_theta
```

当前实现中的 patch target：

```text
online patches = A_theta(raw_cls, raw_patches).patch_features
target patches = A_bar(raw_cls, raw_patches).patch_features
```

用途区分：

```text
online patches:
  用于 tokenizer / query state / online patch SIGReg

EMA target patches:
  用于 patch_current / patch_next / patch_tf_next / delta_patch 的 target
```

重要 caveat：

```text
EMA 只包住 adaptor，不包住 ViT encoder。
raw_cls/raw_patches 仍然来自当前在线 encoder。
所以 target 不是完全静态 teacher，而是“在线 encoder + EMA adaptor”。
```

记录的 target drift 指标：

```text
online_to_target_patch_mse_metric
online_to_target_patch_cosine_metric
online_patch_norm_mean_metric
online_patch_norm_std_metric
target_patch_norm_mean_metric
target_patch_norm_std_metric
```

---

## 6. ConceptQueryStateBuilder

实现位置：

```text
module.py
class ConceptQueryStateBuilder
```

职责：

```text
使用 adaptor 产出的 concept_seeds 作为 world query tokens。
不做 slot attention。
不做 hard/soft gate。
只做 diagnostic patch-to-query assignment、旧 slot 接口兼容。
```

输入：

```text
patches: (B, T, N, D)
init_slots / concept_seeds: (B, T, K, D)
```

输出：

```text
slots/query_tokens: (B, T, K, D)
assignment: (B, T, N, K)
object_gate: (B, T, K), 全 1
gate_hard: (B, T, K), 全 1
gate_logits: (B, T, K), 全 0
```

内部结构：

```text
queries = concept_seeds
queries = queries + query_refine(queries)

patch_proj = patch_to_slot(LayerNorm(patches))
slot_proj = LayerNorm(queries)
logits = patch_proj @ slot_proj / sqrt(D) / temperature
assignment = softmax(logits, dim=query)
```

当前配置：

```yaml
wm:
  representation: qformer
  qformer:
    assignment_temperature: 1.0
    refine_queries: False
```

这里的 `assignment` 不是训练所必须的 routing mask。它主要用于：

```text
1. 可视化 patch-to-query 分工。
2. 记录 assignment entropy / pmax。
3. 判断 query token 是否关注不同空间区域。
```

与旧 slot 模型的区别：

```text
旧 slot:
  patch -> slot competition -> slot update -> gate -> decoder mask

v2.4 query:
  adaptor 已经产出主 queries
  state builder 只做 diagnostic / compatibility
  assignment 只是 diagnostic
```

因此，从主干架构角度看，`ConceptQueryStateBuilder` 不是完整 tokenizer。它目前保留主要是为了复用旧 `JointAdaptiveWTJEPA` 接口和可视化指标；相比旧 `QFormerQueryTokenizer`，它已经去掉了 fallback learned queries、tokenizer 自己持有的 `slot_id_embedding`，并在当前配置里关闭了额外 query refine MLP。

---

## 7. Global Token 与 Query Token 的角色分工

实现位置：

```text
jepa.py
JointAdaptiveWTJEPA._fuse_global()
```

当前配置：

```yaml
wm:
  global_fuse_queries: False
```

因此：

```text
global_emb = adaptor global token
```

不会再做：

```text
global_emb = global + f(pool(queries))
```

这次修改的目的：

```text
global:
  负责全局状态、整体 dynamics、planning global cost。

queries:
  负责局部 / concept / object-like patch reconstruction 信息。

decoder:
  当前配置 include_global=False，因此 decoder 不能直接靠 global token 重建 patch map。
```

如果 future config 打开 `global_fuse_queries=True` 或 decoder `include_global=True`，global/query 角色会重新变得混合，需要单独记录。

---

## 8. State Embedding

实现位置：

```text
jepa.py
JointAdaptiveWTJEPA.encode()
```

encode 后的核心 state：

```text
global_emb: (B, T, D)
slot_emb/query_emb: (B, T, K, D)
emb: (B, T, 1+K, D)
```

拼接方式：

```python
info["emb"] = torch.cat([global_emb[:, :, None], slots], dim=2)
```

当前形状：

```text
B: batch size
T: frames in sampled trajectory window
K: 8 query tokens
D: 192

emb: (B, T, 9, 192)
```

维度约束：

```text
slot_dim 必须等于 embed_dim。
```

原因：

```text
global token 和 query tokens 会 concat 到同一个 token axis，
并交给同一个 predictor。
```

---

## 9. FactorizedSlotPredictor

实现位置：

```text
module.py
class FactorizedSlotPredictor
```

虽然名字叫 SlotPredictor，v2.4 中它预测的是：

```text
[global, query_0, ..., query_7]
```

输入：

```text
ctx_emb: (B, history_size, 1+K, D)
ctx_action: (B, history_size, D_action_emb)
```

当前配置：

```yaml
wm:
  history_size: 3
  num_preds: 1

predictor:
  depth: 4
  heads: 8
  mlp_dim: 1024
  dim_head: 64
  dropout: 0.1
```

输出：

```text
pred_emb: (B, history_size, 1+K, D)
```

对齐方式：

```text
ctx_emb = emb[:, :history_size]
tgt_emb = emb[:, num_preds:]
```

当 `num_preds=1` 时，predictor 第 i 个输出对齐输入窗口后移一帧的 target。

内部结构：

```text
1. 加 time_pos_embedding。
2. 加 token id embedding：
   - global token 有单独 global_id_embedding
   - query tokens 复用 adaptor.concept_tokens 作为 id embedding
3. set_mixer:
   - 每帧内部取 frame_context = mean(tokens)
   - concat(token, frame_context)
   - MLP residual 混合同一帧 tokens
4. temporal transformer:
   - 将 (B, T, M, D) reshape 成 (B*M, T, D)
   - 每个 token index 沿时间建模
   - action embedding 作为 ConditionalBlock 条件输入
```

作用：

```text
global_next:
  预测下一帧 global token。

query_next:
  预测下一帧同 index query token。
```

这里仍然是假设 query index 是固定语义的，所以 `slot_next_loss` 是 same-index MSE，而不是 Hungarian matching。

---

## 10. PatchQueryCrossAttentionDecoder

实现位置：

```text
module.py
class PatchQueryCrossAttentionDecoder
class PatchQueryCrossAttentionBlock
```

职责：

```text
从 global/query state 解码 dense patch feature map。
```

当前配置：

```yaml
wm:
  decoder:
    type: patch_query_cross_attention
    depth: 1
    heads: 6
    dim_head: 32
    hidden_dim: 512
    include_global: False
    global_context_scale: 0.0
    query_residual_scale: 0.0
    learned_patch_queries: False
    patch_pos_strength: 1.0
    use_rope: True
    rope_base: 10000.0
    learned_query_positions: True
    slot_id_strength: 0.0
```

输入：

```text
global_token: (B, T, D)
queries: (B, T, K, D)
object_gate: (B, T, K), v2.4 中全 1
```

输出：

```text
recon: (B, T, N, D)
delta_recon: (B, T, N, D)
aux_recon: None in v2.4
masks: (B, T, N, K)
```

当前 decoder 的重点设计：

```text
1. include_global=False
   context 里只有 query tokens，不给 global shortcut。

2. learned_patch_queries=False
   不给每个 patch 一个自由 learned query。
   只有一个共享 patch query，再加显式 patch position embedding。

3. patch_pos_strength=1.0
   每个 patch 的位置通过 MLP(x, y) 加到 shared patch query 上。

4. use_rope=True
   patch query 和 query context 的 cross-attention 使用 2D RoPE。

5. query_residual_scale=0.0
   cross-attention block 中：
   x = x * query_residual_scale + attention_output
   因此 patch position query 不会作为强 residual template 直接流到输出。
```

具体过程：

```text
queries -> context: (B*T, K, D)

patch_positions:
  256 个 patch 的 16x16 网格坐标

patch_query:
  learned shared query: (1, 1, D)
  expand -> (B*T, N, D)
  + patch_pos_strength * patch_pos_proj(normalized_xy)

cross attention:
  Q = patch_query + position
  K,V = query context
  optional 2D RoPE applied to Q and K
  attn = softmax(QK^T / sqrt(d))
  x = attention_output
  x = x + MLP(x)

head:
  LayerNorm
  Linear
  GELU
  Linear -> 2 * D
  split into:
    recon
    delta_recon
```

`masks` 的含义：

```text
masks = mean attention over heads, normalized over query tokens
shape = (B, T, N, K)
```

这就是当前代码里的 `diagnostic patch-to-query masks`。它不是 slot mask，也不是 hard assignment，而是 decoder 在每个 patch 上对每个 query token 的 cross-attention 权重诊断。

---

## 11. Current / Teacher-Forced Next / Predicted Next

实现位置：

```text
jepa.py
JointAdaptiveWTJEPA.encode()
JointAdaptiveWTJEPA.decode_tokens()

train.py
joint_concept_wtlejepa_v22_forward()
joint_concept_wtlejepa_v23_forward()
```

v2.4 复用 v2.3/v2.2 的 forward 函数：

```python
def joint_concept_wtlejepa_v23_forward(...):
    return joint_concept_wtlejepa_v22_forward(...)
```

当前会解码三类 patch map：

### 11.1 Current Reconstruction

来源：

```text
encoded current global/query tokens
```

代码：

```text
if self.decode_current:
    recon, delta_recon, raw_recon, recon_masks = self.slot_decoder(global_emb, slots, gate_hard)
```

目标：

```text
target_patches = EMA adaptor patch features
```

意义：

```text
不经过 predictor，只测试 adaptor/query/decoder 是否能重建当前 patch feature map。
如果 current recon 不行，说明瓶颈不应先归因于 dynamics predictor。
```

### 11.2 Teacher-Forced Next Reconstruction

来源：

```text
encoded next-frame global/query tokens
```

代码概念：

```text
teacher_next_emb = emb[:, num_preds:]
tf_next_recon = decode_tokens(teacher_next_emb)
```

目标：

```text
EMA target patches at next frame
```

意义：

```text
测试 decoder 能不能从真实 next query state 解码 next patch feature。
如果 teacher-forced next 不行，说明 decoder/query representation 仍然不稳。
```

### 11.3 Predicted Next Reconstruction

来源：

```text
pred_emb = predictor(ctx_emb, ctx_action)
pred_next_recon = decode_tokens(pred_emb)
```

目标：

```text
EMA target patches at next frame
```

意义：

```text
这是真正 world-model dynamics patch-next 目标。
如果 current / teacher-forced next 都好，但 predicted next 差，瓶颈才主要在 predictor。
```

---

## 12. Loss 结构

实现位置：

```text
train.py
joint_concept_wtlejepa_v22_forward()
patch_focal_feature_loss()
```

总 loss：

```text
loss =
  structured_pred_loss
  + sigreg_loss
  + slot_budget_weighted_loss
  + decoder_shortcut_weighted_loss
```

当前 `slot_budget.weight=0.0`，所以 budget 不参与训练。

### 12.1 Structured Prediction Loss

当前配置：

```yaml
loss:
  global_next:
    weight: 1.0
  slot_next:
    weight: 0.1
  patch_current:
    weight: 0.3
  patch_tf_next:
    weight: 0.3
  patch_next:
    weight: 0.3
  delta_patch:
    weight: 0.05
```

组成：

```text
global_next_loss:
  MSE(pred_global, target_global)

slot_next_loss:
  masked MSE(pred_queries, target_queries)
  v2.4 gates are all-one, so this is same-index query MSE.

patch_current_loss:
  additive focal feature loss(current_recon, EMA target current patches)

patch_tf_next_loss:
  additive focal feature loss(teacher-forced next recon, EMA target next patches)

patch_next_loss:
  additive focal feature loss(predicted next recon, EMA target next patches)

delta_patch_loss:
  additive focal feature loss(pred_delta, target_next_patches - current_patches)
```

禁用项：

```text
slot_chamfer.weight = 0.0
adaptive.count_weight = 0.0
adaptive.dup_weight = 0.0
adaptive.gate_next_weight = 0.0
raw_patch_current.weight = 0.0
raw_patch_next.weight = 0.0
```

### 12.2 Patch Focal Feature Loss

实现位置：

```text
train.py
patch_focal_feature_loss()
```

输入：

```text
pred: (B, T, N, D)
target: (B, T, N, D)
current: optional current target patch map
```

当前配置：

```yaml
patch_focal:
  mode: additive
  alpha_chg: 2.0
  alpha_hard: 1.0
  alpha_rarity: 1.0
  gamma_chg: 1.0
  gamma_hard: 1.0
  gamma_rarity: 1.0
  w_max: 8.0
  cosine_weight: 0.5
```

每个 patch 的基础误差：

```text
smooth = SmoothL1(pred, target).mean(dim=feature)
err = MSE(pred, target).mean(dim=feature)
cosine_error = 1 - cosine(pred, target)
```

权重分量：

```text
change:
  ||target_next - current||^2

hard:
  stopgrad(current prediction error)

rarity:
  ||target_patch - mean_patch||^2
```

additive final weight：

```text
w = 1
  + alpha_chg * normalized_change
  + alpha_hard * normalized_hard
  + alpha_rarity * normalized_rarity

w = clip(w, 1, w_max)
```

loss：

```text
L = weighted SmoothL1 + cosine_weight * weighted cosine_error
```

关键诊断：

```text
patch_loss_smoothl1_metric
patch_loss_cosine_metric
patch_err_mse_metric
patch_cosine_error_metric
focal_w_change_*_metric
focal_w_hard_*_metric
focal_w_rarity_*_metric
focal_w_final_*_metric
focal_w_clip_fraction_metric
focal_w_delta_corr_metric
change_region_error_metric
background_region_error_metric
hard_top10_error_metric
rarity_top10_error_metric
```

### 12.3 SIGReg / Feature Health Loss

当前配置：

```yaml
sigreg:
  global_weight: 0.0015
  slot_weight: 0.0005
  patch_target_weight: 0.00005
  patch_recon_weight: 0.0001
  patch_stat_weight: 0.01
  patch_num_patches: 16
  joint_weight: 0.0
  kwargs:
    knots: 17
    num_proj: 512
```

组成：

```text
sig_global_loss:
  SIGReg(global_emb over time/batch)

sig_slot_loss:
  SIGReg(query tokens)
  active mask threshold exists, but v2.4 gates are all one.

sig_patch_target_loss:
  SIGReg(sampled online patch features during fit)
  validation also records EMA target patch SIGReg.

sig_patch_recon_loss:
  SIGReg(sampled reconstructed patch features)

patch_stat_loss:
  match recon feature mean/std to target patch feature mean/std.

sig_joint_loss:
  validation metric only; not in total loss because joint_weight=0.0.
```

当前实验加强了 global/query SIGReg：

```text
global_weight: 0.001 -> 0.0015
slot/query_weight: 0.0001 -> 0.0005
```

需要重点监控：

```text
sigreg_loss_fraction_metric
sig_global_weighted_fraction_metric
sig_slot_weighted_fraction_metric
sig_patch_target_weighted_fraction_metric
```

如果 SIGReg 长期完全主导 total loss，而 patch_next / patch_tf_next 不改善，下一步更可能是降低 query SIGReg，而不是关闭 dynamics patch-next。

### 12.4 Decoder Anti-Shortcut Loss

实现位置：

```text
train.py
decoder_shortcut block in joint_concept_wtlejepa_v22_forward()
```

当前配置：

```yaml
decoder_shortcut:
  weight: 0.05
  margin: 0.05
  train_every_n_steps: 100
  eval: True
```

训练时不是每 step 跑，只在：

```text
global_step % 100 == 0
```

时加入 loss，节省速度。

比较三种 recon：

```text
normal:
  decode(global, queries)

pos-only / zero-query:
  decode(global, zero_queries)

query-shuffle:
  decode(global, batch-shuffled queries)
```

目标：

```text
zero-query recon 应该比 normal 差。
query-shuffle recon 应该比 normal 差。
```

loss：

```text
pos_loss = relu(margin + normal_err - zero_err)
shuffle_loss = relu(margin + normal_err - shuffle_err)
decoder_shortcut_loss = 0.5 * (pos_loss + shuffle_loss)
```

当前 decoder `include_global=False`，所以 zero-query 路径实际上没有 global content shortcut；它主要诊断 decoder 是否还能靠 bias / position 模板重建。

---

## 13. Nonfinite Monitor 与 Grad Monitor

配置：

```yaml
nonfinite_monitor:
  enabled: True
  skip_update: True
  fail_fast: False

grad_control:
  enabled: True
  max_norm: null
  log_every_n_steps: 100
```

行为：

```text
1. 监控每个关键 loss 是否 NaN / Inf。
2. 记录 first_nonfinite_loss_index_metric。
3. 如果出现非有限 loss，skip 当前 optimizer update。
4. 当前不做 grad clipping，max_norm=null。
5. 记录 grad_norm，但 clipping=off。
```

---

## 14. Validation Visualization

实现位置：

```text
train.py
class ValidationVisualizationCallback
```

当前配置：

```yaml
eval_visualization:
  enabled: True
  every_n_epochs: 1
  max_batches: 1
  max_samples: 1
  log_to_wandb: True
```

v2.4 validation 会保存/上传：

```text
current RGB
next RGB
goal RGB
EMA target patch PCA
teacher-forced next PCA
teacher-forced error
predicted next PCA
predicted next error
pred - teacher-forced error gap
target delta norm
predicted delta norm
delta error
focal change/hard/rarity/final maps
decoder masks / patch-to-query masks
pos-only recon
query-shuffle recon
```

这些视图主要回答：

```text
1. target patch feature 是否健康？
2. current recon 是否已经能重建 EMA patch feature？
3. teacher-forced next 是否能解码真实 next query state？
4. predicted next 是否是 predictor 的瓶颈？
5. decoder 是否真的依赖 query content？
6. focal weights 是否关注变化区域 / 小对象区域？
```

---

## 15. Planning Cost

实现位置：

```text
jepa.py
JointAdaptiveWTJEPA planning / rollout methods
```

当前配置：

```yaml
wm:
  planning_cost_mode: global_slot
  planning_slot_cost_mode: same_index
  slot_cost_weight: 0.03
```

语义：

```text
global cost:
  predicted final global vs goal global

slot/query cost:
  predicted final query_k vs goal query_k
```

因为 v2.4 假设 query index 固定，所以 planning query cost 使用 same-index，而不是 Hungarian set matching。

注意：

```text
如果 query tokens 没有学成稳定 fixed-index concept，same-index planning cost 不可信。
这需要通过 query assignment、decoder masks、query cosine、shuffle diagnostic 来验证。
```

---

## 16. 当前架构的关键假设

### 16.1 Query index 必须稳定

v2.4 不再允许 slot permutation。`slot_next_loss`、planning same-index cost、query-shuffle diagnostic 都默认：

```text
query_k 在不同时间上应该承载相对稳定的语义。
```

如果 query identity switch，predictor 会被迫预测不稳定 target。

### 16.2 Decoder 必须使用 query content

当前 decoder 已经做了三件事来减少 shortcut：

```text
1. include_global=False
2. learned_patch_queries=False
3. query_residual_scale=0.0
```

因此 decoder 理论上更难只靠 global 或 per-patch learned template 重建。

但仍需通过：

```text
pos_only_recon_delta_metric
slot_shuffle_recon_delta_metric
decoder_shortcut_loss_metric
```

判断是否真的依赖 query content。

### 16.3 Patch target 要健康但不能过度压制 dynamics

当前加了：

```text
patch_target SIGReg
patch_recon SIGReg
patch_stat loss
global/query SIGReg
```

目的是防止 target patch feature / recon feature collapse。

但如果 SIGReg 过强，会出现：

```text
loss 被 SIGReg 主导
patch_next / patch_tf_next 改善慢
decoder 更像在满足 distribution regularization，而不是重建对象结构
```

因此 v2.4 需要同时看：

```text
loss curve
feature PCA
target/recon feature health metrics
anti-shortcut margins
```

---

## 17. 与 v2.3 的主要区别

```text
v2.3:
  EUPE frontend
  adaptor + slot/adaptive-slot 路线
  曾尝试 LoRA / EUPE raw feature aux decoder

v2.4:
  不用 EUPE
  使用 LWM 原 trainable ViT frontend
  使用 query representation
  ConceptQueryStateBuilder 不做 slot competition
  global 不 fuse queries
  decoder 不 include global
  patch query cross-attention + explicit 2D position + 2D RoPE
  dynamics patch-next 全开
```

---

## 18. 主要实现位置索引

```text
config/train/wt_lewm_v2_4.yaml
  v2.4 主配置

train.py
  run()
    构造 trainable ViT encoder
    构造 ConceptQueryTransformerAdaptor
    构造 ConceptQueryStateBuilder
    构造 PatchQueryCrossAttentionDecoder
    构造 FactorizedSlotPredictor
    构造 JointAdaptiveWTJEPA

train.py
  joint_concept_wtlejepa_v23_forward()
    v2.4 实际复用 v2.3/v2.2 objective

train.py
  joint_concept_wtlejepa_v22_forward()
    v2.4 当前主要 loss / metrics / visualization tensors

train.py
  patch_focal_feature_loss()
    additive focal SmoothL1 + cosine patch feature loss

train.py
  PatchTargetEMACallback
    EMA adaptor 初始化与每 batch 更新

jepa.py
  JointAdaptiveWTJEPA.encode()
    encoder -> adaptor -> EMA target -> query tokenizer -> current decoder

jepa.py
  JointAdaptiveWTJEPA.decode_tokens()
    predicted/teacher-forced tokens -> patch decoder

jepa.py
  JointAdaptiveWTJEPA._fuse_global()
    global_fuse_queries=False 时直接返回 adaptor global

module.py
  ConceptQueryTransformerAdaptor
    raw ViT token -> global / patch feature / query seed

module.py
  ConceptQueryStateBuilder
    query refine + diagnostic patch-to-query assignment

module.py
  PatchQueryCrossAttentionDecoder
    patch query cross-attention decoder

module.py
  PatchQueryCrossAttentionBlock
    cross-attention + optional 2D RoPE

module.py
  FactorizedSlotPredictor
    global/query token dynamics predictor
```

---

## 19. 当前最需要观察的指标

训练曲线：

```text
fit/loss
fit/structured_pred_loss
fit/sigreg_loss
fit/sigreg_loss_fraction_metric
fit/global_next_loss
fit/slot_next_loss
fit/patch_current_loss
fit/patch_tf_next_loss
fit/patch_next_loss
fit/delta_patch_loss
```

Feature health：

```text
target_patch_variance_per_dim_mean_metric
target_patch_cosine_offdiag_mean_metric
patch_recon_variance_per_dim_mean_metric
pred_next_patch_recon_variance_per_dim_mean_metric
tf_next_patch_recon_variance_per_dim_mean_metric
online_to_target_patch_cosine_metric
```

Decoder shortcut：

```text
decoder_shortcut_loss_metric
decoder_shortcut_pos_margin_metric
decoder_shortcut_shuffle_margin_metric
normal_recon_mse_metric
pos_only_recon_mse_metric
slot_shuffle_recon_mse_metric
```

Query / mask diagnostics：

```text
assignment_entropy_metric
assignment_pmax_metric
decoder_mask_entropy_metric
decoder_mask_pmax_metric
concept_seed_cosine_offdiag_mean_metric
active_slot_cosine_offdiag_mean_metric
```

Focal diagnostics：

```text
patch_next_focal_w_delta_corr_metric
patch_tf_next_focal_w_delta_corr_metric
patch_next_focal_w_clip_fraction_metric
patch_tf_next_focal_w_clip_fraction_metric
change_region_error_metric
background_region_error_metric
```

---

## 20. 当前风险与下一步判断

### 风险 1：query representation 仍不承载对象级信息

现象：

```text
teacher-forced next recon 也不好
decoder masks 没有清晰 query 分工
query-shuffle 后 recon 不明显变差
```

说明：

```text
瓶颈在 adaptor/query/decoder binding，不是 predictor。
```

### 风险 2：predictor collapse

现象：

```text
current recon 和 teacher-forced next recon 改善
但 predicted next recon 仍然差
pred_next_patch_recon variance 低
pred_emb norm/cosine 异常
```

说明：

```text
瓶颈转移到 dynamics predictor。
```

### 风险 3：SIGReg 主导训练

现象：

```text
sigreg_loss_fraction_metric 长期很高
structured_pred_loss 不下降
patch_next 可视化没有改善
```

说明：

```text
SIGReg 可能过强。优先微调 query/global SIGReg，而不是关闭 dynamics patch-next。
```

### 风险 4：EMA target 仍漂移

现象：

```text
online_to_target_patch_cosine_metric 长期低
target_patch PCA 每 epoch 变化很大
```

说明：

```text
只 EMA adaptor 不够，可能需要 EMA encoder+adaptor 或阶段式冻结 frontend。
```

---

## 21. 一句话总结

v2.4 当前是：

```text
trainable ViT
  + concept-query transformer adaptor
  + EMA adaptor patch target
  + fixed-index query tokens
  + global/query 分离
  + no-global patch cross-attention decoder with 2D RoPE
  + dynamics patch-next / teacher-forced next / delta losses
  + SIGReg + patch-stat + sparse anti-shortcut
```

它的成败关键不再是“slot 是否一一匹配”，而是：

```text
query token 是否稳定承载局部概念；
decoder 是否真的用 query content；
predictor 是否能把 same-index query dynamics 推到下一帧；
patch target / recon feature distribution 是否健康但不过度主导训练。
```
