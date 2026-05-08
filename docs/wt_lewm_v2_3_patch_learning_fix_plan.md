# WT-LeWM v2.3：Patch Feature / Decoder 学习失败后的完整修改计划与实验计划

## 0. 当前问题的核心判断

这次可视化已经说明，问题不是单纯的 predictor 没有学会 next patch，而是 **当前 encoded slots、decoder、patch target、focal loss 这一整条链路都还没有形成稳定闭环**。

图里有三个非常重要的现象。第一，`target next feature PCA` 是有空间结构的，说明 target patch feature 不是完全坏掉的。第二，`pred next feature PCA` 像随机彩色噪声，说明 predicted global+slots 解码不出下一帧 patch feature map。第三，`current recon PCA` 也是随机噪声，这比 next prediction 更严重，因为 current reconstruction 不需要 dynamics；它只要求模型从当前 encoded tokens 解码当前 patch feature map。如果 current reconstruction 都失败，就不能把责任主要归给 predictor。

因此，当前优先级应该从：

```text
调 predictor / 调 planning cost
```

转成：

```text
先让 EUPE/adaptor patch feature 健康；
再让 encoded global+slots 能重建当前 patch map；
再让 encoded next global+slots 能重建下一帧 patch map；
最后才让 predicted global+slots 重建下一帧 patch map并参与 planning。
```

一句话说，当前训练太早进入了完整 world-model objective，但更基础的 patch-map bottleneck 还没跑通。

---

## 1. 当前实现中最可能导致 next patch 学不好的原因

### 1.1 Current reconstruction 都失败，说明问题不只是 next predictor

当前模型已经有 `patch_current_loss`，而配置里 `patch_current.weight=0.3`。按理说，即使 predictor 没学好，当前 encoded tokens 也应该能通过 decoder 重建当前 patch feature map。如果 `current recon PCA` 仍然像随机噪声，说明至少有一个问题存在：

```text
1. adaptor 输出的 patch feature 本身不稳定；
2. slots 没有承载 patch map 信息；
3. decoder 没有学会使用 slots；
4. patch target 在训练中漂移，decoder 一直追移动目标；
5. focal loss 权重几乎无效或饱和；
6. 同时开启太多目标，导致梯度互相拉扯。
```

因此，下一轮不能直接继续完整训练。必须把训练拆成可诊断的几个闭环，每个闭环通过后再进入下一步。

### 1.2 Focal weight 图几乎全黑，说明 patch focal loss 可能没有真正聚焦

可视化里 `target delta norm` 明显显示 T-block / pusher 附近有变化，但 `focal weight` 几乎全黑。正常情况下，change-aware focal weight 至少应该在变化区域变亮。如果它全黑，通常意味着两种可能：

第一，最终 focal weight 在所有 patch 上几乎是常数，视觉上归一化后就全黑。这样 focal loss 实际退化成平均 loss。第二，乘法组合后的 weight 大面积被 `w_max` clip 到同一个值，最终也变成常数图。

当前 `_patch_focal_loss` 使用的是乘法组合：

$$
w_i = w_i^{\text{change}} w_i^{\text{hard}} w_i^{\text{rarity}}
$$

再做：

$$
w_i = \text{clip}(w_i, 1, w_{\max})
$$

这种设计容易发生 saturation。只要某一项变大，整体乘积就可能被裁剪到 $w_{\max}$，导致空间差异消失。因此，第一轮修改应该把 focal 权重从乘法改成加法，并记录每个权重分量。

### 1.3 Patch target 来自在线 adaptor，目标本身在训练中漂移

现在 v2.3 的 patch target 来自当前在线 adaptor 输出：

$$
P_t = A_\theta(E_{\text{EUPE}}(x_t))
$$

训练中虽然对 target 做了 `detach()`，但这个 target 是本 step 的在线 adaptor 输出。下一次 optimizer step 后，$A_\theta$ 变了，target patch feature map 也会变。decoder 和 slots 还没稳定时，这种移动 target 会让 current reconstruction 很难学。

更稳的做法是引入 **EMA target adaptor**：

$$
P_t^{\text{online}} = A_\theta(E_{\text{EUPE}}(x_t))
$$

$$
P_t^{\text{target}} = A_{\bar{\theta}}(E_{\text{EUPE}}(x_t))
$$

其中 $A_{\bar{\theta}}$ 是 online adaptor 的 EMA：

$$
\bar{\theta} \leftarrow \tau \bar{\theta} + (1 - \tau)\theta
$$

slot tokenizer、global fusion、predictor 使用 online patch features；decoder target 使用 EMA patch features。这样 decoder 追的是一个相对稳定的目标。

### 1.4 EUPE / adaptor feature 可能被位置结构主导

`target next feature PCA` 看起来更像平滑空间梯度，而不是非常清晰的 object-boundary feature。它不是完全坏，但可能包含很强的位置/背景结构。如果 adaptor 的 patch position embedding 太强，或者 transformer adaptor 主要学到位置模板，那么 decoder 很容易学习 position shortcut，而不是 object-centric state。

这需要单独比较：

```text
raw EUPE patch PCA
adapted online patch PCA
EMA target patch PCA
raw EUPE delta norm
adapted delta norm
```

如果 raw EUPE 有对象结构，但 adapted feature 变成平滑位置图，说明 adaptor 破坏了 EUPE prior。如果 raw EUPE 本身也没有对象结构，则要先检查 preprocessing、ImageNet normalization、权重加载和输入分辨率。

### 1.5 当前 SIGReg / patch-stat 权重太弱

当前配置里 patch 相关 SIGReg 权重非常小：

```yaml
sigreg:
  patch_target_weight: 0.00003
  patch_recon_weight: 0.00001
  patch_stat_weight: 0.0003
```

这对防止 feature collapse 或 recon distribution 失控可能不够。Patch target 和 patch reconstruction 都需要 feature health 约束，但不能粗暴地把 decoder 输出强行推成高斯。更稳的是提高 `patch_target_weight` 和 `patch_stat_weight`，让 target distribution 健康，同时用弱 `patch_recon_weight` 和 statistics matching 防止 decoder 输出坍塌。

---

## 2. 需要立刻修改的代码点

### 2.1 把 patch focal loss 改成 additive focal regression，并返回完整 diagnostics

当前 `_patch_focal_loss` 只返回：

```python
loss, err.mean(), weight.mean()
```

这不够。我们需要知道 change、hard、rarity 各自是否有效，也要知道最终权重是否被 clip 饱和。

建议将 focal 权重从乘法改成加法：

$$
w_i = 1
+ \alpha_{\text{chg}} \tilde{d}_i^{\text{chg}}
+ \alpha_{\text{hard}} \tilde{e}_i
+ \alpha_{\text{rarity}} \tilde{d}_i^{\text{rarity}}
$$

其中：

$$
\tilde{d}_i^{\text{chg}} = \frac{\|P_{t+1,i} - P_{t,i}\|_2^2}{\frac{1}{N}\sum_j \|P_{t+1,j} - P_{t,j}\|_2^2 + \epsilon}
$$

$$
\tilde{e}_i = \frac{\text{sg}(\|\hat{P}_{t+1,i} - P_{t+1,i}\|_2^2)}{\frac{1}{N}\sum_j \text{sg}(\|\hat{P}_{t+1,j} - P_{t+1,j}\|_2^2) + \epsilon}
$$

$$
\tilde{d}_i^{\text{rarity}} = \frac{\|P_{t+1,i} - \bar{P}_{t+1}\|_2^2}{\frac{1}{N}\sum_j \|P_{t+1,j} - \bar{P}_{t+1}\|_2^2 + \epsilon}
$$

最终：

$$
w_i = \text{clip}(w_i, 1, w_{\max})
$$

同时加入 cosine feature loss：

$$
L_{\cos} = \frac{\sum_i w_i(1 - \cos(\hat{P}_i, P_i))}{\sum_i w_i + \epsilon}
$$

patch loss：

$$
L_{\text{patch}} = L_{\text{focal-smoothl1}} + \beta_{\cos}L_{\cos}
$$

推荐接口：

```python
def patch_focal_feature_loss(
    pred,
    target,
    current=None,
    cfg=None,
    return_maps=False,
):
    """
    pred/target/current: (B, T, N, D) or (B, N, D)
    returns:
      loss
      metrics dict
      optional maps dict
    """
```

必须记录：

```text
patch_loss_smoothl1_metric
patch_loss_cosine_metric
patch_err_mse_metric
patch_cosine_error_metric
focal_w_change_mean / p90 / p99 / max
focal_w_hard_mean / p90 / p99 / max
focal_w_rarity_mean / p90 / p99 / max
focal_w_final_mean / p90 / p99 / max
focal_w_clip_fraction
focal_w_delta_corr_metric
```

其中 `focal_w_delta_corr_metric` 是 final focal weight 和 target delta norm 的相关性。若该相关性接近 0，说明 focal 权重没有真正关注变化区域。

### 2.2 加入 EMA target adaptor，稳定 patch reconstruction target

新增一个 EMA adaptor，结构和 online adaptor 完全一样，但不参与梯度更新。训练时：

```python
online_global, online_patches, concept_seeds = adaptor(raw_cls, raw_patches)
with torch.no_grad():
    target_global, target_patches, _ = ema_adaptor(raw_cls, raw_patches)
```

模型状态使用 online：

$$
P_t^{\text{online}} \rightarrow S_t, g_t, \hat{Y}_{t+1}
$$

patch reconstruction target 使用 EMA：

$$
\hat{P}_{t+1} \rightarrow \text{sg}(P_{t+1}^{\text{target}})
$$

EMA 更新：

```python
@torch.no_grad()
def update_ema(ema_model, online_model, tau=0.996):
    for p_ema, p in zip(ema_model.parameters(), online_model.parameters()):
        p_ema.data.mul_(tau).add_(p.data, alpha=1 - tau)
```

配置建议：

```yaml
wm:
  patch_target:
    mode: ema_adaptor
    ema_tau: 0.996
    use_online_for_state: true
    use_ema_for_patch_target: true
```

为了诊断 target drift，需要记录：

```text
online_to_ema_patch_cosine_metric
online_to_ema_patch_mse_metric
ema_patch_norm_mean/std
online_patch_norm_mean/std
patch_target_drift_metric
```

如果 online-to-EMA cosine 长期很低，说明 adaptor 变化太剧烈，需要降低 adaptor lr 或增大 EMA tau。

### 2.3 分离 raw EUPE feature、online adapted feature 和 EMA target feature

当前可视化里只看 adapted patch feature 不够。必须同时输出：

```python
raw_eupe_patch_features
online_patch_features
ema_target_patch_features
```

并在每个 validation sample 画出：

```text
raw EUPE PCA
online adapted PCA
EMA target PCA
raw EUPE delta norm
online adapted delta norm
EMA target delta norm
```

这样才能判断到底是 EUPE 输入不行、adaptor 拉坏了，还是 decoder / predictor 失败。

### 2.4 给 decoder 增加 current-only / teacher-forced-next / predicted-next 三种路径

当前 decoder 主要可视化 current recon 和 predicted next recon，但实验上需要三种路径同时存在：

1. **Current reconstruction**：

$$
D(g_t, S_t) \rightarrow \tilde{P}_t
$$

2. **Teacher-forced next reconstruction**：

$$
D(g_{t+1}, S_{t+1}) \rightarrow \tilde{P}_{t+1}^{\text{tf}}
$$

3. **Predicted next reconstruction**：

$$
D(\hat{g}_{t+1}, \hat{S}_{t+1}) \rightarrow \hat{P}_{t+1}
$$

这三者要分别记录 loss 和可视化。它们分别回答三个问题：

```text
Current recon 失败：slot/decoder/adaptor 当前闭环坏。
Teacher-forced next 失败：decoder/encoded next tokens 仍然坏。
Predicted next 失败但前两者成功：predictor/dynamics 坏。
```

新增输出：

```python
current_recon
teacher_forced_next_recon
predicted_next_recon
current_decoder_masks
teacher_forced_next_masks
predicted_next_masks
```

新增 loss 开关：

```yaml
loss:
  patch_current:
    weight: ...
  patch_tf_next:
    weight: ...
  patch_next:
    weight: ...
```

### 2.5 修正 gate 和 inactive slot update

如果当前代码仍使用：

```python
gate_prob = torch.sigmoid(gate_logits).clamp(min_gate, 1 - min_gate)
```

应改成 affine sigmoid：

$$
m = m_{\min} + (1 - 2m_{\min})\sigma(\ell)
$$

代码：

```python
raw = torch.sigmoid(gate_logits)
gate_prob = min_gate + (1.0 - 2.0 * min_gate) * raw
```

如果 gate 关闭某个 slot，该 slot 不应该继续被 patch update 改写。refine 时应做：

```python
updated_slots = ...
slots = slot_mask[..., None] * updated_slots + (1 - slot_mask[..., None]) * slots_prev
```

这样 inactive slot 保持上一时刻状态，而不是被 patch attention 偷偷更新。

### 2.6 暂时关闭 LoRA，先只验证 frozen EUPE + adaptor + slot/decoder 闭环

当前配置里 LoRA 开启并在第 5 epoch 后激活。下一轮诊断不要先打开 LoRA。建议第一阶段设置：

```yaml
wm:
  freeze_eupe: true
  lora:
    enabled: false
```

等以下条件满足后再开 LoRA：

```text
current recon 能学好；
teacher-forced next recon 能学好；
raw EUPE -> adapted feature 没有崩；
slot-shuffle 和 pos-only 测试显示 decoder 真正使用了 slots。
```

---

## 3. 修改后的推荐训练阶段

### Stage A：Feature sanity，不训练或只跑 forward

Stage A 的目标是确认 EUPE preprocessing、EUPE 权重、adaptor 输出和 target feature 都健康。这个阶段不应该看 planning，也不应该看 next prediction。

需要输出并可视化：

```text
current RGB
next RGB
raw EUPE current PCA
raw EUPE next PCA
raw EUPE delta norm
online adapted current PCA
online adapted next PCA
online adapted delta norm
EMA target current PCA
EMA target next PCA
EMA target delta norm
```

需要记录：

```text
raw_eupe_norm_mean/std
raw_eupe_variance_per_dim_mean/min
raw_eupe_cosine_offdiag_mean
online_patch_norm_mean/std
online_patch_variance_per_dim_mean/min
online_patch_cosine_offdiag_mean
ema_patch_norm_mean/std
ema_patch_variance_per_dim_mean/min
raw_to_online_cosine
online_to_ema_cosine
adaptor_res_scale
patch_feature_drift
```

判断标准：

```text
raw EUPE PCA 应该有明显空间/对象结构；
adapted PCA 不应退化成随机噪声；
adapted PCA 不应完全变成平滑位置模板；
raw_to_online_cosine 不应过低，初期建议 > 0.5；
online_to_ema_cosine 应逐渐升高；
patch_feature_variance_per_dim_mean 不能接近 0；
cosine_offdiag_mean 不应接近 1。
```

如果 Stage A 不通过，先不要训练 slots。优先检查 preprocessing、ImageNet normalization、EUPE 权重加载、输入大小是否真的是 $256$、patch 数是否为 $256$。

### Stage B：Current reconstruction only

Stage B 只训练当前 patch reconstruction，目标是验证 encoded global+slots 是否能解释当前 patch feature map。

配置：

```yaml
loss:
  global_next:
    weight: 0.0
  slot_next:
    weight: 0.0
  patch_current:
    weight: 1.0
  patch_tf_next:
    weight: 0.0
  patch_next:
    weight: 0.0
  raw_patch_current:
    weight: 0.0
  raw_patch_next:
    weight: 0.0
  delta_patch:
    weight: 0.0
  slot_budget:
    weight: 0.0
  adaptive:
    gate_next_weight: 0.0
    dup_weight: 0.0
  sigreg:
    global_weight: 0.0
    slot_weight: 0.0001
    patch_target_weight: 0.001
    patch_recon_weight: 0.0001
    patch_stat_weight: 0.01
```

训练模块：

```text
EUPE frozen
LoRA off
adaptor trainable
slot tokenizer trainable
decoder trainable
predictor 可以冻结或不参与 loss
```

要记录：

```text
patch_current_loss
patch_current_mse
patch_current_cosine_error
patch_current_top10_change_error
patch_current_high_rarity_error
patch_current_background_error
patch_target_norm/variance/cosine_offdiag
patch_recon_norm/variance/cosine_offdiag
patch_stat_loss
sig_patch_target_loss
sig_patch_recon_loss
assignment_entropy
assignment_pmax
decoder_mask_entropy
decoder_mask_pmax
active_slot_count
pos_only_recon_delta
slot_shuffle_recon_delta
concept_seed_norm
concept_seed_cosine_offdiag
```

必须可视化：

```text
target current PCA
current recon PCA
current error heatmap
current cosine error heatmap
pos-only recon PCA
slot-shuffle recon PCA
pos-only error increase
slot-shuffle error increase
assignment argmax
assignment entropy
per-slot assignment heatmaps
per-slot decoder mask heatmaps
per-slot gate probability
slot center trajectories
```

通过标准：

```text
current recon PCA 应该逐渐接近 target PCA；
current recon error 应下降；
pos_only_recon_delta > 0，说明只靠位置不够；
slot_shuffle_recon_delta > 0，说明 decoder 确实使用 slots；
decoder_mask_pmax 应上升，不能一直接近均匀；
assignment_pmax 应上升，但不能所有 slot collapse；
patch_recon_variance 应接近 patch_target_variance；
patch_recon_near_constant_metric 必须为 0。
```

如果 Stage B 不通过，就不要进入 next prediction。此时需要重点修改 decoder 或 slot bottleneck。

### Stage C：Teacher-forced next reconstruction

Stage C 使用真实 encoded next tokens 解码 next patch map，不使用 predicted tokens。目标是确认 decoder 对下一帧 encoded state 也能工作。

训练目标：

$$
D(g_{t+1}, S_{t+1}) \rightarrow P_{t+1}^{\text{target}}
$$

配置：

```yaml
loss:
  patch_current:
    weight: 0.3
  patch_tf_next:
    weight: 1.0
  patch_next:
    weight: 0.0
  global_next:
    weight: 0.0
  slot_next:
    weight: 0.0
```

要记录：

```text
patch_tf_next_loss
patch_tf_next_mse
patch_tf_next_cosine_error
patch_tf_next_focal_weight_stats
patch_tf_next_change_region_error
patch_tf_next_background_error
```

必须可视化：

```text
target next PCA
teacher-forced next recon PCA
teacher-forced next error heatmap
target delta norm
focal weight maps: change / hard / rarity / final
next decoder masks
```

通过标准：

```text
teacher-forced next recon 应明显好于 predicted next recon；
如果 teacher-forced next 都是噪声，问题仍然在 decoder/slots/adaptor；
focal final weight 应该在 target delta 区域有响应；
change weight 与 target delta norm 的相关性应为正。
```

### Stage D：Predicted next reconstruction

Stage D 才真正启用 predictor，并训练：

$$
Y_t, a_t \rightarrow \hat{Y}_{t+1}
$$

$$
D(\hat{Y}_{t+1}) \rightarrow \hat{P}_{t+1}
$$

配置：

```yaml
loss:
  global_next:
    weight: 1.0
  slot_next:
    weight: 0.1
  patch_current:
    weight: 0.1
  patch_tf_next:
    weight: 0.3
  patch_next:
    weight: 0.3
  slot_budget:
    weight: 0.001
  sigreg:
    global_weight: 0.001
    slot_weight: 0.0001
    patch_target_weight: 0.001
    patch_recon_weight: 0.0001
    patch_stat_weight: 0.01
```

这里 `patch_tf_next` 保留一段时间，作为 decoder 的稳定支撑；`patch_next` 是真正训练 predicted tokens 的目标。

记录：

```text
global_next_loss
slot_next_loss
patch_next_loss
patch_next_mse
patch_next_cosine_error
patch_next_change_region_error
patch_next_background_error
patch_next_vs_tf_next_gap
pred_emb_norm
pred_slot_norm
pred_global_norm
same_hungarian_ratio
slot_switch_rate
active_slot_count
```

其中：

$$
\text{patch-next-vs-tf-gap} = L_{\text{pred-next}} - L_{\text{teacher-forced-next}}
$$

这个 gap 用来区分 decoder 问题和 predictor 问题。

通过标准：

```text
teacher-forced next 已经较好；
predicted next 逐步接近 teacher-forced next；
patch-next-vs-tf-gap 下降；
pred next PCA 不再是随机噪声；
目标变化区域的 error 下降。
```

### Stage E：Planning diagnostic

只有当 Stage D 通过后，才进入 planning。规划前先做 cost correlation，而不是直接看 success。

要采样候选动作，记录：

```text
global_cost
slot_same_index_cost
patch_rollout_cost
combined_cost
true_task_distance
success/fail
```

计算：

$$
\rho(C_{\text{global}}, d_{\text{task}})
$$

$$
\rho(C_{\text{slot}}, d_{\text{task}})
$$

$$
\rho(C_{\text{global}} + \lambda C_{\text{slot}}, d_{\text{task}})
$$

再做 sweep：

```text
slot_weight = 0, 0.003, 0.01, 0.03, 0.1
```

记录：

```text
success_rate
paired gains/losses vs global_only
paired gains/losses vs public LeWM
both_success / both_fail / WT_only / LeWM_only
CEM selected global_cost
CEM selected slot_cost
CEM selected patch_cost
cost-task Spearman correlation
```

通过标准：

```text
slot_cost 和 task_distance 正相关；
global + small slot cost 的相关性高于 global_only；
global + small slot cost 的 paired gains 多于 losses；
不能出现 CEM 明显 exploit slot cost 的失败轨迹。
```

---

## 4. Decoder 修改建议

如果 Stage B current reconstruction 仍然失败，就说明当前 slot-broadcast decoder 表达力不足或太容易走 shortcut。此时建议替换为 **Patch-Query Slot Cross-Attention Decoder**。

当前 decoder 是 slot-broadcast：每个 slot 对每个 patch 位置生成 proposal，再用 mask mixture 合成。这种结构可解释性好，但从少数 slots 解码 $N \times D$ patch map 的压力大，尤其在 slots 还没学好时很难训练。

新的 decoder 可以让每个 patch query attend to global+slots：

$$
q_i = p_i
$$

$$
K = W_k[g_t, S_t, R_t]
$$

$$
V = W_v[g_t, S_t, R_t]
$$

$$
z_i = \text{CrossAttn}(q_i, K, V)
$$

$$
\hat{P}_i = \text{MLP}(z_i)
$$

cross-attention weights 可作为 decoder masks：

$$
M_{i,k} = \text{AttnWeight}(q_i, y^k)
$$

这个 decoder 更强，因为 patch position query 可以直接从 global+slots 拉取需要的信息，而不是要求每个 slot 单独 broadcast 出所有 patch 的 feature。它仍然不会绕过 slots，因为唯一的 content source 是 global+slots。

推荐先保留当前 decoder作为 baseline，再实现 cross-attention decoder做 ablation：

```text
Decoder A: current slot-broadcast decoder
Decoder B: patch-query cross-attention decoder
Decoder C: two-layer patch-query transformer decoder
```

判断哪个 decoder 更好时，不能只看 reconstruction loss，还要看 shortcut tests：

```text
pos-only error increase
slot-shuffle error increase
gate-shuffle error increase
mask pmax / entropy
slot-specific responsibility
```

如果 cross-attention decoder current recon 好很多，但 slot-shuffle delta 很小，说明它可能只用了 global token。此时需要降低 global bias或加 slot dropout。

---

## 5. 配置修改建议

### 5.1 第一轮诊断配置：current-recon-only

```yaml
wm:
  type: wt_lewm_v2_3_eupe
  freeze_eupe: true
  lora:
    enabled: false
  adaptor:
    type: concept_query_transformer
    depth: 6
    residual_scale_init: 0.1
  patch_target:
    mode: ema_adaptor
    ema_tau: 0.996
  slot_hard_gate: false

loss:
  global_next:
    weight: 0.0
  slot_next:
    weight: 0.0
  patch_current:
    weight: 1.0
  patch_tf_next:
    weight: 0.0
  patch_next:
    weight: 0.0
  raw_patch_current:
    weight: 0.0
  raw_patch_next:
    weight: 0.0
  delta_patch:
    weight: 0.0
  adaptive:
    gate_next_weight: 0.0
    dup_weight: 0.0
  slot_budget:
    weight: 0.0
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
  sigreg:
    global_weight: 0.0
    slot_weight: 0.0001
    patch_target_weight: 0.001
    patch_recon_weight: 0.0001
    patch_stat_weight: 0.01
```

### 5.2 第二轮诊断配置：teacher-forced-next

```yaml
loss:
  global_next:
    weight: 0.0
  slot_next:
    weight: 0.0
  patch_current:
    weight: 0.3
  patch_tf_next:
    weight: 1.0
  patch_next:
    weight: 0.0
  sigreg:
    slot_weight: 0.0001
    patch_target_weight: 0.001
    patch_recon_weight: 0.0001
    patch_stat_weight: 0.01
```

### 5.3 第三轮诊断配置：predicted-next

```yaml
loss:
  global_next:
    weight: 1.0
  slot_next:
    weight: 0.1
  patch_current:
    weight: 0.1
  patch_tf_next:
    weight: 0.3
  patch_next:
    weight: 0.3
  slot_budget:
    weight: 0.001
    k_min: 2
    k_max: 4
  sigreg:
    global_weight: 0.001
    slot_weight: 0.0001
    patch_target_weight: 0.001
    patch_recon_weight: 0.0001
    patch_stat_weight: 0.01
```

### 5.4 LoRA 阶段配置

只有当前三阶段通过后，再启用 LoRA：

```yaml
wm:
  freeze_eupe: true
  lora:
    enabled: true
    rank: 4
    alpha: 8.0
    layers: last_4
    start_epoch: 5
loss:
  eupe_anchor:
    weight: 0.005
```

LoRA 学习率要低于 adaptor：

```text
adaptor lr: 1e-4 到 3e-4
slot / predictor / decoder lr: 1e-4
LoRA lr: 1e-5 到 5e-5
EUPE base lr: 0
```

---

## 6. 必须新增或更新的指标

### 6.1 Feature health

每个 stage 都要记录 raw、online、EMA、recon 四类 feature：

```text
raw_eupe_norm_mean/std
raw_eupe_variance_per_dim_mean/min
raw_eupe_cosine_offdiag_mean
online_patch_norm_mean/std
online_patch_variance_per_dim_mean/min
online_patch_cosine_offdiag_mean
ema_patch_norm_mean/std
ema_patch_variance_per_dim_mean/min
ema_patch_cosine_offdiag_mean
patch_recon_norm_mean/std
patch_recon_variance_per_dim_mean/min
patch_recon_cosine_offdiag_mean
patch_recon_near_constant_metric
```

判断 collapse：

```text
variance_per_dim_mean 接近 0 -> collapse
cosine_offdiag_mean 接近 1 -> features almost identical
norm_std 接近 0 且 variance 很小 -> constant features
```

### 6.2 Adaptor diagnostics

```text
adaptor_res_scale
patch_feature_drift
raw_eupe_to_adapted_cosine
online_to_ema_patch_cosine
online_to_ema_patch_mse
concept_seed_norm_mean/std
concept_seed_cosine_offdiag_mean/max
concept_seed_to_slot_cosine
```

如果 adaptor_res_scale 长期为 0，说明 transformer adaptor 实际没动。如果 raw-to-adapted cosine 快速掉到很低，说明 adaptor 可能破坏 EUPE prior。

### 6.3 Focal weight diagnostics

```text
focal_change_weight_mean/p90/p99/max
focal_hard_weight_mean/p90/p99/max
focal_rarity_weight_mean/p90/p99/max
focal_final_weight_mean/p90/p99/max
focal_clip_fraction
focal_delta_corr
change_region_error
background_region_error
hard_top10_error
rarity_top10_error
```

其中 change region 可定义为 target delta norm 的 top 10% patch：

$$
\mathcal{C} = \{i: d_i^{\text{chg}} \text{ in top } 10\%\}
$$

记录：

$$
E_{\text{change}} = \frac{1}{|\mathcal{C}|}\sum_{i \in \mathcal{C}} e_i
$$

背景区：

$$
E_{\text{background}} = \frac{1}{|\mathcal{B}|}\sum_{i \in \mathcal{B}} e_i
$$

如果 $E_{\text{change}}$ 长期不下降，但整体 loss 下降，说明模型仍然忽略小变化区域。

### 6.4 Decoder shortcut diagnostics

```text
normal_current_recon_loss
pos_only_current_recon_loss
slot_shuffle_current_recon_loss
gate_shuffle_current_recon_loss
pos_only_recon_delta
slot_shuffle_recon_delta
gate_shuffle_recon_delta
```

通过标准：

```text
pos_only_recon_delta > 0
slot_shuffle_recon_delta > 0
gate_shuffle_recon_delta > 0
```

如果这些 delta 接近 0，说明 decoder 不依赖 slots，可能只靠 position/global shortcut。

### 6.5 Slot diagnostics

```text
assignment_entropy
assignment_pmax
decoder_mask_entropy
decoder_mask_pmax
active_slot_count_mean/std
per_slot_gate_prob_mean/std
same_index_slot_mse
hungarian_slot_mse
same_hungarian_ratio
slot_switch_rate
active_slot_cosine_offdiag_mean/max
slot_center_trajectory_smoothness
```

same-index / Hungarian ratio：

$$
R = \frac{D_{\text{same-index}}}{D_{\text{Hungarian}} + \epsilon}
$$

如果 $R \approx 1$，说明 same-index identity 稳定。如果 $R \gg 1$，说明 slots 仍然在交换，此时 gate_next_loss 和 same-index planning cost 都不可信。

### 6.6 Prediction diagnostics

```text
global_next_loss
slot_next_loss
patch_current_loss
patch_tf_next_loss
patch_next_loss
patch_next_vs_tf_next_gap
pred_global_norm
pred_slot_norm
pred_patch_recon_norm
pred_patch_recon_variance
```

其中：

$$
\text{gap} = L_{\text{predicted-next}} - L_{\text{teacher-forced-next}}
$$

如果 gap 很大，说明 predictor 是瓶颈；如果 teacher-forced next 都差，说明 decoder/slots 是瓶颈。

---

## 7. 必须更新的可视化

### 7.1 Feature sanity panel

每个 validation sample 保存一张图：

```text
current RGB
next RGB
goal RGB
raw EUPE current PCA
raw EUPE next PCA
raw EUPE delta norm
online adapted current PCA
online adapted next PCA
online adapted delta norm
EMA target current PCA
EMA target next PCA
EMA target delta norm
```

这张图用于判断 feature source 是否健康。

### 7.2 Reconstruction isolation panel

```text
target current PCA
current recon PCA
current error heatmap
current cosine error heatmap
pos-only recon PCA
slot-shuffle recon PCA
pos-only error increase
slot-shuffle error increase
```

Stage B 必须主要看这张图。

### 7.3 Teacher-forced next panel

```text
target next PCA
teacher-forced next recon PCA
teacher-forced next error heatmap
target delta norm
change weight map
hard weight map
rarity weight map
final focal weight map
```

Stage C 必须看这张图。

### 7.4 Predicted next panel

```text
target next PCA
predicted next PCA
predicted next error heatmap
teacher-forced next PCA
predicted-vs-teacher-forced error gap
predicted delta norm
target delta norm
delta error
```

Stage D 必须看这张图。

### 7.5 Slot identity panel

```text
current RGB / next RGB / goal RGB
assignment argmax current / goal
assignment entropy current / goal
decoder mask argmax current / predicted next
per-slot assignment heatmap current / goal
per-slot decoder mask current / predicted next
per-slot gate probability over time
per-slot center trajectory
slot cosine matrix
```

如果 slot index 概念稳定，同一 slot 的 center/mask 应该随对象运动，而不是跳到无关区域。

### 7.6 Planning diagnostic panel

只在 Stage E 使用：

```text
CEM selected rollout frames
public LeWM rollout frames if available
global cost over CEM candidates
slot cost over CEM candidates
combined cost over CEM candidates
true task distance over candidates
selected candidate rank under each cost
failure trajectory with slot masks overlaid
```

---

## 8. 实验矩阵

### 8.1 Decoder/adaptor isolation 实验

```text
A0: no training, feature sanity only
A1: current-recon only, slot-broadcast decoder
A2: current-recon only, patch-query cross-attention decoder
A3: current-recon only, slot-broadcast decoder + EMA target
A4: current-recon only, cross-attention decoder + EMA target
```

目的：找出 current reconstruction 能否建立闭环。

### 8.2 Focal loss ablation

```text
B1: ordinary SmoothL1
B2: multiplicative focal, current implementation
B3: additive focal
B4: additive focal + cosine
B5: additive focal + top-k hard patch loss
```

判断标准：

```text
focal weight 是否关注 target delta 区域；
change-region error 是否下降；
整体 current/next recon 是否改善。
```

### 8.3 Target mode ablation

```text
C1: online adaptor target
C2: EMA adaptor target
C3: frozen adaptor target
C4: raw EUPE projected target
```

判断标准：

```text
current recon 是否稳定；
patch target drift 是否降低；
recon PCA 是否更接近 target PCA。
```

### 8.4 Complete training ablation

当前闭环跑通后，再比较：

```text
D1: global_next + slot_next only
D2: + patch_next
D3: + patch_tf_next
D4: + patch_next + EMA target
D5: + LoRA last_4
```

### 8.5 Planning ablation

```text
E1: global_only
E2: global + 0.003 slot
E3: global + 0.01 slot
E4: global + 0.03 slot
E5: global + 0.1 slot
E6: slot_only diagnostic
```

---

## 9. 最终判断标准

v2.3 修复计划不应该以一次最终 success rate 为唯一指标。它应该按阶段通过。

### Stage A 通过标准

```text
EUPE raw feature 健康；
adapted feature 没有被 adaptor 拉成噪声或纯位置模板；
online/EMA target drift 可控；
feature variance 和 cosine_offdiag 正常。
```

### Stage B 通过标准

```text
current recon PCA 接近 target current PCA；
current recon error 明显下降；
pos-only 和 slot-shuffle 都显著变差；
patch recon feature 不 collapse；
slot masks 不再是完全随机或完全均匀。
```

### Stage C 通过标准

```text
teacher-forced next recon 能重建 next patch map；
focal weight 对变化区域有响应；
change-region error 下降。
```

### Stage D 通过标准

```text
predicted next PCA 不再是随机噪声；
patch-next-vs-teacher-forced gap 缩小；
global_next 和 slot_next 下降；
same_hungarian_ratio 接近 1；
slot_switch_rate 下降。
```

### Stage E 通过标准

```text
slot cost 与 task distance 正相关；
global + small slot cost 优于 global_only；
paired gains 多于 losses；
CEM 不再 exploit 错误 slot/patch cost。
```

---

## 10. 最小可执行修改顺序

为了避免继续一次性改太多，建议按下面顺序实施：

1. **先改 focal loss diagnostics**：把 multiplicative weight 改为 additive，记录各分量和 clip fraction。
2. **加 feature sanity outputs**：raw EUPE、online adapted、EMA target 三类 PCA 和 delta norm。
3. **加 EMA target adaptor**：decoder target 改用 EMA patch features。
4. **跑 Stage A**：确认 EUPE 和 adaptor feature 健康。
5. **跑 Stage B current-recon-only**：确认 decoder 能从 current global+slots 重建当前 patch map。
6. **如果 Stage B 失败，换 cross-attention decoder 或降低 global/position shortcut**。
7. **跑 Stage C teacher-forced next**：确认 decoder 对 encoded next tokens 工作。
8. **跑 Stage D predicted next**：确认 predictor 学起来。
9. **最后才开 LoRA 和 planning sweep**。

如果只做一个最快验证，我建议第一个实验就是：

```text
EUPE frozen + ConceptQueryTransformerAdaptor + EMA target + current-recon-only
```

如果这个实验 current recon 仍然是随机噪声，那问题就很明确：当前 slot/decoder/adaptor 闭环本身不成立，继续训练 world predictor 没有意义。

---

## 11. 这次修改的核心目标

这次修改不是简单地“让 next patch loss 降下来”，而是要建立一个可诊断的 patch-map world-state 学习闭环：

$$
\text{EUPE raw features}
\rightarrow
\text{adapted patch features}
\rightarrow
\text{concept-consistent slots}
\rightarrow
\text{decoder reconstruction}
\rightarrow
\text{next-state prediction}
\rightarrow
\text{planning cost}
$$

每一步都必须有单独指标和可视化。只有这样，后面如果 planning 失败，我们才能知道失败来自 feature、slot、decoder、predictor，还是 cost calibration。
