# WT-LeWM v2.5：Attributable Predictive Tokens 坍塌修复版完整方案与实验计划

## 0. 当前现象与结论

这版方案针对当前 WT-LeWM v2.5 的一个明确失败模式：sanity validation 已经显示 8 个 spatial/query tokens 在同一帧内几乎完全一样，并且 patch-to-token assignment 接近均匀分配：

```text
spatial_token_cosine_offdiag_mean_metric = 1.0
spatial_token_cosine_offdiag_max_metric  = 1.0
spatial_pmax_mean_metric                 ~= 0.128
assignment_entropy                       ~= log(8)
```

因为 $1/8=0.125$，所以 $p_{max}\approx 0.128$ 基本等价于每个 patch 平均分给 8 个 tokens。此时每个 spatial token 都近似由同一组 patch features 的均匀加权和得到：

$$
s_{t,k} \approx \mathrm{Norm}\left(\frac{1}{K}\sum_{n=1}^{N} W_v x_{t,n}\right),\quad k=1,\dots,K
$$

因此：

$$
s_{t,1} \approx s_{t,2} \approx \cdots \approx s_{t,K}
$$

这说明坍塌发生在 **target spatial tokens 本身**，而不是 predictor 后端才把 tokens 预测塌了。Predictor 只是学习一个已经不分工的 target。此时继续训练可能仍然看到 `patch_next_loss` 下降，但这不能证明模型学到了可预测、可归因、可用于 planning 的 tokens。Patch-next 可以下降的原因可能是 decoder 或 patch target 的捷径足够强，或者 patch feature map 的大部分区域很容易被平均/位置模板解释；但 global token 和 spatial tokens 的 predictive state 已经丢失了结构。

因此下一步的重点不是调 predictor，而是修复 **AttributablePredictiveTokenizer 的分工机制**。

本方案将 v2.5 改成一个更稳的版本：**Anchored Attributable Predictive Tokens**。它仍然不使用 Slot Attention，不恢复 permutation-invariant slots；它保留 v2.5 的核心目标：token 必须由 patch attribution 显式构成，预测 tokens 必须能解码下一帧 patch feature map，同时保留 next global token prediction 作为全局语义和 planning geometry 的对齐。但它会在 tokenizer 侧加入必要的对称性破坏和分工约束：anchor prior、assignment sharpness、同帧 token decorrelation、attribution overlap penalty、slot area range 和 prototype diversity。

一句话概括：

> v2.5 不是要让 8 个 query tokens 自己“自然”分工；现在已经证明它们会自然坍塌。v2.5 修复版必须给 tokenizer 一个明确的分工诱导机制，让每个 spatial token 从一开始就有不同的归因通道，然后再让 world-model prediction 和 patch-next decoding 去塑造这些通道。

---

## 1. 设计原则

### 1.1 Patch-next 下降不是充分条件

当前补充信息非常重要：`patch_next_loss` 有下降，但 `global_next_loss` 和 `slot_next_loss` 似乎坍塌。这说明 patch decoder 的训练信号并没有自动传导成健康的 global/spatial token state。

因此以后判断模型是否在学，不能只看：

```text
patch_next_loss ↓
```

必须同时满足：

```text
spatial token 同帧不重复
assignment 不接近均匀
global token 有预测方差
spatial token target 有方差
predicted tokens 不坍塌
patch decoder 确实依赖 tokens，而不是 position/global shortcut
```

### 1.2 Tokenizer 必须先打破对称性

当前 tokenizer 用 learned prototypes 对 patch 做 soft assignment。如果所有 prototype 初期相似、logit scale 不够、assignment 没有局部先验，那么最稳定的解就是所有 token 平分所有 patch。SIGReg 无法可靠阻止这种同帧 token collapse，因为 SIGReg 主要约束总体 batch/token 分布，不一定惩罚“同一帧内 8 个 token 完全一样”。

所以 v2.5 修复版要明确加入：

```text
1. query/prototype diversity
2. attribution sharpness
3. spatial anchor prior
4. attribution overlap penalty
5. slot area range constraint
```

这些都作用在 tokenizer 侧，而不是 predictor 侧。

### 1.3 Anchor 是 prior，不是硬空间格子

我们可以让每个 spatial token 有一个固定或可学习的 2D anchor，但这不等价于把 slot 固定成图像位置。Anchor 只是在训练早期打破对称性，让 token0/token1/... 从不同空间区域开始解释 patch。之后内容 logits、world-model prediction 和 patch decoder loss 仍然可以让 token 的有效 attribution 偏离 anchor。

即：

```text
不做 hard window。
不做固定 grid cell。
只做 soft anchor bias。
```

如果 anchor 永远太强，模型会退化成 spatial grid tokens；如果 anchor 太弱，模型会回到 uniform collapse。因此 anchor strength 应该有 schedule：早期强，中后期降低但不完全为零。

### 1.4 保留 next global token prediction

v2.5 仍然需要全局语义对齐。LeWM 原始成功很大一部分来自 global latent 的可规划性；所以 v2.5 不能只做 patch reconstruction 或 spatial attribution。模型必须预测下一帧 global token：

$$
\hat{g}_{t+1} \approx g_{t+1}
$$

最终 planning state 是：

$$
Y_t = [g_t, s_{t,1}, \dots, s_{t,K}]
$$

其中 $g_t$ 负责全局规划几何，$s_{t,k}$ 负责局部 attribution / object-like / region-like predictive state。

---

## 2. 修复后的模型总览

v2.5 修复版采用下面的 pipeline：

```text
RGB frames
  -> Visual Encoder / PatchBasisAdaptor
       online patch basis X_t
       EMA patch target Xbar_t
  -> Anchored Attributable Predictive Tokenizer
       global token g_t
       spatial tokens s_t,k
       spatial attribution A_t,k,n
       token contribution C_t,k,n
  -> Factorized Predictor(action)
       predicted next global token ghat_t+1
       predicted next spatial tokens shat_t+1,k
  -> Attribution Decoder
       predicted next attribution Bhat_t+1,k,n
       predicted next patch features Xhat_t+1,n
  -> structured prediction losses + anti-collapse / attribution regularization
```

与 v2.4 的区别是：v2.4 的 query tokens 由 `ConceptQueryTransformerAdaptor` 直接产生，patch-to-query assignment 主要是 diagnostic；v2.5 要求 global/spatial tokens 必须由 patch attribution 和 patch contribution 显式构成。v2.5 原始草案已经提出 token 应该通过 patch attribution pooling 得到，而不是自由 query 输出；本修复版保留这个方向，但在 tokenizer 侧加入分工约束，避免所有 token 平均吃全图。

---

## 3. Patch basis 与 target

输入图像经 encoder/adaptor 得到 online patch basis：

$$
X_t = \{x_{t,n}\}_{n=1}^{N},\quad x_{t,n}\in\mathbb{R}^{D}
$$

EMA adaptor 得到 target patch basis：

$$
\bar{X}_t = \{\bar{x}_{t,n}\}_{n=1}^{N}
$$

这里 $D=192$，$N=256$。EMA target 的目的不是提供 object teacher，而是稳定 patch reconstruction target，避免 online adaptor 和 decoder 互相追逐漂移。

必须记录：

```text
patch_basis_norm_mean_metric
patch_basis_norm_std_metric
patch_basis_var_per_dim_mean_metric
patch_basis_cosine_offdiag_mean_metric
ema_target_norm_mean_metric
ema_target_var_per_dim_mean_metric
online_to_target_patch_cosine_metric
online_to_target_patch_mse_metric
```

如果 patch basis 自己已经坍塌，那么 token 分工无从谈起；如果 patch basis 健康但 spatial tokens 坍塌，则问题在 tokenizer。

---

## 4. Anchored Attributable Predictive Tokenizer

### 4.1 Tokenizer 输入

Tokenizer 输入：

$$
X_t \in \mathbb{R}^{N\times D}
$$

以及每个 patch 的二维坐标：

$$
p_n \in [-1,1]^2
$$

一共有 $K=8$ 个 spatial tokens。每个 token 有：

```text
1. prototype vector q_k
2. soft spatial anchor center a_k
3. anchor bandwidth sigma_k
4. optional identity embedding e_k
```

### 4.2 Patch feature transform

先构造 patch 表征：

$$
h_{t,n}=\phi([\mathrm{LN}(x_{t,n}), p_n])
$$

其中 $\phi$ 是一个小 MLP 或 1-2 层 transformer/conv mixing 后的 feature projection。第一版不要太复杂；优先保证 tokenizer 分工，而不是把表达力全堆在这里。

### 4.3 Content logits

每个 token 的 content logit：

$$
l^{\text{content}}_{t,k,n} = \frac{\langle \mathrm{Norm}(q_k), \mathrm{Norm}(h_{t,n})\rangle}{\tau}
$$

其中 $\tau$ 是 attribution temperature。当前 uniform collapse 表明 temperature/logit scale 太弱，所以建议使用可学习 logit scale，并设置合理初值：

$$
\alpha_{attr}=\exp(\rho),\quad \rho_0 = \log(5.0)
$$

即：

$$
l^{\text{content}}_{t,k,n} = \alpha_{attr}\langle \mathrm{Norm}(q_k), \mathrm{Norm}(h_{t,n})\rangle
$$

### 4.4 Soft spatial anchor logits

为每个 token 加一个 soft anchor bias：

$$
l^{\text{anchor}}_{k,n} = -\frac{\|p_n-a_k\|_2^2}{2\sigma_k^2}
$$

最终 assignment logits：

$$
l_{t,k,n} = l^{\text{content}}_{t,k,n}+\lambda_{anchor}(t)l^{\text{anchor}}_{k,n}
$$

其中 $\lambda_{anchor}(t)$ 是训练步数相关的 schedule。

推荐初始化 $K=8$ 个 anchors 为 $2\times4$ 或 $4\times2$ 网格：

```text
K=8 anchors:
  (-0.75,-0.5), (-0.25,-0.5), (0.25,-0.5), (0.75,-0.5),
  (-0.75, 0.5), (-0.25, 0.5), (0.25, 0.5), (0.75, 0.5)
```

对于 PushT 这种固定视角任务，soft spatial anchors 是合理的，因为它们先保证不同 token 不会完全抢同一组 patch。中后期可以让 content logits 接管，使 token 不只是固定位置块。

推荐 schedule：

$$
\lambda_{anchor}(t)=\lambda_{min}+(\lambda_{max}-\lambda_{min})\cdot \max\left(0,1-\frac{t}{T_{decay}}\right)
$$

例如：

```yaml
anchor:
  lambda_max: 2.0
  lambda_min: 0.25
  decay_steps: 20000
  sigma_init: 0.45
  trainable_centers: false for first run
  trainable_sigma: false for first run
```

第一版建议 anchor centers 固定，不训练。只有当 fixed anchors 明显限制性能时，再做可学习 center ablation。

### 4.5 Attribution assignment

对每个 patch 在 token 维度归一化：

$$
A_{t,k,n}=\frac{\exp(l_{t,k,n})}{\sum_{j=1}^{K}\exp(l_{t,j,n})}
$$

满足：

$$
\sum_{k=1}^{K}A_{t,k,n}=1
$$

### 4.6 Weighted token pooling

当前原始 v2.5 的一个问题是：如果 $A$ 近似均匀，所有 token 会得到完全相同的 patch 加权和。修复版仍然使用 attribution pooling，但要使用归一化权重，显式记录 slot area：

$$
\pi_{t,k}=\frac{1}{N}\sum_{n=1}^{N}A_{t,k,n}
$$

$$
\tilde{s}_{t,k}=\frac{\sum_{n=1}^{N}A_{t,k,n}W_vx_{t,n}}{\sum_{n=1}^{N}A_{t,k,n}+\epsilon}
$$

最终 token：

$$
s_{t,k}=\mathrm{LN}\left(W_o\tilde{s}_{t,k}+\lambda_{id}e_k\right)
$$

这里 $e_k$ 是 token identity embedding。$\lambda_{id}$ 不宜过大，因为如果 token 区别主要来自 $e_k$，它们看起来不坍塌但并不真正分工。推荐：

```yaml
lambda_id: 0.05 to 0.1
```

并额外记录 content-only token cosine，即去掉 id residual 前的 $\tilde{s}_{t,k}$ 的 offdiag cosine。

---

## 5. Global token 设计

Global token 不应该和 8 个 spatial tokens 一样走强竞争 assignment，否则它也可能被空间分工约束干扰。建议 global token 使用单独的 spatial readout：

$$
\alpha^g_{t,n}=\mathrm{softmax}_n(l^g_{t,n})
$$

$$
g_t=\mathrm{LN}\left(\sum_{n=1}^{N}\alpha^g_{t,n}W_gx_{t,n}\right)
$$

训练早期让 global attribution 接近均匀：

$$
l^g_{t,n}=\epsilon_g\cdot f_g(x_{t,n},p_n)
$$

其中 $\epsilon_g$ 初始较小，例如 $0.1$，然后逐渐增大到 $1.0$。这样 global token 先保留整体状态，不会过早只盯小运动区域。

Global next loss 必须保留：

$$
L_{global-next}=\|\hat{g}_{t+1}-\mathrm{sg}(g_{t+1})\|_2^2
$$

同时记录 global target 和 predicted global 的分布：

```text
global_target_norm_mean/std
global_pred_norm_mean/std
global_target_variance_per_dim_mean
global_pred_variance_per_dim_mean
global_pred_to_target_cosine
global_pred_mse
```

---

## 6. Predictor

Predictor 输入仍然是：

$$
Y_t=[g_t,s_{t,1},\dots,s_{t,K}]
$$

预测：

$$
\hat{Y}_{t+1}=[\hat{g}_{t+1},\hat{s}_{t+1,1},\dots,\hat{s}_{t+1,K}]
$$

继续使用 `FactorizedSlotPredictor`，但需要注意：如果 target tokens 坍塌，predictor 再健康也没意义。只有在 tokenizer 诊断通过后，`slot_next_loss` 才是有效学习目标。

推荐训练策略：

```text
1. warmup 阶段 slot_next_weight 小或为 0.03
2. attribution 分工指标达标后提升到 0.1
3. 如果 tokens 再次坍塌，优先修 tokenizer，不要继续加 predictor depth
```

---

## 7. Attribution Decoder

Decoder 输入 predicted tokens：

$$
\hat{g}_{t+1},\hat{s}_{t+1,k}
$$

输出 predicted next attribution：

$$
\hat{B}_{t+1,k,n}
$$

和 predicted patch feature：

$$
\hat{x}_{t+1,n}=\sum_{k=1}^{K}\hat{B}_{t+1,k,n}U_s\hat{s}_{t+1,k}
$$

Decoder 不应该有足够强的 position-only 或 global-only shortcut。必须保留 anti-shortcut 诊断：

```text
zero-token recon
query-shuffle recon
position-only recon
```

如果 query-shuffle 后 patch reconstruction 几乎不变，说明 decoder 没有真正使用 token content；如果 zero-token / position-only 也能重建得很好，说明 patch-next loss 的下降不可信。

---

## 8. 损失函数：保留核心，修 tokenizer 分工

v2.5 修复版的总 loss：

$$
L=L_{pred}+\lambda_pL_{patch-next}+\lambda_{sig}L_{SIGReg}+\lambda_aL_{attr-reg}
$$

其中：

$$
L_{pred}=L_{global-next}+\lambda_sL_{spatial-next}
$$

### 8.1 Global next loss

$$
L_{global-next}=\|\hat{g}_{t+1}-\mathrm{sg}(g_{t+1})\|_2^2
$$

### 8.2 Spatial next loss

$$
L_{spatial-next}=\frac{1}{K}\sum_{k=1}^{K}\|\hat{s}_{t+1,k}-\mathrm{sg}(s_{t+1,k})\|_2^2
$$

在 token collapse 修复前，$\lambda_s$ 不要太大。建议：

```yaml
slot_next:
  weight_warmup: 0.03
  weight_main: 0.1
```

### 8.3 Patch-next loss

Patch-next 可以继续使用 focal regression，但要把它从“唯一成功指标”降级为 structured prediction 的一部分。

$$
L_{patch-next}=L_{focal}(\hat{X}_{t+1},\mathrm{sg}(\bar{X}_{t+1}))
$$

同时必须记录 current / teacher-forced / predicted 三条路径：

```text
current_patch_recon_loss
teacher_forced_patch_next_loss
predicted_patch_next_loss
```

如果 predicted patch-next 降而 current/teacher-forced 不好，说明 decoder 可能在走 shortcut。

### 8.4 SIGReg

SIGReg 保留，但要分开看：

$$
L_{SIGReg}=w_gL_{sig-global}+w_sL_{sig-spatial}+w_pL_{sig-patch-target}+w_rL_{sig-patch-recon}
$$

建议初始：

```yaml
sigreg:
  global_weight: 0.03
  spatial_weight: 0.005
  patch_target_weight: 0.001
  patch_recon_weight: 0.0001
  patch_stat_weight: 0.01
```

注意：SIGReg 不能替代同帧 token decorrelation。当前实验证明 spatial tokens 可以在同一帧完全重复而仍然绕过总体 SIGReg，所以必须额外做 within-frame token decorrelation。

### 8.5 Attribution regularization

把所有 tokenizer 分工约束合成一项：

$$
L_{attr-reg}=w_{sharp}L_{sharp}+w_{overlap}L_{overlap}+w_{area}L_{area}+w_{proto}L_{proto}+w_{tok}L_{tok-decorr}
$$

#### Per-patch sharpness

每个 patch 不应平均分给 8 个 tokens：

$$
L_{sharp}=\frac{1}{BN T}\sum_{b,t,n}H(A_{b,t,:,n})
$$

最小化该项会降低 assignment entropy。

#### Attribution overlap penalty

不同 tokens 不应覆盖完全相同区域：

$$
O_{t,k,l}=\frac{\sum_n A_{t,k,n}A_{t,l,n}}{\sqrt{\sum_n A_{t,k,n}^2}\sqrt{\sum_n A_{t,l,n}^2}+\epsilon}
$$

$$
L_{overlap}=\frac{1}{K(K-1)}\sum_{k\neq l}O_{t,k,l}^2
$$

#### Area range loss

避免一个 token 吃全图，也避免 token 永久空：

$$
\pi_{t,k}=\frac{1}{N}\sum_nA_{t,k,n}
$$

$$
L_{area}=\frac{1}{K}\sum_k\left[\max(0,\pi_{min}-\pi_{t,k})^2+\max(0,\pi_{t,k}-\pi_{max})^2\right]
$$

推荐：

```yaml
pi_min: 0.03
pi_max: 0.35
```

对于 $K=8$，均匀 area 是 $0.125$；这个范围允许不同 token 面积不一样，但不允许全空或全图。

#### Prototype diversity

$$
L_{proto}=\frac{1}{K(K-1)}\sum_{k\neq l}\left(\frac{q_k^Tq_l}{\|q_k\|\|q_l\|}\right)^2
$$

#### Token decorrelation

同一帧 spatial tokens 不应该完全一样：

$$
L_{tok-decorr}=\frac{1}{K(K-1)}\sum_{k\neq l}\max(0,\cos(s_{t,k},s_{t,l})-\rho)^2
$$

推荐 $\rho=0.3$ 或 $0.5$。早期可以用更强权重，后期降低。

### 8.6 推荐初始 loss 权重

```yaml
loss:
  global_next:
    weight: 1.0
  spatial_next:
    weight: 0.03        # warmup; later 0.1
  patch_next:
    weight: 0.3
  sigreg:
    global_weight: 0.03
    spatial_weight: 0.005
    patch_target_weight: 0.001
    patch_recon_weight: 0.0001
    patch_stat_weight: 0.01
  attr_reg:
    sharp_weight: 0.02
    overlap_weight: 0.05
    area_weight: 0.02
    proto_weight: 0.01
    token_decorr_weight: 0.05
  anchor:
    lambda_max: 2.0
    lambda_min: 0.25
    decay_steps: 20000
```

如果 `spatial_token_cosine_offdiag_mean_metric` 仍然接近 1.0，优先加大：

```text
token_decorr_weight
overlap_weight
anchor.lambda_max
attr_logit_scale
```

而不是调 predictor。

---

## 9. 训练阶段

### 9.1 Phase A：Tokenizer 分工 smoke

目标：先证明 target spatial tokens 不再坍塌。

训练 1000-3000 steps，开启：

```text
global_next: low/normal
patch_next: optional
attr_reg: on
sigreg: on
spatial_next: very low or off
```

推荐：

```yaml
global_next.weight: 0.5
spatial_next.weight: 0.0
patch_next.weight: 0.1
attr_reg: on
```

通过标准：

```text
spatial_token_cosine_offdiag_mean < 0.7
spatial_token_cosine_offdiag_max  < 0.95
assignment_pmax_mean              > 0.20
assignment_entropy                < log(8) - 0.25
slot_area_min                     > 0.02
slot_area_max                     < 0.45
```

如果 Phase A 不通过，不进入 predictor 实验。

### 9.2 Phase B：Joint one-step prediction

目标：global next、spatial next、patch next 同时学习，但 patch-next 不允许掩盖 token collapse。

开启：

```yaml
global_next.weight: 1.0
spatial_next.weight: 0.03 -> 0.1
patch_next.weight: 0.3
attr_reg: on
sigreg: on
```

通过标准：

```text
global_next_loss 下降且 global_pred_variance 不坍塌
spatial_next_loss 下降且 target spatial token 不坍塌
patch_next_loss 下降
spatial_token_cosine_offdiag_mean 不反弹到 1.0
pred_spatial_token_cosine_offdiag_mean 不接近 1.0
```

### 9.3 Phase C：Decoder / attribution diagnostics

目标：确认 patch-next 下降确实来自 tokens，而不是 position/global shortcut。

每个 epoch 运行：

```text
zero-token decoder
query-shuffle decoder
position-only decoder
current decode
teacher-forced next decode
predicted next decode
```

通过标准：

```text
normal_recon_mse < zero_token_recon_mse
normal_recon_mse < shuffled_token_recon_mse
normal_recon_mse < position_only_recon_mse
slot_shuffle_delta > 0
zero_token_delta   > 0
```

### 9.4 Phase D：Planning diagnostic

只有当 B/C 通过后再做 CEM cost sweep。

Planning cost：

$$
C=C_{global}+\lambda_s C_{spatial}
$$

扫：

```text
lambda_s = 0, 0.003, 0.01, 0.03, 0.1
```

判断：

```text
global + small spatial cost 是否稳定优于 global_only
spatial-only 不是重点，但不能完全随机
slot cost 与 task distance 是否正相关
```

---

## 10. 必须记录的指标

### 10.1 Spatial token collapse 指标

```text
spatial_token_cosine_offdiag_mean_metric
spatial_token_cosine_offdiag_max_metric
spatial_content_token_cosine_offdiag_mean_metric   # 去掉 id residual 前
pred_spatial_token_cosine_offdiag_mean_metric
pred_spatial_token_cosine_offdiag_max_metric
spatial_token_variance_per_dim_mean_metric
pred_spatial_token_variance_per_dim_mean_metric
```

### 10.2 Attribution 指标

```text
assignment_entropy_metric
assignment_pmax_mean_metric
assignment_pmax_p90_metric
slot_area_mean_metric
slot_area_std_metric
slot_area_min_metric
slot_area_max_metric
slot_overlap_mean_metric
slot_overlap_max_metric
slot_attr_tv_metric
slot_attr_temporal_iou_metric
anchor_distance_mean_metric
anchor_lambda_metric
attr_logit_scale_metric
```

### 10.3 Prototype / anchor 指标

```text
prototype_cosine_offdiag_mean_metric
prototype_cosine_offdiag_max_metric
anchor_center_min_distance_metric
anchor_sigma_mean_metric
anchor_sigma_std_metric
```

### 10.4 Global / spatial prediction 指标

```text
global_next_loss
global_pred_to_target_cosine_metric
global_target_variance_per_dim_mean_metric
global_pred_variance_per_dim_mean_metric
spatial_next_loss
spatial_pred_to_target_cosine_metric
same_index_spatial_mse_metric
hungarian_spatial_mse_metric
same_hungarian_ratio_metric
```

### 10.5 Patch-next 指标

```text
patch_next_loss
patch_next_mse_metric
patch_next_cosine_metric
patch_current_loss
patch_tf_next_loss
patch_pred_next_loss
change_region_error_metric
background_region_error_metric
focal_weight_mean_metric
focal_weight_max_metric
focal_weight_clip_fraction_metric
focal_weight_delta_corr_metric
```

### 10.6 Anti-shortcut 指标

```text
normal_recon_mse_metric
zero_token_recon_mse_metric
position_only_recon_mse_metric
query_shuffle_recon_mse_metric
zero_token_recon_delta_metric
position_only_recon_delta_metric
query_shuffle_recon_delta_metric
```

### 10.7 Loss 比例与梯度

```text
structured_pred_loss_fraction_metric
attr_reg_loss_fraction_metric
sigreg_loss_fraction_metric
patch_next_loss_fraction_metric
grad_norm_tokenizer_metric
grad_norm_predictor_metric
grad_norm_decoder_metric
grad_norm_patch_basis_metric
```

---

## 11. 必须保存的可视化

每次 validation 固定同一批样本，保存以下 panel。

### 11.1 Token collapse panel

包含：

```text
current RGB
next RGB
target spatial token cosine matrix
pred spatial token cosine matrix
slot area bar chart
assignment entropy map
assignment argmax map
```

如果 token cosine matrix 全亮，说明仍然坍塌。

### 11.2 Attribution map panel

对 $K=8$ 个 tokens 逐个画：

```text
A_t,k,n current attribution
A_t+1,k,n target next attribution
Bhat_t+1,k,n predicted next attribution
anchor prior heatmap for token k
```

每个 token 一行，列为 current / target next / predicted next / anchor prior。

### 11.3 Patch prediction panel

包含：

```text
current RGB
next RGB
target next patch PCA
pred next patch PCA
next patch error map
focal weight map
change weight map
hard weight map
rarity weight map
```

注意 focal weight 要拆成分量可视化，不要只画最终权重。

### 11.4 Anti-shortcut panel

包含：

```text
normal recon PCA
zero-token recon PCA
position-only recon PCA
query-shuffle recon PCA
normal error
zero-token error
position-only error
query-shuffle error
```

如果四张 recon PCA 很像，说明 decoder 不依赖 tokens。

### 11.5 Temporal consistency panel

对每个 token 画：

```text
attribution center trajectory over time
slot area over time
spatial token norm over time
spatial token cosine to previous frame
```

---

## 12. Ablation 实验矩阵

### 12.1 必做 ablations

| 实验 | 目的 | 预期 |
|---|---|---|
| baseline v2.5 原始 tokenizer | 复现 collapse | cosine offdiag=1, entropy=logK |
| + attr sharp only | 检查 softmax sharpness 是否够 | pmax 上升但可能重复 |
| + token decorrelation | 检查 token 重复是否缓解 | token cosine 下降 |
| + anchor prior | 打破空间对称性 | entropy 下降，area 分开 |
| + overlap + area range | 防止重复/全空 | area 分布健康 |
| full tokenizer fix | 完整目标 | token 分工稳定 |

### 12.2 Anchor ablation

```text
no_anchor
fixed_anchor_lambda_1
fixed_anchor_lambda_2
fixed_anchor_decay_2_to_0.25
learnable_anchor_after_warmup
```

判断：

```text
no_anchor 是否仍 collapse
fixed_anchor 是否过度 grid 化
anchor decay 后分工是否保持
learnable anchor 是否漂到同一区域
```

### 12.3 Loss ablation

```text
patch_next only
patch_next + global_next
patch_next + global_next + spatial_next
patch_next + global_next + spatial_next + attr_reg
full + SIGReg
```

判断：

```text
哪个 loss 组合首次阻止 token collapse
patch_next 是否掩盖 global/spatial collapse
SIGReg 是否改善分布但不解决同帧重复
```

### 12.4 Planning ablation

```text
global_only
global + spatial same-index cost, lambda=0.003
global + spatial same-index cost, lambda=0.01
global + spatial same-index cost, lambda=0.03
global + spatial same-index cost, lambda=0.1
spatial_only diagnostic
```

---

## 13. 判断假设成立的标准

v2.5 修复版要分层判断。

### 13.1 Tokenizer 层成立

必须满足：

```text
spatial_token_cosine_offdiag_mean_metric < 0.7
spatial_token_cosine_offdiag_max_metric  < 0.95
assignment_pmax_mean_metric              > 0.20
assignment_entropy_metric                < log(8) - 0.25
slot_area_min_metric                     > 0.02
slot_area_max_metric                     < 0.45
slot_overlap_mean_metric                 明显低于原始 v2.5
```

### 13.2 Predictor 层成立

必须满足：

```text
global_next_loss 下降，且 global_pred_variance 不坍塌
spatial_next_loss 下降，且 pred spatial tokens 不全一样
same_hungarian_ratio 接近 1，而不是远大于 1
```

### 13.3 Patch decoder 层成立

必须满足：

```text
patch_next_loss 下降
current / teacher-forced / predicted 三条路径至少 current 和 teacher-forced 能明显重建
zero-token / shuffle / position-only recon 明显差于 normal recon
change-region error 下降，而不是只下降 background error
```

### 13.4 Planning 层成立

必须满足：

```text
global + small spatial cost 在 paired eval 上有净增益
slot cost 与 task distance 正相关
CEM 不会因为 spatial cost 高权重而明显退化
```

如果只满足 patch-next 下降，但 token collapse 指标不满足，则方案失败，不应进入 planning 主评估。

---

## 14. 具体修改清单

### 14.1 修改 AttributablePredictiveTokenizer

新增：

```python
slot_queries: (K, D)
slot_id_embedding: (K, D)
anchor_centers: (K, 2)
anchor_log_sigma: (K,)
attr_logit_scale: scalar
```

forward 输出：

```python
global_emb:      (B,T,D)
spatial_tokens:  (B,T,K,D)
slot_attr:       (B,T,K,N)
global_attr:     (B,T,N)
slot_area:       (B,T,K)
slot_contrib:    (B,T,K,N,D)
attr_logits:     (B,T,K,N)
```

### 14.2 修改 loss/metrics

新增 `attr_reg`：

```python
attr_entropy_loss
overlap_loss
area_range_loss
prototype_diversity_loss
token_decorrelation_loss
```

同时记录所有分项，不要只记录总和。

### 14.3 修改可视化

新增：

```text
per-token attribution maps
anchor prior maps
token cosine matrices
slot area bars
focal weight components
anti-shortcut panel
```

### 14.4 修改训练 schedule

新增配置：

```yaml
wm:
  tokenizer:
    type: anchored_attributable
    num_spatial_tokens: 8
    attr_logit_scale_init: 5.0
    id_strength: 0.05
    anchor:
      enabled: true
      layout: grid_2x4
      lambda_max: 2.0
      lambda_min: 0.25
      decay_steps: 20000
      sigma_init: 0.45
      trainable_centers: false
      trainable_sigma: false

loss:
  spatial_next:
    warmup_weight: 0.03
    main_weight: 0.1
  attr_reg:
    sharp_weight: 0.02
    overlap_weight: 0.05
    area_weight: 0.02
    proto_weight: 0.01
    token_decorr_weight: 0.05
    area_min: 0.03
    area_max: 0.35
```

---

## 15. 最终建议

当前结果说明：原始 v2.5 的 patch-next objective 可以下降，但 global/spatial predictive state 仍然会坍塌。因此不要把 `patch_next_loss` 当作主要成功信号。下一版应优先修 tokenizer 的分工机制。

最小但有效的修法是：

```text
1. 引入 soft spatial anchors 打破 token 对称性。
2. 提高 attribution logit scale / 降低 temperature。
3. 加 per-patch assignment sharpness。
4. 加 attribution overlap penalty。
5. 加 area range，避免 token 全空或全图。
6. 加 within-frame token decorrelation，因为 SIGReg 不能解决同帧 token 重复。
7. 保留 next global token prediction。
8. patch-next 继续训练，但必须配合 anti-shortcut 和 token-health 指标。
```

如果做完这些后 token 仍然坍塌，就说明 attributable-token pooling 本身对当前 patch basis 不足以形成稳定概念分工。那时才应该考虑更强的结构，例如 region proposal prior、motion/change-guided attribution seed、或回到 query-token + decoder-attention 的 v2.4 路线，而不是继续只调 predictor。
