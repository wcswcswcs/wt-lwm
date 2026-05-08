# WT-LeWM v2.5：No-Stage Balanced Attributable Predictive Tokens 修改方案与实验计划

## 0. 这次修改的核心判断

当前 v2.5 的问题不再是最早的“所有 spatial/query tokens 完全一样”。新的 anchored tokenizer 已经把 token cosine 从接近 $1$ 拉了下来，assignment 也变 sharp 了；但是它走向了另一个失败模式：**token usage collapse**。也就是说，一部分 token 变成几乎空的 tiny response，另一部分 token 吃掉过大的空间区域。于是 token 不再全都一样，但也没有形成健康、稳定、可预测的分工。

这意味着继续只调 predictor 没有意义。因为 predictor 学的是 target tokens，而现在 target spatial tokens 自己已经不健康。如果 target token 的 attribution 面积极端不平衡，或者同一个 token 只是学成背景大区块，另一些 token 只剩点状响应，那么 `global_next_loss` 和 `spatial_next_loss` 即使下降，也不能说明模型学到了可规划的 object/world state。

更细地说，当前现象可以这样理解：

```text
旧失败：8 个 token 几乎一样，assignment 接近均匀。
新失败：token 不再一样，assignment 很 sharp，但 token 面积极端不均衡。
```

所以，下一版不应把重点放在“让 assignment 更 sharp”，而应放在：

```text
1. token 必须保持分工；
2. 每个 token 不能死掉；
3. 不能让单个 token 吃掉过大区域；
4. token representation 不能由面积大小直接支配；
5. patch-next 下降必须依赖 healthy tokens，而不是 decoder 局部捷径。
```

这份方案不采用分 stage 训练。训练从第一个 step 开始就是 joint training：tokenizer、global token、spatial tokens、predictor、patch decoder 和 SIGReg 同时参与优化。我们不会先单独训练 tokenizer，再单独训练 world model。为了稳定，不同 loss 和温度可以使用连续的 smooth schedule，但不会出现“先关掉某条路径，后面再打开”的阶段式训练。

最终目标是让同一个 objective 同时约束：

$$
\text{token 要分工} \quad + \quad \text{token 要可预测} \quad + \quad \text{predicted token 要能解释 next patch map} \quad + \quad \text{global token 要保持 planning 语义。}
$$

---

## 1. 当前实现与问题定位

v2.4 放弃了 slot-attention / adaptive-slot 机制，改成固定 index 的 query token 表征。其主干是 trainable ViT frontend、ConceptQueryTransformerAdaptor、FactorizedSlotPredictor 和 PatchQueryCrossAttentionDecoder。v2.4 中 query token 是 adaptor 直接产出的自由 token，patch-to-query assignment 和 decoder masks 主要是 diagnostic，并不决定 token 的形成。

v2.5 的设计稿把 query token 改成 attributable predictive token：token 必须通过 patch attribution 和 patch contribution 显式构成。形式上，每个 token 不再是自由 query self-attention 的输出，而是：

$$
\text{predictive token} = \sum_{\text{patch}} \text{spatial attribution} \times \text{patch contribution}.
$$

这个方向是对的。但当前 anchored v2.5 的日志说明，初版 attribution 机制还不够稳：它可以打破 token 全相同的坍塌，却没有阻止 token 面积坍塌。训练过程中 assignment 从接近均匀变得很 sharp，token cosine 下降，说明 token 差异被建立起来；但 slot area 逐渐出现极端不均衡，最小面积接近 $0$，最大面积接近甚至超过 $0.45$。这说明模型学到的是尖锐但不健康的 partition。

因此，这次修改的第一原则是：

> **不要再把 sharpness 当作成功。健康的 attribution 应该既不均匀，也不过度尖锐；既不死 token，也不 dominant token。**

第二原则是：

> **patch-next loss 下降只是必要条件，不是成功标准。只有 global/spatial token target 健康、token-next 不坍塌、decoder 不能绕过 token，patch-next 的下降才有意义。**

---

## 2. No-stage joint training 的总目标

我们保持 v2.5 的核心结构：

$$
Y_t = [g_t, s_t^1, s_t^2, \dots, s_t^K]
$$

其中：

- $g_t$ 是 global token，用于全局语义、dynamics 和 planning geometry；
- $s_t^k$ 是第 $k$ 个 attributable spatial token；
- $K=8$ 是当前默认 spatial token 数；
- 每个 $s_t^k$ 必须由 patch attribution pooling 得到，而不是自由 query token；
- predictor 预测下一帧完整 state：

$$
\hat{Y}_{t+1} = [\hat{g}_{t+1}, \hat{s}_{t+1}^1, \dots, \hat{s}_{t+1}^K].
$$

单次 joint training 的总 loss 写成：

$$
L
=
L_{\text{token-next}}
+
\lambda_p L_{\text{patch-next}}
+
\lambda_a L_{\text{attr-reg}}
+
\lambda_s L_{\text{SIGReg}}.
$$

这不是很多分散 loss 的堆叠，而是四个清晰目标：

1. $L_{\text{token-next}}$：保证 global token 和 spatial tokens 是可预测的 world state；
2. $L_{\text{patch-next}}$：保证 predicted tokens 能解释下一帧 dense patch feature map；
3. $L_{\text{attr-reg}}$：保证 attribution 不均匀坍塌、不 token death、不 dominant token；
4. $L_{\text{SIGReg}}$：保证 global、spatial token、patch target/recon feature 分布不坍塌。

所有项从 step 0 开始存在，不再采用“先训 tokenizer、再训 predictor、再训 planning”的 stage 训练方式。

---

## 3. 模型修改一：Balanced Attributable Tokenizer

### 3.1 输入与目标

模型输入 patch basis：

$$
x_{t,n} \in \mathbb{R}^D, \quad n=1,\dots,N.
$$

这里 $x_{t,n}$ 是 adaptor 输出的 world-model patch feature，不是 raw RGB，也不是自由 decoder hidden。v2.5 的 tokenizer 要从这些 patch features 中构造：

$$
g_t \in \mathbb{R}^D,
$$

$$
s_t^k \in \mathbb{R}^D, \quad k=1,\dots,K.
$$

每个 spatial token 必须有 attribution map：

$$
A_{t,k,n} \in [0,1].
$$

每个 patch 的 token assignment 归一：

$$
\sum_{k=1}^{K} A_{t,k,n} = 1.
$$

同时，每个 token 的平均面积为：

$$
\pi_{t,k} = \frac{1}{N}\sum_{n=1}^{N} A_{t,k,n}.
$$

我们希望 $\pi_{t,k}$ 位于健康区间，而不是接近 $0$ 或接近 $0.5$：

$$
\pi_{\min} \leq \pi_{t,k} \leq \pi_{\max}.
$$

当前建议：

```yaml
pi_min: 0.04
pi_max: 0.30
```

对于 $K=8$，均匀面积是 $1/8=0.125$。这里不要求严格均匀，只要求不要死 token，也不要 dominant token。

---

### 3.2 Anchored attribution logits

每个 token 有一个 learnable prototype $q_k$，也有一个 soft spatial anchor $a_k$。对 patch $n$，patch 坐标为 $u_n$。attribution logits 为：

$$
\ell_{t,k,n}
=
\alpha \cdot q_k^\top \phi(x_{t,n})
+
\lambda_{\text{anchor}} b_{k,n}^{\text{anchor}}
+
b_k.
$$

其中 soft anchor prior 是：

$$
b_{k,n}^{\text{anchor}}
=
-
\frac{\|u_n-a_k\|_2^2}{2\sigma_k^2}.
$$

这里 anchor 不是让 token 永远固定看某个绝对位置。它的作用只是打破 token 对称性，并给初期 attribution 一个局部性先验。真正的 content term $q_k^\top\phi(x_{t,n})$ 仍然可以让 token 随对象移动、响应不同区域。

建议初始配置：

```yaml
tokenizer:
  num_spatial_tokens: 8
  attr_logit_scale: 3.0
  use_spatial_anchor: true
  anchor_lambda: 1.25
  anchor_sigma: 0.45
```

如果允许连续 smooth schedule，可以使用：

```yaml
tokenizer:
  attr_logit_scale_init: 2.5
  attr_logit_scale_max: 4.0
  anchor_lambda_init: 2.0
  anchor_lambda_min: 0.75
  anchor_decay_steps: 50000
  anchor_sigma_init: 0.45
```

这不是 stage 训练。所有 loss 从一开始都存在，只是 anchor strength 平滑变化，避免训练早期 token 被竞争掉。

---

### 3.3 Balanced assignment：优先 Sinkhorn，备选 area range

普通 softmax 只能保证每个 patch 被分配到某些 token：

$$
\sum_k A_{t,k,n}=1.
$$

但它不能保证每个 token 都被使用。当前 token usage collapse 就是这个问题。因此 v2.5 修正版优先使用 balanced assignment。

令：

$$
K_{t,k,n} = \exp(\ell_{t,k,n}).
$$

我们用 Sinkhorn 将 $K$ 投影成一个近似满足行列约束的矩阵 $A$：

$$
\sum_k A_{t,k,n} = 1,
$$

$$
\sum_n A_{t,k,n} \approx N\pi_k^{\text{target}}.
$$

$\pi_k^{\text{target}}$ 可以先取 $1/K$，但这只是防止 token death 的 soft balancing，不表示真实对象必须等面积。

如果实现 Sinkhorn 成本太高，先使用普通 softmax，并加入 area range loss：

$$
L_{\text{area}}
=
\frac{1}{K}\sum_k
\left[
\max(0,\pi_{\min}-\pi_{t,k})^2
+
\max(0,\pi_{t,k}-\pi_{\max})^2
\right].
$$

这比单纯的 entropy/sharpness 更重要，因为当前失败就是面积分布坍塌。

建议代码支持两种模式：

```yaml
tokenizer:
  assignment: balanced_softmax  # first implementation
  # assignment: sinkhorn        # later implementation
```

`balanced_softmax` 可以先保持普通 softmax，但 area range 作为强约束进入 $L_{\text{attr-reg}}$。

---

### 3.4 Entropy band，而不是单纯 sharpness

过去如果直接最小化 assignment entropy：

$$
L_{\text{sharp}} = H(A),
$$

模型会把 assignment 越推越尖，最终出现 tiny point tokens 和 dominant background token。当前 run 已经显示：assignment 变 sharp 后，不是自然形成好分工，而是面积极端化。

所以改成 entropy band。每个 patch 的 token entropy：

$$
H_{t,n} = -\sum_k A_{t,k,n}\log(A_{t,k,n}+\epsilon).
$$

约束它处在健康范围：

$$
L_{\text{entropy-band}}
=
\frac{1}{N}\sum_n
\left[
\max(0,H_{\min}-H_{t,n})^2
+
\max(0,H_{t,n}-H_{\max})^2
\right].
$$

对于 $K=8$，$\log K \approx 2.079$。建议：

```yaml
entropy_min: 0.25
entropy_max: 1.20
```

这意味着：

```text
assignment 不能接近均匀，也不能过度 one-hot。
```

---

### 3.5 Area-normalized token pooling

如果 token 用 sum pooling：

$$
s_{t,k} = \sum_n A_{t,k,n} Vx_{t,n},
$$

大面积 token 的 norm 会自然更大，predictor 和 decoder 会偏向 dominant token。要改成 area-normalized mean pooling：

$$
\bar{v}_{t,k}
=
\frac{\sum_n A_{t,k,n} Vx_{t,n}}{\sum_n A_{t,k,n}+\epsilon}.
$$

然后用 area 和 identity embedding 辅助构造 token：

$$
s_{t,k}
=
\text{LN}\left(
W_o [\bar{v}_{t,k}; \log(\pi_{t,k}+\epsilon); e_k]
\right).
$$

其中 $e_k$ 是固定 token identity embedding。

这一步非常关键。它让 token representation 不再由面积大小支配。面积仍然通过 attribution map $A_{t,k,n}$ 表达，但不会偷偷通过 token norm 决定 downstream prediction。

---

## 4. 模型修改二：global token 必须保留，并和 spatial tokens 绑定

你明确希望保留 next global token prediction，这是正确的。v2.5 的 global token 负责全局语义、任务状态和 planning geometry。它不能被 patch-next loss 替代。

Global token 的构成建议为：

$$
g_t^{\text{patch}}
=
\sum_n \alpha^g_{t,n} W_g x_{t,n},
$$

其中 $\alpha^g$ 是 global attribution，初期可以接近均匀，但允许内容调制。

Spatial token pool：

$$
\bar{s}_t = \frac{1}{K}\sum_k s_{t,k}.
$$

Global token：

$$
g_t
=
\text{LN}\left(
 g_t^{\text{patch}} + F_g(g_t^{\text{patch}}, \bar{s}_t)
\right).
$$

这里不要让 global token 完全独立于 spatial tokens，否则 `global_next_loss` 会绕开 spatial token 分工。也不要让 global token 直接参与 patch decoder 的主路径，否则 decoder 可能用 global shortcut 绕过 spatial tokens。

下一帧 global prediction：

$$
L_{\text{global-next}}
=
\|\hat{g}_{t+1}-\text{sg}(g_{t+1})\|_2^2.
$$

这项必须保留，并且权重应当是 token-next 中最大的：

```yaml
loss:
  token_next:
    global_weight: 1.0
```

---

## 5. 模型修改三：predictor 仍然预测完整 state

Predictor 输入完整 state：

$$
Y_t = [g_t, s_t^1, \dots, s_t^K].
$$

动作条件为 $a_t$。预测：

$$
\hat{Y}_{t+1} = P_\psi(Y_{\leq t}, a_{\leq t}).
$$

拆开：

$$
\hat{Y}_{t+1} = [\hat{g}_{t+1}, \hat{s}_{t+1}^1, \dots, \hat{s}_{t+1}^K].
$$

Spatial token same-index prediction：

$$
L_{\text{spatial-next}}
=
\frac{1}{K}\sum_k
\|\hat{s}_{t+1}^k-\text{sg}(s_{t+1}^k)\|_2^2.
$$

Token-next 总项：

$$
L_{\text{token-next}}
=
L_{\text{global-next}}
+
\lambda_{sp}L_{\text{spatial-next}}.
$$

建议：

```yaml
loss:
  token_next:
    global_weight: 1.0
    spatial_weight: 0.3
```

为什么 spatial weight 不是 $1.0$？因为早期 spatial tokens 的分工仍在稳定。如果 spatial-next 权重过大，predictor 会强行拟合尚未健康的 target spatial tokens。$0.3$ 足够让 world-model loss 进入 tokenizer，但不会压过 attribution regularization。

---

## 6. 模型修改四：patch-next 必须依赖 predicted tokens，但不应独占目标

Patch-next loss 继续保留，因为它是 dense spatial supervision，能防止 token prediction 只学到抽象均值。但 patch-next 下降不等于 token state 健康，所以它必须和 attribution health 一起看。

Predicted patch map 必须从 predicted tokens 解码：

$$
\hat{P}_{t+1} = D(\hat{g}_{t+1}, \hat{s}_{t+1}^{1:K}).
$$

不要允许 patch-level hidden 直接预测 patch map，否则 token bottleneck 会被绕开。

同时 decoder 要输出 predicted attribution / contribution：

$$
\hat{B}_{t+1,k,n}, \quad \hat{C}_{t+1,k,n}.
$$

Predicted patch feature：

$$
\hat{P}_{t+1,n} = \sum_k \hat{B}_{t+1,k,n}\hat{C}_{t+1,k,n}.
$$

这确保 patch-next 的解释来自 tokens，而不是位置模板。

---

## 7. Patch-next focal loss：从乘法改成加法，并加入 cosine

当前 focal weight 需要拆分和稳定。建议从乘法形式改成加法形式：

$$
w_i
=
1
+
\alpha_{chg}\tilde{d}^{chg}_i
+
\alpha_{hard}\tilde{e}_i
+
\alpha_{rarity}\tilde{d}^{rarity}_i.
$$

其中：

$$
\tilde{d}^{chg}_i
=
\frac{\|P_{t+1,i}-P_{t,i}\|_2^2}{\frac{1}{N}\sum_j\|P_{t+1,j}-P_{t,j}\|_2^2+\epsilon},
$$

$$
\tilde{e}_i
=
\frac{\text{sg}(\|\hat{P}_{t+1,i}-P_{t+1,i}\|_2^2)}{\frac{1}{N}\sum_j\text{sg}(\|\hat{P}_{t+1,j}-P_{t+1,j}\|_2^2)+\epsilon},
$$

$$
\tilde{d}^{rarity}_i
=
\frac{\|P_{t+1,i}-\bar{P}_{t+1}\|_2^2}{\frac{1}{N}\sum_j\|P_{t+1,j}-\bar{P}_{t+1}\|_2^2+\epsilon}.
$$

然后：

$$
w_i = \text{clip}(w_i,1,w_{\max}).
$$

Patch loss 使用 SmoothL1 加 cosine：

$$
\rho_i
=
\text{SmoothL1}(\hat{P}_{t+1,i}, P_{t+1,i})
+
\beta_{cos}(1-\cos(\hat{P}_{t+1,i}, P_{t+1,i})).
$$

最终：

$$
L_{\text{patch-next}}
=
\frac{\sum_i w_i\rho_i}{\sum_i w_i+\epsilon}.
$$

推荐：

```yaml
patch_focal:
  mode: additive
  alpha_chg: 2.0
  alpha_hard: 0.5
  alpha_rarity: 1.0
  w_max: 5.0
  cosine_weight: 0.5
```

每次 validation 必须记录和可视化四种权重：

```text
change weight
hard weight
rarity weight
final focal weight
```

还要记录 `focal_clip_fraction`。如果大量 patch 被 clip 到上限，说明 focal 仍然在饱和。

---

## 8. Attribution regularization

Attribution regularization 是这次修改的核心。它不是辅助可有可无项，而是防止 v2.5 坍塌的主机制。

$$
L_{\text{attr-reg}}
=
\lambda_{area} L_{area}
+
\lambda_{ent}L_{entropy-band}
+
\lambda_{decorr}L_{token-decorr}
+
\lambda_{proto}L_{proto-div}
+
\lambda_{anchor}L_{anchor-prior}.
$$

### 8.1 Area range loss

$$
L_{area}
=
\frac{1}{K}\sum_k
\left[
\max(0,\pi_{\min}-\pi_k)^2
+
\max(0,\pi_k-\pi_{\max})^2
\right].
$$

推荐：

```yaml
area_weight: 0.15
pi_min: 0.04
pi_max: 0.30
```

这项优先级最高。它直接针对当前失败。

### 8.2 Entropy band loss

$$
L_{entropy-band}
=
\frac{1}{N}\sum_n
\left[
\max(0,H_{\min}-H_n)^2
+
\max(0,H_n-H_{\max})^2
\right].
$$

推荐：

```yaml
entropy_band_weight: 0.03
entropy_min: 0.25
entropy_max: 1.20
```

### 8.3 Token decorrelation

对同一帧 spatial tokens 做 decorrelation：

$$
L_{token-decorr}
=
\frac{1}{K(K-1)}\sum_{i\neq j}\cos(s_i,s_j)^2.
$$

推荐：

```yaml
token_decorr_weight: 0.05
```

这项在上一轮中有帮助，因为它把 token cosine 从接近 $1$ 拉了下来。但它不能单独解决 usage collapse，所以必须和 area loss 组合。

### 8.4 Prototype diversity

对 attribution prototypes 做 diversity：

$$
L_{proto-div}
=
\frac{1}{K(K-1)}\sum_{i\neq j}\cos(q_i,q_j)^2.
$$

推荐：

```yaml
proto_weight: 0.01
```

### 8.5 Anchor prior regularization

如果 anchor centers 是 learnable，需要防止所有 anchor 聚到一起。可以用 pairwise repulsion：

$$
L_{anchor-prior}
=
\frac{1}{K(K-1)}\sum_{i\neq j}\exp\left(-\frac{\|a_i-a_j\|_2^2}{2\sigma_a^2}\right).
$$

推荐：

```yaml
anchor_weight: 0.02
```

---

## 9. SIGReg 与 feature health

SIGReg 保持 LeWM 的精神：world-state latent 不能 collapse。v2.5 中至少包括：

$$
L_{\text{SIGReg}}
=
\lambda_g L_{sig-global}
+
\lambda_s L_{sig-spatial}
+
\lambda_p L_{sig-patch}
+
\lambda_r L_{sig-recon}
+
\lambda_{stat}L_{patch-stat}.
$$

Global SIGReg：

$$
L_{sig-global}=\text{SIGReg}(g_t).
$$

Spatial token SIGReg：

$$
L_{sig-spatial}=\text{SIGReg}(s_t^1,\dots,s_t^K).
$$

Patch target SIGReg：

$$
L_{sig-patch}=\text{SIGReg}(P_t).
$$

Patch recon SIGReg：

$$
L_{sig-recon}=\text{SIGReg}(\hat{P}_{t+1}).
$$

Patch statistics alignment：

$$
L_{patch-stat}
=
\|\mu(\hat{P}_{t+1})-\mu(P_{t+1})\|_2^2
+
\|\sigma(\hat{P}_{t+1})-\sigma(P_{t+1})\|_2^2.
$$

推荐初始权重：

```yaml
sigreg:
  global_weight: 0.09
  spatial_weight: 0.01
  patch_target_weight: 0.001
  patch_recon_weight: 0.0001
  patch_stat_weight: 0.01
```

注意：patch recon SIGReg 权重不能太大。它只负责防止 decoder 输出 collapse，不应该把 decoder 输出强行拉成高斯而压过 patch-next focal loss。

---

## 10. 推荐配置

下面是下一轮 no-stage joint training 推荐配置：

```yaml
wm:
  type: wt_lewm_v2_5_balanced_attributable
  num_spatial_tokens: 8
  embed_dim: 192
  history_size: 3
  num_preds: 1

  tokenizer:
    assignment: balanced_softmax
    use_spatial_anchor: true
    attr_logit_scale: 3.0
    anchor_lambda: 1.25
    anchor_sigma: 0.45
    pooling: area_normalized_mean

  predictor:
    keep_factorized: true
    same_index_tokens: true

  decoder:
    decode_from_predicted_tokens_only: true
    include_patch_hidden_shortcut: false
    output_token_contributions: true

loss:
  token_next:
    global_weight: 1.0
    spatial_weight: 0.3

  patch_next:
    weight: 0.25
    teacher_forced_weight: 0.05   # optional auxiliary, same run, not a stage
    current_weight: 0.0

  attr_reg:
    area_weight: 0.15
    entropy_band_weight: 0.03
    token_decorr_weight: 0.05
    proto_weight: 0.01
    anchor_weight: 0.02
    pi_min: 0.04
    pi_max: 0.30
    entropy_min: 0.25
    entropy_max: 1.20

  patch_focal:
    mode: additive
    alpha_chg: 2.0
    alpha_hard: 0.5
    alpha_rarity: 1.0
    w_max: 5.0
    cosine_weight: 0.5

  sigreg:
    global_weight: 0.09
    spatial_weight: 0.01
    patch_target_weight: 0.001
    patch_recon_weight: 0.0001
    patch_stat_weight: 0.01
```

The optional `teacher_forced_weight` is not a separate stage. It is a weak always-on diagnostic auxiliary in the same joint run. If you want the most minimal objective, set it to $0.0$ and keep teacher-forced next only as a validation metric.

---

## 11. 必须记录的指标

### 11.1 Attribution/tokenizer 健康指标

每个 train step 或至少每 $100$ step 记录：

```text
assignment_pmax_mean
assignment_pmax_p10 / p50 / p90
assignment_entropy_mean
assignment_entropy_min / max
slot_area_min
slot_area_max
slot_area_std
slot_area_entropy
effective_token_count
dead_token_rate
dominant_token_rate
area_range_violation
entropy_band_violation
```

定义：

$$
dead\_token\_rate = \frac{1}{K}\sum_k \mathbf{1}[\pi_k < 0.02].
$$

$$
dominant\_token\_rate = \frac{1}{K}\sum_k \mathbf{1}[\pi_k > 0.35].
$$

成功标准：

```text
slot_area_min > 0.03
slot_area_max < 0.35 preferred, at least < 0.40
effective_token_count > 5.5 for K=8
dead_token_rate ~= 0
dominant_token_rate ~= 0
assignment_pmax_mean between about 0.35 and 0.90
assignment_entropy neither near log(8) nor near 0
```

这组指标是当前最重要的停止/继续标准。如果这些不健康，patch-next 下降也不能说明 v2.5 成功。

---

### 11.2 Token collapse 和分工指标

记录：

```text
spatial_token_cosine_offdiag_mean
spatial_token_cosine_offdiag_max
spatial_content_token_cosine_offdiag_mean
prototype_cosine_offdiag_mean
spatial_token_norm_mean
spatial_token_norm_std
spatial_token_norm_by_area_corr
same_index_spatial_next_mse
hungarian_spatial_next_mse
same_hungarian_ratio
```

这里 `spatial_token_norm_by_area_corr` 很重要。它衡量 token norm 是否被 attribution 面积支配。如果 area-normalized pooling 生效，这个相关性应该下降。

成功标准：

```text
cosine_offdiag_mean 不能接近 1
cosine_offdiag_max 不应长期 > 0.95
same_hungarian_ratio 接近 1
spatial_token_norm_by_area_corr 不应长期很高
```

---

### 11.3 Global / spatial prediction 指标

记录：

```text
global_next_loss
spatial_next_loss
token_next_loss
global_next_cosine
spatial_next_cosine
pred_global_variance
target_global_variance
pred_spatial_variance
target_spatial_variance
pred_spatial_variance_ratio = pred_spatial_variance / target_spatial_variance
```

如果 patch-next 下降，但：

$$
\frac{\text{Var}(\hat{s})}{\text{Var}(s)} \ll 1,
$$

说明 predictor 仍然在向均值坍塌。

---

### 11.4 Patch prediction 指标

记录：

```text
patch_next_loss
patch_next_mse
patch_next_cosine
patch_tf_next_loss
patch_tf_next_cosine
patch_current_loss_metric_only
patch_error_top10_percent
patch_error_change_region
patch_error_rarity_region
```

并拆开 focal 权重：

```text
focal_change_weight_mean / p95 / max
focal_hard_weight_mean / p95 / max
focal_rarity_weight_mean / p95 / max
focal_final_weight_mean / p95 / max
focal_clip_fraction
```

成功标准：

```text
patch_next_loss 下降
patch_next_cosine 上升
focal_final_weight 不能退化成常数
focal_clip_fraction 不能长期过高
error 在 change / rarity 区域下降，而不只是背景下降
```

---

### 11.5 Decoder anti-shortcut 指标

记录：

```text
normal_recon_mse
zero_token_recon_mse
pos_only_recon_mse
shuffle_token_recon_mse
zero_token_margin = zero_token_mse - normal_mse
pos_only_margin = pos_only_mse - normal_mse
shuffle_token_margin = shuffle_mse - normal_mse
```

成功标准：

```text
zero_token_margin > 0
pos_only_margin > 0
shuffle_token_margin > 0
```

如果 shuffle-token 后误差几乎不升，说明 decoder 没用 token content。此时 patch-next loss 下降没有意义。

---

### 11.6 SIGReg / feature health 指标

记录：

```text
sig_global_loss
sig_spatial_loss
sig_patch_target_loss
sig_patch_recon_loss
patch_stat_loss
patch_target_norm_mean / std
patch_recon_norm_mean / std
patch_target_variance_per_dim_mean
patch_recon_variance_per_dim_mean
patch_recon_near_constant_metric
```

如果 patch target/recon 方差接近 $0$，说明 patch feature 或 reconstruction 坍塌。

---

## 12. 必须保存的可视化

### 12.1 Attribution identity panel

每个 validation sample 保存：

```text
current RGB
next RGB
goal RGB
assignment argmax
assignment entropy map
8 个 token 的 attribution map
8 个 token 的 area bar
token cosine matrix
prototype cosine matrix
```

这个 panel 用来判断：

```text
token 是否死掉？
是否单个 token 吃掉过大区域？
assignment 是否过度尖锐？
同一帧 token 是否高度相似？
```

---

### 12.2 Attribution over time panel

保存同一个样本的多个时间步：

```text
token0 attribution: t0,t1,t2,t3
token1 attribution: t0,t1,t2,t3
...
token7 attribution: t0,t1,t2,t3
token center trajectory
slot_area over time
```

这个 panel 用来判断相同 index 的 token 是否保持稳定概念，而不是每一帧乱跳。

---

### 12.3 Prediction panel

保存：

```text
target next feature PCA
pred next feature PCA
teacher-forced next feature PCA
next pred error
teacher-forced error
target delta norm
predicted change / delta norm
```

这个 panel 用于区分：

```text
是 target tokens / decoder 不行，还是 predictor 不行？
```

如果 teacher-forced next 已经差，不能怪 predictor。

---

### 12.4 Focal decomposition panel

保存：

```text
change weight map
hard weight map
rarity weight map
final focal weight map
focal clip mask
```

这个 panel 是为了确保 patch loss 真正关注小区域、变化区域和难点，而不是退化成平均 loss 或全部被 clip。

---

### 12.5 Token contribution panel

保存：

```text
每个 token 对 predicted next patch map 的 contribution norm
每个 token 的 predicted attribution map
每个 token 的 target attribution map
predicted vs target token area
predicted contribution PCA per token
```

这个 panel 是 v2.5 的核心可视化。因为 v2.5 的核心假设是 token 必须能归因回 patch-level contribution。没有 token contribution panel，就无法判断 predicted tokens 是否真的解释了 next patch map。

---

### 12.6 Decoder shortcut panel

保存：

```text
normal recon PCA
zero-token recon PCA
pos-only recon PCA
token-shuffle recon PCA
normal error
zero-token error increase
pos-only error increase
shuffle error increase
```

这个 panel 用来判断 decoder 是否绕过 token content。

---

## 13. 实验矩阵：全部都是 single-run joint training

你不想分 stage，所以实验设计全部采用单次 joint training。每个 run 从头到尾都同时训练 tokenizer、predictor、decoder 和 SIGReg，只改某个设计因素。

### Run A：当前 v2.5 baseline 复现

目的：复现当前 token usage collapse。

记录所有指标和可视化，作为对照。

成功/失败判断：

```text
如果 slot_area_min 仍接近 0，slot_area_max 接近 0.45 以上，则确认 baseline failure 可复现。
```

---

### Run B：Area range + entropy band

修改：

```text
加入 L_area
sharpness 改成 entropy band
```

其他保持不变。

目标：验证 dead token 和 dominant token 是否缓解。

判断标准：

```text
slot_area_min 明显提高
slot_area_max 明显下降
effective_token_count 提高
patch_next 不应明显恶化
```

---

### Run C：Balanced/Sinkhorn assignment

修改：

```text
普通 softmax -> balanced_softmax 或 Sinkhorn
```

目标：验证 assignment 层面直接控制 token usage 是否更有效。

判断标准：

```text
slot_area 分布比 Run B 更稳定
assignment_pmax 不应过低
spatial token cosine 不应回到 1
```

---

### Run D：Area-normalized pooling

修改：

```text
sum pooling -> area-normalized mean pooling
```

目标：验证 token norm 是否不再受面积支配。

关键指标：

```text
spatial_token_norm_by_area_corr
pred_spatial_variance_ratio
same_hungarian_ratio
```

如果 area-normalized pooling 有效，token norm 与 area 的相关性应下降，spatial-next 不应继续被 dominant token 主导。

---

### Run E：Full balanced attributable tokenizer

修改：

```text
area range + entropy band + balanced assignment + area-normalized pooling + additive focal
```

这是主候选 run。

判断标准：

```text
slot_area_min > 0.03
slot_area_max < 0.40
effective_token_count > 5.5
spatial_token_cosine_offdiag_mean 不接近 1
pred_spatial_variance_ratio 不接近 0
patch_next 下降且 contribution maps 有分工
```

---

### Run F：Full run + teacher-forced auxiliary off

如果 Run E 中 patch-next 学得好但担心 teacher-forced auxiliary 影响 joint objective，则把：

```yaml
patch_next.teacher_forced_weight: 0.0
```

其他不变。

目标：确认模型不依赖 teacher-forced auxiliary。

---

## 14. 什么时候可以看 planning

在以下条件满足前，不建议使用 PushT planning success 作为主要指标：

```text
slot_area_min > 0.03
slot_area_max < 0.40
effective_token_count > 5.5
spatial_token_cosine_offdiag_mean 不接近 1
pred_spatial_variance_ratio 不接近 0
patch_tf_next 有结构
pred_next PCA 不再是纯平滑色块
shuffle_token_margin > 0
```

满足后再做 planning cost sweep：

```text
global_only
global + 0.003 spatial
global + 0.01 spatial
global + 0.03 spatial
global + 0.1 spatial
spatial_only diagnostic
```

记录：

```text
success_rate
paired gains / losses
CEM selected cost
global_cost distribution
spatial_cost distribution
Spearman(C_global, task_distance)
Spearman(C_spatial, task_distance)
Spearman(C_global + lambda C_spatial, task_distance)
```

之前 WT-LeWM-Lite 的实验已经说明，token cost 不应过早高权重进入 CEM。entity-only 很差，小权重才能作为 global cost 的辅助。因此 v2.5 即使 token 质量改善，也必须从小权重 sweep 开始。

---

## 15. 早停与失败判据

下一轮训练可以在 validation 或固定 interval 上使用以下早停规则。

### 15.1 Attribution failure

如果连续多个 validation 出现：

```text
slot_area_min < 0.01
slot_area_max > 0.45
```

则停止。说明 token usage collapse 仍未修复。

### 15.2 Uniform collapse

如果：

```text
spatial_token_cosine_offdiag_mean > 0.95
assignment_entropy 接近 log(8)
assignment_pmax_mean 接近 1/8
```

则停止。说明回到旧 collapse。

### 15.3 Predictor collapse

如果：

```text
patch_next_loss 下降
但 pred_spatial_variance_ratio < 0.1
```

则停止或降 patch-next 权重。说明 patch decoder 下降没有转化为可预测 spatial state。

### 15.4 Decoder shortcut

如果：

```text
shuffle_token_margin <= 0
或者 pos_only_margin <= 0
```

说明 decoder 没有真正用 token content。此时 patch-next 不可信。

---

## 16. 修改优先级

如果只做最小修改，优先级如下：

1. 加 area range loss，直接防 token death / dominant token；
2. sharpness 改 entropy band，避免过度 one-hot；
3. pooling 改 area-normalized mean，防 token norm 被面积支配；
4. patch focal 从乘法改加法并加 cosine；
5. 增加 focal 分量可视化和 token contribution panel；
6. 如果 area 仍不稳，再上 Sinkhorn balanced assignment。

最小代码改动不需要立刻重写 predictor，也不需要增大 decoder。当前失败不是 capacity 不够，而是 attribution objective 没有约束出健康分工。

---

## 17. 最终判断

这次修改的本质是：

> **v2.5 不需要回到 Slot Attention，也不需要分 stage 训练。它需要一个更健康的 attributable tokenizer objective。**

当前 run 已经证明 anchors 和 token decorrelation 可以打破“全 token 一样”的 collapse，但也证明 sharp attribution 本身会导致 token usage collapse。下一版的核心是 balanced attribution：每个 token 都要有足够面积，但不能支配全图；assignment 要足够明确，但不能变成 tiny point token；token 表示要基于 area-normalized pooling，不能被面积大小偷偷支配。

只有当 token attribution 健康、global/spatial next 预测不坍塌、patch decoder 确实依赖 token content 时，patch-next loss 的下降才有意义，也才值得进入 planning cost sweep。
