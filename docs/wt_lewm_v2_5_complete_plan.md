# WT-LeWM v2.5：Attributable Predictive Tokens 完整方案与实验计划

## 0. 这版方案的核心结论

WT-LeWM v2.5 的目标不是继续把 v2.4 的 query token 当作自由 latent token 来训练，而是把这些 token 改造成 **Attributable Predictive Tokens**：每个 token 必须由 patch-level attribution 和 patch contribution 显式聚合得到；预测出来的下一帧 token 也必须能够通过同一套 attribution decoder 解码回下一帧 dense patch feature map。

但这版方案必须保留一个关键能力：**next global token prediction**。global token 仍然承担全局语义状态、任务进展和 planning geometry 的对齐作用。v2.5 不应该只预测一组 spatial tokens，也不应该只依赖 patch reconstruction 来间接形成全局状态。最终的 world state 是：

$$
Y_t = [g_t, z_t^1, z_t^2, \dots, z_t^K]
$$

其中 $g_t$ 是 global predictive token，$z_t^k$ 是第 $k$ 个 attributed spatial token。模型训练时必须预测：

$$
\hat{Y}_{t+1} = [\hat{g}_{t+1}, \hat{z}_{t+1}^1, \dots, \hat{z}_{t+1}^K]
$$

也就是说，v2.5 保留 LeWM 的全局 latent prediction 精神：

$$
\hat{g}_{t+1} \rightarrow g_{t+1}
$$

同时让局部 token 和 dense patch-map prediction 参与 world-model learning：

$$
\hat{z}_{t+1}^k \rightarrow z_{t+1}^k
$$

$$
D(\hat{g}_{t+1}, \hat{Z}_{t+1}) \rightarrow \hat{X}_{t+1}
$$

这版的设计原则是：**模型尽量简单，loss 尽量少，但不能牺牲三个核心约束：全局语义对齐、空间归因结构、下一帧 dense patch 解释能力。**

因此 v2.5 不再使用 Slot Attention，不再使用 adaptive gate，不再使用 Chamfer 作为主目标，不再把 decoder mask 当成事后 diagnostic。v2.5 的主干只有四个部分：

```text
RGB frames
  -> trainable visual encoder + PatchBasisAdaptor
  -> AttributablePredictiveTokenizer
       patch basis -> global token + K attributed spatial tokens
  -> action-conditioned predictor
       predicts next global token + next spatial tokens
  -> AttributionDecoder
       predicted tokens -> next patch feature map + attribution maps
```

总 loss 也压缩成四个概念块：

$$
L = L_{\text{token-next}} + \lambda_p L_{\text{patch-next}} + \lambda_{sig}L_{\text{SIGReg}} + \lambda_a L_{\text{attr-reg}}
$$

其中：

$$
L_{\text{token-next}} = L_{\text{global-next}} + \lambda_z L_{\text{spatial-next}}
$$

这就是 v2.5 的简化版本：**结构化预测目标 + patch-next 解释目标 + SIGReg 防坍塌 + 极弱 attribution regularization**。

---

## 1. 为什么要从 v2.4 改成 v2.5

v2.4 的优点是非常明确的：它已经放弃了不稳定的 Slot Attention / adaptive slot 机制，改成固定 index 的 query tokens。global token 和 query tokens 的分工也更清楚：global token 负责整体 latent state 和 planning，query tokens 负责局部信息，decoder 不再使用 global shortcut，而是只通过 query tokens 解码 dense patch feature。v2.4 还引入了 EMA adaptor target，降低了 patch target 的漂移。

但是 v2.4 仍然有一个根本问题：**query token 是自由生成的，不一定真的由某个空间结构或 patch contribution 组成。**

在 v2.4 中，`ConceptQueryTransformerAdaptor` 会通过 global token、concept query tokens 和 patch tokens 的 full self-attention 直接产出 query tokens。后面的 patch-to-query assignment 和 decoder attention mask 主要是 diagnostic。它们可以告诉我们“decoder 似乎在关注哪些 query”，但它们不是 query token 的定义条件。

这会造成一个隐患：

```text
query token 可以被 predictor 预测；
query token 可以被 decoder 使用；
但 query token 不一定是某个空间区域、物体或 patch contribution 的聚合。
```

这和我们想要的 world-token 表征还有距离。我们真正希望 token 是可归因的：如果第 $k$ 个 token 出错，我们能知道它来自哪些 patches；如果下一帧 patch-map 预测错，我们能知道是哪个 token 的 attribution 或 contribution 出错。

v2.5 的核心修改就是把空间归因从 diagnostic 变成 state 定义本身：

$$
z_t^k = \operatorname{Norm}\left(\sum_{n=1}^{N} A_{t,k,n} \cdot V_k(x_{t,n})\right)
$$

其中 $A_{t,k,n}$ 是第 $k$ 个 token 对第 $n$ 个 patch 的 attribution，$V_k(x_{t,n})$ 是 patch 对第 $k$ 个 token 的 contribution。这样第 $k$ 个 token 不再是自由 query output，而是明确由 patch attribution 和 contribution 构成。

---

## 2. 哪些设计要保留，哪些要删除

v2.5 保留 v2.4 中已经证明有价值的干净结构，但删除会增加不必要复杂度的设计。

保留的设计包括：

```text
1. 保留 fixed-index tokens，而不是 unordered slots。
2. 保留 action-conditioned predictor。
3. 保留 next global token prediction。
4. 保留 next spatial token prediction。
5. 保留 EMA patch target，用于稳定 patch feature target。
6. 保留 current / teacher-forced / predicted 三条 reconstruction 诊断路径，但不都作为长期主 loss。
7. 保留 decoder anti-shortcut 测试。
8. 保留 SIGReg 作为稳定 latent distribution 的核心正则。
```

删除或默认关闭的设计包括：

```text
1. 不使用 Slot Attention。
2. 不使用 adaptive active gate 作为主路径。
3. 不使用 gate_next_loss。
4. 不使用 slot_chamfer_loss 作为主 loss 或主 planning cost。
5. 不使用强 uniform balance。
6. 不在 attributable token 生成后再过自由 token self-attention。
7. 不默认打开 contribution-level loss。
8. 不默认打开 mask alignment loss。
9. 不默认使用 delta_patch_loss 作为单独 loss；变化区域通过 patch-next focal weight 表达。
```

删除这些东西不是因为它们没有道理，而是因为现在的目标是建立一个可诊断、可训练、不过度纠缠的 v2.5 主干。contribution loss、mask alignment、adaptive gates 以后可以作为 ablation 加回去，但它们不应该进入第一个正式版本。

---

## 3. 总体 pipeline

v2.5 的完整 pipeline 是：

```text
pixels x_t
  -> visual encoder E_theta
  -> raw cls token h_t^cls and raw patch tokens H_t
  -> PatchBasisAdaptor A_theta
       online patch basis X_t
       EMA target patch basis Xbar_t
  -> AttributablePredictiveTokenizer T_phi
       global token g_t
       attributed spatial tokens Z_t = {z_t^1 ... z_t^K}
       global attribution alpha_t
       spatial attribution A_t
  -> FactorizedPredictor P_psi(action)
       predicted next global token ghat_{t+1}
       predicted next spatial tokens Zhat_{t+1}
  -> AttributionDecoder D_rho
       predicted next attribution Bhat_{t+1}
       predicted next patch feature map Xhat_{t+1}
  -> structured prediction losses + SIGReg + diagnostics
```

这个 pipeline 的关键是：

```text
state token 来自 patch attribution；
predictor 预测下一帧 state token；
decoder 从预测 state token 解码下一帧 patch map；
planning 使用 global token + spatial token cost。
```

v2.5 的 state 不是纯 global，也不是无序 slots，而是：

$$
Y_t = [g_t, Z_t]
$$

其中：

$$
Z_t = [z_t^1, z_t^2, \dots, z_t^K]
$$

shape 保持和 v2.4 兼容：

```text
emb: (B, T, 1+K, D)
```

默认建议：

```text
K = 8
D = 192
N = 256
```

如果 $K=8$，则：

```text
emb: (B, T, 9, 192)
```

这样可以最大程度复用 v2.4 的 `FactorizedSlotPredictor`，只是语义上 `slot/query token` 现在变成了 `attributed spatial token`。

---

## 4. PatchBasisAdaptor：patch basis 是所有 token 的来源

输入图像经过视觉 encoder：

$$
(h_t^{cls}, H_t) = E_\theta(x_t)
$$

其中：

$$
H_t = \{h_{t,n}\}_{n=1}^{N}
$$

每个 patch token $h_{t,n}$ 进入 PatchBasisAdaptor：

$$
x_{t,n} = A_\theta(h_{t,n})
$$

得到 online patch basis：

$$
X_t = \{x_{t,n}\}_{n=1}^{N}, \quad x_{t,n} \in \mathbb{R}^{D}
$$

同时保留 EMA target adaptor：

$$
\bar{x}_{t,n} = A_{\bar{\theta}}(h_{t,n})
$$

$$
\bar{X}_t = \{\bar{x}_{t,n}\}_{n=1}^{N}
$$

EMA 更新：

$$
\bar{\theta} \leftarrow \tau \bar{\theta} + (1-\tau)\theta
$$

这里需要非常明确：EMA target 是为了稳定 patch reconstruction target，而不是为了提供外部 object teacher。v2.5 仍然是自监督 world-model learning；patch target 只是 slowly-moving target。

### 4.1 Adaptor 的表达力要求

PatchBasisAdaptor 不能只是 per-patch MLP。per-patch MLP 只能做通道映射，不能让 patch 之间交换上下文，也不能产生适合 attribution 的 patch feature。v2.5 推荐保留 v2.4 中较强的 transformer adaptor，但它的输出不再直接作为 query tokens，而只作为 patch basis。

推荐结构是：

```text
raw cls + raw patches
  -> non-causal transformer adaptor
  -> adapted patch basis X_t
  -> optional global context c_t
```

如果使用 concept query tokens 参与 adaptor，它们只能作为辅助上下文，不直接作为 final state。最终 state token 仍必须由 patch attribution pooling 得到。

### 4.2 维度契约

v2.5 不改变 world-model 维度。所有进入 predictor 和 decoder 的 token 都必须是 $D=192$：

$$
x_{t,n} \in \mathbb{R}^{192}
$$

$$
g_t \in \mathbb{R}^{192}
$$

$$
z_t^k \in \mathbb{R}^{192}
$$

如果视觉 encoder 的 hidden dim 是 $D_{enc}$，adaptor 必须完成：

$$
A_\theta: \mathbb{R}^{D_{enc}} \rightarrow \mathbb{R}^{192}
$$

代码中必须强制：

```python
assert embed_dim == 192
assert patch_basis_dim == embed_dim
assert global_dim == embed_dim
assert token_dim == embed_dim
```

---

## 5. AttributablePredictiveTokenizer

v2.5 的 tokenizer 不再是 Slot Attention。它是一个 attribution pooling 模块，负责把 patch basis 显式聚合成 global token 和 spatial tokens。

### 5.1 Global token 的 attribution pooling

global token 不应该是自由 CLS shortcut。它应该主要来自 patch-level attribution pooling：

$$
\ell^g_{t,n} = f_g(x_{t,n}, p_n)
$$

$$
\alpha^g_{t,n} = \frac{\exp(\ell^g_{t,n}/\tau_g)}{\sum_{j=1}^{N}\exp(\ell^g_{t,j}/\tau_g)}
$$

$$
g_t^{attr} = \operatorname{Norm}\left(\sum_{n=1}^{N}\alpha^g_{t,n}V_g(x_{t,n})\right)
$$

这里 $p_n$ 是 patch 坐标位置编码，$\alpha^g_{t,n}$ 是 global token 的 spatial attribution。global attribution 可以初始化得接近均匀，避免训练早期 global token 只关注运动小区域而失去全局语义。

如果发现 global-only planning 明显变差，可以允许一个很小的 CLS residual：

$$
g_t = g_t^{attr} + \lambda_{cls} \cdot W_{cls}h_t^{cls}
$$

默认：

```text
lambda_cls = 0.0
```

ablation：

```text
lambda_cls = 0.05
lambda_cls = 0.1
```

但是第一版 v2.5 不应该依赖 CLS shortcut。保留 next global token prediction 是为了全局语义对齐，不是为了回到原始 CLS-only LeWM。

### 5.2 Spatial tokens 的 attribution pooling

设定 $K$ 个固定 index 的 spatial token prototypes：

$$
q^1, q^2, \dots, q^K
$$

每个 prototype 表示一个固定的 attribution channel。它不需要人工指定语义，但同一个 index 必须保持稳定。对每个 patch 和每个 token 计算 logits：

$$
\ell_{t,k,n} = (q^k)^\top \phi(x_{t,n}, p_n)
$$

对每个 patch 在 token 维度做 softmax：

$$
A_{t,k,n} = \frac{\exp(\ell_{t,k,n}/\tau_z)}{\sum_{j=1}^{K}\exp(\ell_{t,j,n}/\tau_z)}
$$

这里 $A_{t,k,n}$ 表示 patch $n$ 被第 $k$ 个 spatial token 解释的程度。然后每个 token 由 patch contribution 聚合得到：

$$
z_t^k = \operatorname{Norm}\left(\sum_{n=1}^{N} A_{t,k,n}V_k(x_{t,n})\right)
$$

其中 $V_k$ 可以是共享 value projection 加上 token identity conditioning：

$$
V_k(x) = V(x, q^k)
$$

MVP 可以先使用共享 value projection：

$$
z_t^k = \operatorname{Norm}\left(\sum_{n=1}^{N} A_{t,k,n}V(x_{t,n})\right)
$$

这样更简单，也更稳。

### 5.3 不允许 token 后自由 mixing

attribution pooling 得到的 $z_t^k$ 有明确的空间分解。如果之后再做自由 token transformer：

$$
\tilde{z}_t^k = \operatorname{Transformer}(z_t^1, \dots, z_t^K)_k
$$

则 $\tilde{z}_t^k$ 不再有清晰 patch attribution。v2.5 因此规定：**encoder/tokenizer 输出的 state token 不再经过自由 self-attention mixing**。

Predictor 内部可以进行 token mixing，因为 predictor 是 dynamics 模块；但 current state token 的定义必须保持 attributable。

---

## 6. Predictor：必须预测 next global token 和 next spatial tokens

v2.5 保留 v2.4 的 FactorizedPredictor 风格。输入是历史状态：

$$
Y_{t-H+1:t} = [g_{t-H+1:t}, Z_{t-H+1:t}]
$$

动作输入：

$$
a_{t-H+1:t}
$$

输出：

$$
\hat{Y}_{t+1} = [\hat{g}_{t+1}, \hat{z}_{t+1}^1, \dots, \hat{z}_{t+1}^K]
$$

这里 $\hat{g}_{t+1}$ 的 prediction 是必须保留的。原因有三点。

第一，它继承了 LeWM 的全局 latent prediction 目标，保证模型不仅关注局部 patch 重建，也学习整体任务状态和 planning-relevant global semantics。

第二，global token 是 CEM planning 的主 cost 来源。spatial tokens 还不稳定时，global-only cost 仍然应该可用。

第三，patch-next decoder loss 可能偏向局部细节；global-next loss 能防止模型为了重建 patch map 而失去整体 goal geometry。

因此主 token prediction loss 是：

$$
L_{\text{global-next}} = \|\hat{g}_{t+1} - \operatorname{sg}(g_{t+1})\|_2^2
$$

$$
L_{\text{spatial-next}} = \frac{1}{K}\sum_{k=1}^{K}\|\hat{z}_{t+1}^k - \operatorname{sg}(z_{t+1}^k)\|_2^2
$$

$$
L_{\text{token-next}} = L_{\text{global-next}} + \lambda_z L_{\text{spatial-next}}
$$

推荐初始权重：

```yaml
loss:
  global_next:
    weight: 1.0
  spatial_next:
    weight: 0.1
```

不要一开始让 spatial-next 权重太大。spatial tokens 的 attribution 还没稳定时，过高的 token-MSE 可能会固化错误分工。

---

## 7. AttributionDecoder

AttributionDecoder 的任务是从 tokens 解码 dense patch feature map，同时产生 predicted attribution maps。它必须用于 predicted next tokens，而不是只用于 current tokens。

输入：

$$
\hat{g}_{t+1}, \hat{Z}_{t+1}, p_n
$$

输出：

$$
\hat{B}_{t+1,k,n}
$$

$$
\hat{C}_{t+1,k,n}
$$

$$
\hat{x}_{t+1,n}
$$

其中 $\hat{B}_{t+1,k,n}$ 是 predicted decoder attribution，$\hat{C}_{t+1,k,n}$ 是 predicted token-specific contribution。

### 7.1 Decoder mask

对每个 patch 和每个 token，decoder 计算 mask logits：

$$
b_{t,k,n} = D_{mask}(\hat{g}_{t+1}, \hat{z}_{t+1}^k, q^k, p_n)
$$

对 token 维度归一化：

$$
\hat{B}_{t+1,k,n} = \frac{\exp(b_{t,k,n}/\tau_d)}{\sum_{j=1}^{K}\exp(b_{t,j,n}/\tau_d)}
$$

### 7.2 Position-conditioned contribution proposal

不要让每个 token 在所有 patch 上只输出同一个 vector。那样表达力太弱。每个 token 的 contribution 应该依赖 patch 位置：

$$
\hat{U}_{t+1,k,n} = U_\rho(\hat{z}_{t+1}^k, q^k, p_n, \hat{g}_{t+1})
$$

然后：

$$
\hat{C}_{t+1,k,n} = \hat{B}_{t+1,k,n}\hat{U}_{t+1,k,n}
$$

最终 patch reconstruction：

$$
\hat{x}_{t+1,n} = \sum_{k=1}^{K}\hat{C}_{t+1,k,n}
$$

### 7.3 限制 decoder 复杂度

Decoder 不能太强，否则它可能绕过 token structure，只靠 position 和 global context 生成 patch map。因此建议：

```text
1. decoder 不使用 raw patch features 作为输入；
2. decoder 不使用 full global shortcut；
3. global token 只作为小尺度 bias；
4. patch position 必须存在，但要做 anti-shortcut 测试；
5. decoder depth 控制在 1 层 cross-attention + 小 MLP，或 2 层 MLP；
6. 不使用每个 patch 一个自由 learned query 作为强模板。
```

---

## 8. 损失函数：保留核心，删除大杂烩

v2.5 的训练目标必须比 v2.4/v2.3 更简洁。正式主 loss 为：

$$
L = L_{\text{token-next}} + \lambda_p L_{\text{patch-next}} + \lambda_{sig}L_{\text{SIGReg}} + \lambda_a L_{\text{attr-reg}}
$$

其中：

$$
L_{\text{token-next}} = L_{\text{global-next}} + \lambda_z L_{\text{spatial-next}}
$$

默认不把 current reconstruction、teacher-forced reconstruction、contribution loss、mask alignment、delta loss 放进主训练。它们先作为 diagnostic 或 warmup 工具。

### 8.1 Patch-next focal loss

目标 patch map 使用 EMA patch target：

$$
\bar{X}_{t+1} = A_{\bar{\theta}}(H_{t+1})
$$

predicted patch map：

$$
\hat{X}_{t+1} = D(\hat{g}_{t+1}, \hat{Z}_{t+1})
$$

每个 patch 的基础误差用 SmoothL1 + cosine：

$$
\rho_i = \operatorname{SmoothL1}(\hat{x}_{t+1,i}, \operatorname{sg}(\bar{x}_{t+1,i}))
$$

$$
\kappa_i = 1 - \cos(\hat{x}_{t+1,i}, \operatorname{sg}(\bar{x}_{t+1,i}))
$$

$$
d_i = \rho_i + \lambda_{cos}\kappa_i
$$

focal weight 使用 additive 形式，而不是 multiplicative 形式。之前 multiplicative weight 容易整体 saturate 或退化成常数图。定义：

$$
w_i = 1 + \alpha_{chg}\tilde{d}^{chg}_i + \alpha_{hard}\tilde{d}^{hard}_i + \alpha_{rarity}\tilde{d}^{rarity}_i
$$

其中：

$$
\tilde{d}^{chg}_i = \frac{\|\bar{x}_{t+1,i} - \bar{x}_{t,i}\|_2^2}{\frac{1}{N}\sum_j \|\bar{x}_{t+1,j} - \bar{x}_{t,j}\|_2^2 + \epsilon}
$$

$$
\tilde{d}^{hard}_i = \frac{\operatorname{sg}(\|\hat{x}_{t+1,i} - \bar{x}_{t+1,i}\|_2^2)}{\frac{1}{N}\sum_j \operatorname{sg}(\|\hat{x}_{t+1,j} - \bar{x}_{t+1,j}\|_2^2) + \epsilon}
$$

$$
\tilde{d}^{rarity}_i = \frac{\|\bar{x}_{t+1,i} - \bar{x}_{t+1}^{mean}\|_2^2}{\frac{1}{N}\sum_j \|\bar{x}_{t+1,j} - \bar{x}_{t+1}^{mean}\|_2^2 + \epsilon}
$$

并裁剪：

$$
w_i \leftarrow \operatorname{clip}(w_i, 1, w_{max})
$$

最终：

$$
L_{\text{patch-next}} = \frac{\sum_i w_i d_i}{\sum_i w_i + \epsilon}
$$

推荐初始配置：

```yaml
patch_focal:
  mode: additive
  alpha_chg: 2.0
  alpha_hard: 0.5
  alpha_rarity: 0.5
  w_max: 5.0
  cosine_weight: 0.5
```

### 8.2 SIGReg

SIGReg 是 v2.5 的核心稳定项。它作用在 global token 和 attributed spatial tokens 上。

$$
L_{\text{SIGReg}} = w_g L_{sig-g} + w_z L_{sig-z} + w_p L_{sig-patch}
$$

其中：

$$
L_{sig-g} = \operatorname{SIGReg}(g_{1:T})
$$

$$
L_{sig-z} = \operatorname{SIGReg}(\operatorname{reshape}(Z_{1:T}))
$$

patch SIGReg 只作为弱防坍塌项：

$$
L_{sig-patch} = \operatorname{SIGReg}(\bar{X}_{1:T})
$$

以及可选 patch stat loss：

$$
L_{stat} = \|\mu(\hat{X}_{t+1}) - \mu(\bar{X}_{t+1})\|_2^2 + \|\sigma(\hat{X}_{t+1}) - \sigma(\bar{X}_{t+1})\|_2^2
$$

默认：

```yaml
sigreg:
  global_weight: 0.09
  spatial_weight: 0.005
  patch_target_weight: 0.001
  patch_recon_weight: 0.0001
  patch_stat_weight: 0.01
```

这里 `patch_recon_weight` 很小。重建 patch feature 需要防坍塌，但不能让 decoder 输出被 SIGReg 主导。decoder 输出主要应该由 patch-next loss 对齐。

### 8.3 Attribution regularization

Attribution regularization 只做很弱约束，避免 attribution 完全坍塌。不要强制均匀分布。

定义 token area：

$$
\pi_{t,k} = \frac{1}{N}\sum_n A_{t,k,n}
$$

使用 area floor / ceiling：

$$
L_{area} = \sum_k \max(0, \pi_{min} - \pi_{t,k})^2 + \max(0, \pi_{t,k} - \pi_{max})^2
$$

使用 patch-level entropy 控制 assignment 不要太软：

$$
L_{sharp} = \frac{1}{N}\sum_n H(A_{t,:,n})
$$

最终：

$$
L_{attr-reg} = w_{area}L_{area} + w_{sharp}L_{sharp}
$$

默认权重非常小：

```yaml
attr_reg:
  area_weight: 0.001
  sharp_weight: 0.001
  pi_min: 0.02
  pi_max: 0.6
```

不要使用强 balance：

$$
\sum_k(\pi_k - 1/K)^2
$$

因为真实对象面积不均匀，强均匀会把大物体切碎或让小物体吃背景。

---

## 9. 默认关闭但要记录的 loss / metric

以下内容默认不反传，但必须记录，用于诊断。

### 9.1 Current reconstruction

$$
L_{cur} = d(D(g_t, Z_t), \bar{X}_t)
$$

它只用于判断 attribution tokenizer + decoder 是否能解释当前 patch basis。如果 current reconstruction 很差，则 predicted next reconstruction 差不能归咎于 predictor。

### 9.2 Teacher-forced next reconstruction

$$
L_{tf} = d(D(g_{t+1}, Z_{t+1}), \bar{X}_{t+1})
$$

如果 teacher-forced next reconstruction 很差，说明 decoder 或 token decomposition 本身不行。

### 9.3 Contribution loss

贡献监督：

$$
L_{contrib} = d(\hat{C}_{t+1,k,n}, C_{t+1,k,n})
$$

它很有吸引力，但 target contribution 是模型自己生成的，不是真实标签。早期 attribution 不稳定时，贡献监督会固化错误。因此默认记录，不反传。等 attribution maps 稳定后再开小权重。

### 9.4 Mask alignment

$$
L_{mask-align} = \operatorname{CE}(\operatorname{sg}(A_{t+1,:,n}), \hat{B}_{t+1,:,n})
$$

它也默认关闭。原因同上：早期 target attribution 可能是错的。

### 9.5 Delta patch loss

$$
L_{delta} = d(\widehat{\Delta X}_{t+1}, \bar{X}_{t+1} - \bar{X}_t)
$$

默认不单独开，因为变化区域已经进入 patch-next focal weight。如果发现模型仍然忽略变化区域，再打开 delta loss。

---

## 10. 训练阶段设计

v2.5 不应该一开始就直接完整训练所有目标。为了减少无关复杂性，但又保证诊断清楚，训练分成三个阶段。

### 10.1 Phase A：Attribution decoder sanity

目标是确认 attributable token 结构和 decoder 能解释当前/teacher-forced patch target。

训练 500 到 2000 steps，只开：

$$
L = L_{cur} + L_{tf} + \lambda_{sig}L_{SIGReg} + \lambda_aL_{attr-reg}
$$

不训练 predictor 或者 predictor loss 设为 0。

这一阶段不是最终模型，只是 sanity check。如果这一步失败，说明 patch attribution / decoder 本身不通，不能进入下一阶段。

成功标准：

```text
1. current recon PCA 不再是随机噪声。
2. teacher-forced next recon PCA 接近 target next PCA。
3. zero-token / shuffle-token 后 recon error 明显上升。
4. attribution argmax 不应全图只用一个 token。
5. area_min 不接近 0，area_max 不接近 1。
6. patch target / recon feature variance 不坍塌。
```

如果 Phase A 失败，优先检查：

```text
1. patch basis 是否健康；
2. decoder 是否太弱；
3. attribution temperature 是否太高或太低；
4. focal weight 是否饱和或恒定；
5. SIGReg / patch_stat 是否过弱。
```

### 10.2 Phase B：One-step predictive training

主训练阶段。打开：

$$
L_{global-next}
$$

$$
L_{spatial-next}
$$

$$
L_{patch-next}
$$

$$
L_{SIGReg}
$$

$$
L_{attr-reg}
$$

关闭：

```text
contribution loss
mask alignment
delta loss
gate loss
Chamfer loss
```

推荐权重：

```yaml
loss:
  global_next:
    weight: 1.0
  spatial_next:
    weight: 0.1
  patch_next:
    weight: 0.2
  sigreg:
    global_weight: 0.09
    spatial_weight: 0.005
    patch_target_weight: 0.001
    patch_recon_weight: 0.0001
    patch_stat_weight: 0.01
  attr_reg:
    area_weight: 0.001
    sharp_weight: 0.001
```

训练中必须观察 global-next 是否保持主导稳定。不能让 patch-next 把模型完全拉向局部重建而破坏 global semantic alignment。

### 10.3 Phase C：Optional attribution consistency fine-tuning

只有当 Phase B 的 attribution maps 稳定、patch-next 预测不再是噪声，才进入 Phase C。

可以小权重打开：

$$
L_{contrib}
$$

或：

$$
L_{mask-align}
$$

但两者不要同时大权重打开。推荐：

```yaml
contrib_next:
  weight: 0.02
mask_align:
  weight: 0.01
```

Phase C 的目标不是提升训练 loss，而是让 predicted decoder masks 更接近 target attribution，提升可解释性和 planning cost 的稳定性。

---

## 11. 实现修改计划

### 11.1 新增 `AttributablePredictiveTokenizer`

接口：

```python
class AttributablePredictiveTokenizer(nn.Module):
    def forward(self, patches, raw_cls=None):
        """
        patches: (B, T, N, D)
        raw_cls: optional (B, T, D_cls)

        returns:
          global_token: (B, T, D)
          spatial_tokens: (B, T, K, D)
          global_attr: (B, T, N)
          spatial_attr: (B, T, K, N)
          contributions: optional (B, T, K, N, D)
        """
```

关键实现：

```text
1. global logits over patches -> alpha_g
2. spatial logits over K tokens for each patch -> A
3. value projection V(x)
4. global token = weighted sum over patches
5. spatial token k = weighted sum over patches using A_k
6. output emb = concat(global, spatial_tokens)
```

### 11.2 修改 `JointAdaptiveWTJEPA.encode()` 或新增 `AttributableWTJEPA.encode()`

v2.5 建议新增模型类，避免继续在 `JointAdaptiveWTJEPA` 里堆 if-else。

新 encode：

```python
output = encoder(pixels_flat)
raw_cls = output.last_hidden_state[:, 0]
raw_patches = output.last_hidden_state[:, 1:]

patches_online, patches_target = patch_basis_adaptor(raw_cls, raw_patches)

global_token, spatial_tokens, global_attr, spatial_attr = tokenizer(patches_online, raw_cls)

emb = torch.cat([global_token[:, :, None], spatial_tokens], dim=2)
```

必须返回：

```text
emb
global_emb
spatial_emb
patch_features
patch_target_features
global_attr
spatial_attr
assignment  # alias for spatial_attr.transpose if needed
```

### 11.3 新增 `AttributionDecoder`

接口：

```python
class AttributionDecoder(nn.Module):
    def forward(self, global_token, spatial_tokens):
        """
        global_token: (B, T, D)
        spatial_tokens: (B, T, K, D)

        returns:
          recon: (B, T, N, D)
          masks: (B, T, N, K)
          contrib: optional (B, T, K, N, D)
        """
```

MVP 实现：

```text
1. patch position embedding p_n
2. for each token k and patch n, compute mask logit b_k,n
3. compute contribution proposal U(z_k, p_n, small_global_bias)
4. recon patch = sum_k softmax(mask)_k,n * U_k,n
```

### 11.4 修改 predictor 输入不变

`FactorizedSlotPredictor` 可以继续使用：

```text
input: emb = (B, T, 1+K, D)
output: pred_emb = (B, T-1, 1+K, D)
```

但术语上要改：

```text
slot_emb -> spatial_emb
slot_next_loss -> spatial_next_loss
slot_recon_masks -> attribution_decoder_masks
```

如果代码暂时沿用旧名称，日志里要明确说明。

### 11.5 修改 loss 函数

新增 v2.5 forward：

```python
def attributable_wtlejepa_v25_forward(self, batch, stage, cfg):
    output = self.model.encode(batch)
    emb = output["emb"]
    act_emb = output["act_emb"]

    pred_emb = self.model.predict(ctx_emb, ctx_act)

    global_next_loss = mse(pred_global, target_global)
    spatial_next_loss = mse(pred_spatial, target_spatial)

    pred_recon, pred_masks = self.model.decode_tokens(pred_emb)
    patch_next_loss = additive_focal_feature_loss(pred_recon, target_next_patch)

    sigreg losses
    attr_reg losses

    loss = token_next + patch_next + sigreg + attr_reg
```

---

## 12. 必须记录的指标

v2.5 的日志必须能回答五个问题：

```text
1. global token 是否学到了稳定 next semantic prediction？
2. spatial tokens 是否可预测？
3. predicted tokens 是否能解释 next patch map？
4. attribution 是否坍塌、过软、过碎、过度依赖位置？
5. planning cost 是否真的变好，而不是只让 reconstruction 好看？
```

### 12.1 Loss 指标

必须记录未加权和加权两版：

```text
global_next_loss
spatial_next_loss
token_next_loss
patch_next_loss
patch_next_smoothl1_metric
patch_next_cosine_metric
sig_global_loss
sig_spatial_loss
sig_patch_target_loss
sig_patch_recon_loss
patch_stat_loss
attr_area_loss
attr_sharp_loss
loss_total
```

如果 current/tf/contrib/mask-align 只作为 metric，也要记录：

```text
patch_current_loss_metric
patch_tf_next_loss_metric
contrib_next_loss_metric
mask_align_loss_metric
delta_patch_loss_metric
```

### 12.2 Global token health

记录：

```text
global_norm_mean
global_norm_std
global_variance_per_dim
global_next_mse
global_next_cosine
global_SIGReg
global_attr_entropy
global_attr_pmax
global_attr_center_x/y
global_attr_changed_patch_mass
```

其中 changed patch mass：

$$
M_g^{chg} = \sum_n \alpha^g_{t,n} \cdot \mathbf{1}[\Delta_n > q_{90}(\Delta)]
$$

它说明 global token 是否过度关注变化区域，还是保持整体语义。

### 12.3 Spatial token health

对每个 token $k$ 记录：

```text
spatial_token_k_norm
spatial_token_k_area
spatial_token_k_entropy
spatial_token_k_pmax
spatial_token_k_center_x/y
spatial_token_k_changed_patch_mass
spatial_token_k_next_mse
spatial_token_k_next_cosine
```

整体记录：

```text
spatial_area_min
spatial_area_max
spatial_area_std
spatial_dead_token_rate
spatial_entropy_mean
spatial_pmax_mean
spatial_center_motion_mean
spatial_same_hungarian_ratio
spatial_switch_rate
spatial_token_cosine_offdiag_mean
spatial_token_cosine_offdiag_max
```

same-Hungarian ratio 定义为：

$$
R_{id} = \frac{D_{same-index}}{D_{Hungarian}+\epsilon}
$$

如果 $R_{id}$ 接近 1，说明 same-index token 与最优匹配接近，token index 稳定。如果 $R_{id}$ 很大，说明 token 仍然在交换或重复。

### 12.4 Patch feature health

必须记录：

```text
online_patch_norm_mean/std
ema_patch_norm_mean/std
pred_patch_norm_mean/std
online_patch_variance_per_dim
ema_patch_variance_per_dim
pred_patch_variance_per_dim
online_to_ema_patch_mse
online_to_ema_patch_cosine
pred_to_target_patch_cosine
patch_cosine_offdiag_mean
patch_near_constant_metric
```

如果 target patch feature 坍塌，decoder 再好也没有意义。若 pred patch feature 坍塌，patch-next loss 可能只是拟合平均值。

### 12.5 Focal weight 指标

必须拆开记录，不要只记录 final weight mean：

```text
focal_change_weight_mean/p90/p99/max
focal_hard_weight_mean/p90/p99/max
focal_rarity_weight_mean/p90/p99/max
focal_final_weight_mean/p90/p99/max
focal_clip_fraction
focal_weight_changed_patch_contrast
```

`focal_clip_fraction` 很重要。如果大量 patch 被 clip 到 $w_{max}$，focal weight 会退化成常数图。

### 12.6 Decoder anti-shortcut 指标

记录：

```text
normal_recon_loss
zero_token_recon_loss
shuffle_token_recon_loss
pos_only_recon_loss
zero_token_delta = zero_token_loss - normal_loss
shuffle_token_delta = shuffle_loss - normal_loss
pos_only_delta = pos_only_loss - normal_loss
```

判断标准：

```text
zero_token_delta > 0
shuffle_token_delta > 0
pos_only_delta > 0
```

如果这些 delta 接近 0，说明 decoder 不真正使用 token content。

### 12.7 Planning diagnostics

记录：

```text
global_cost
spatial_cost
combined_cost
success_rate
paired_gain_vs_global_only
paired_loss_vs_global_only
cost_task_spearman_global
cost_task_spearman_spatial
cost_task_spearman_combined
CEM_best_cost
CEM_selected_global_cost
CEM_selected_spatial_cost
```

planning cost sweep：

```text
lambda_spatial = 0, 0.003, 0.01, 0.03, 0.1
```

如果 spatial cost 和真实 task distance 无正相关，不能把它放进主 CEM cost。

---

## 13. 必须做的可视化

### 13.1 Prediction panel

每个固定验证样本保存一张 2 到 3 行的大图：

```text
row 1:
current RGB
next RGB
goal RGB
target next patch PCA
pred next patch PCA
next patch error

row 2:
target delta norm
focal change weight
focal hard weight
focal rarity weight
final focal weight
pred attribution argmax

row 3:
current recon PCA
teacher-forced next recon PCA
predicted next recon PCA
zero-token recon PCA
shuffle-token recon PCA
pos-only recon PCA
```

目标是快速判断：

```text
1. target patch 是否健康；
2. pred patch 是否随机噪声；
3. focal weight 是否真的聚焦变化区域；
4. decoder 是否使用 tokens。
```

### 13.2 Attribution panel

对每个 token $k$，显示：

```text
token k current attribution A_t,k
token k next target attribution A_t+1,k
token k predicted decoder attribution Bhat_t+1,k
token k contribution norm current
token k contribution error predicted next
token k center trajectory over time
```

这张图是 v2.5 最关键的可视化。它告诉我们每个 token 是不是形成稳定空间职责。

### 13.3 Global attribution panel

显示：

```text
global attribution alpha_t
global attribution alpha_t+1
global attribution entropy over time
global attribution changed-patch mass
```

global attribution 不一定要像 object mask。它应该覆盖足够全局状态，但也可以适度关注任务相关区域。如果 global attribution 长期只看背景或只看单个小点，都需要警惕。

### 13.4 Token identity panel

显示：

```text
per-token center trajectories
token-token cosine matrix
token area over time
same-index vs Hungarian matching heatmap
spatial switch rate examples
```

如果某些 token 长期高度相似或频繁交换，说明 fixed-index attribution channels 还没有学好。

### 13.5 Planning panel

对 CEM 选中的 action sequence：

```text
current RGB
goal RGB
executed rollout video frames
predicted global cost curve
predicted spatial cost curve
combined cost curve
per-token final goal distance
per-token attribution at start / goal / predicted final
```

目标是判断 spatial token cost 到底是否解释了 planning success / failure。

---

## 14. 实验计划

### 14.1 实验 0：Shape 和数值 smoke test

在 1 个 batch 上检查：

```text
patch basis shape: (B,T,N,D)
global token shape: (B,T,D)
spatial token shape: (B,T,K,D)
emb shape: (B,T,1+K,D)
global attr shape: (B,T,N)
spatial attr shape: (B,T,K,N)
pred emb shape: (B,T-1,1+K,D)
decoded patch shape: (B,T-1,N,D)
```

同时检查：

```text
all tensors finite
attribution sums correct
softmax over patches for global sums to 1
softmax over tokens for spatial per patch sums to 1
loss finite
gradients flow to encoder/adaptor/tokenizer/predictor/decoder
```

如果这一步有任何 NaN 或 shape mismatch，不进入训练。

### 14.2 实验 1：Phase A attribution decoder sanity

目的：验证 attribution pooling + decoder 能不能解释当前 patch feature。

训练：

```text
steps: 500-2000
loss: current recon + tf next recon + SIGReg + weak attr-reg
predictor loss: off
```

成功标准：

```text
current recon PCA 不随机；
tf next recon PCA 不随机；
zero-token/shuffle-token/pos-only error 明显高于 normal；
spatial attribution 不全部坍塌到一个 token；
patch target/recon variance 健康。
```

失败时不要继续做 predictor 训练。先修 decoder、attribution temperature 或 patch basis。

### 14.3 实验 2：Phase B predictive token training

目的：验证 next global token、next spatial tokens、next patch map 能同时学。

训练主 loss：

$$
L = L_{global-next} + 0.1L_{spatial-next} + 0.2L_{patch-next} + L_{SIGReg} + L_{attr-reg}
$$

记录所有 token、patch、attribution、decoder anti-shortcut 指标。

成功标准：

```text
global_next_loss 下降并稳定；
spatial_next_loss 下降；
patch_next PCA 不再是彩色随机噪声；
focal weight 在变化区域更亮；
attr maps 不全图均匀、不完全坍塌；
same_hungarian_ratio 接近 1；
zero/shuffle/pos-only delta 为正；
patch feature health 不坍塌。
```

### 14.4 实验 3：Planning cost calibration

先不要直接相信 spatial cost。做 eval-time sweep：

```text
global_only
spatial_only
global + 0.003 spatial
global + 0.01 spatial
global + 0.03 spatial
global + 0.1 spatial
```

记录成功率和 paired gains/losses。

判断标准：

```text
spatial_only 不一定要强，但不能完全随机；
global + small spatial 应该带来净 gain；
losses 不能显著多于 gains；
combined cost 和真实 task distance 的 Spearman 相关性要高于 global_only。
```

如果 global+spatial 变差，说明 token attribution 虽然可能可视化好看，但 planning geometry 还不可靠。

### 14.5 实验 4：Ablation

必须做以下 ablation：

```text
A. v2.4 query baseline
B. v2.5 APT, K=4
C. v2.5 APT, K=8
D. v2.5 APT, K=12
E. v2.5 without patch-next loss
F. v2.5 without global-next loss
G. v2.5 without SIGReg spatial
H. v2.5 with multiplicative focal instead of additive focal
I. v2.5 with current/tf recon as main loss
J. v2.5 with mask-align fine-tuning
```

其中 F 非常重要。它检验你这次强调的 next global token prediction 是否必要。预期是：去掉 global-next 后 patch map 可能仍能学，但 planning semantic geometry 会变差。

---

## 15. 主要风险与应对

### 15.1 Attribution collapse

表现：

```text
一个 token 吃掉全图；
其他 token area 接近 0；
spatial entropy 极低但不合理；
或者所有 token attribution 接近均匀。
```

应对：

```text
降低 attribution temperature；
打开弱 area floor/ceiling；
增加 sharpness weight；
减少 K；
检查 patch basis 是否健康。
```

### 15.2 Decoder shortcut

表现：

```text
zero-token / shuffle-token / pos-only recon loss 和 normal recon loss 接近。
```

应对：

```text
降低 decoder global bias；
减少 position embedding 强度；
关闭 learned patch query；
提高 token dropout 测试；
减少 decoder depth。
```

### 15.3 Patch target 漂移

表现：

```text
online_to_ema_patch_mse 高；
online_to_ema_patch_cosine 低；
current recon 反复震荡。
```

应对：

```text
提高 EMA tau；
降低 adaptor lr；
短期 freeze encoder；
增加 patch_target SIGReg / patch_stat。
```

### 15.4 Global semantic alignment 下降

表现：

```text
global_next_loss 不降；
global_only planning 明显弱；
global attribution 只关注局部小区域。
```

应对：

```text
提高 global_next weight；
降低 patch_next weight；
让 global attribution 初始更接近均匀；
尝试小 CLS residual lambda_cls=0.05。
```

### 15.5 Spatial cost 不适合 planning

表现：

```text
global + spatial cost 低于 global_only；
spatial cost 和 task distance 低相关；
CEM exploit spatial cost。
```

应对：

```text
降低 spatial planning weight；
只用 global cost训练/eval；
增加 cost-task correlation 诊断；
不要把 spatial cost 作为主规划目标，直到相关性成立。
```

---

## 16. 推荐默认配置

```yaml
wm:
  type: wt_lewm_v2_5_attributable
  representation: attributable_predictive_tokens
  embed_dim: 192
  num_spatial_tokens: 8
  history_size: 3
  num_preds: 1

  patch_basis:
    ema_tau: 0.996
    adaptor_depth: 4
    adaptor_heads: 6
    adaptor_mlp_ratio: 4.0

  attribution:
    global_temperature: 1.0
    spatial_temperature: 1.0
    global_uniform_warmup: true
    lambda_cls: 0.0

  decoder:
    type: attribution_decoder
    include_global_bias: true
    global_bias_scale: 0.05
    position_strength: 1.0
    depth: 2

loss:
  global_next:
    weight: 1.0
  spatial_next:
    weight: 0.1
  patch_next:
    weight: 0.2

  sigreg:
    global_weight: 0.09
    spatial_weight: 0.005
    patch_target_weight: 0.001
    patch_recon_weight: 0.0001
    patch_stat_weight: 0.01

  attr_reg:
    area_weight: 0.001
    sharp_weight: 0.001
    pi_min: 0.02
    pi_max: 0.6

  patch_focal:
    mode: additive
    alpha_chg: 2.0
    alpha_hard: 0.5
    alpha_rarity: 0.5
    cosine_weight: 0.5
    w_max: 5.0

  disabled_main_losses:
    patch_current_weight: 0.0
    patch_tf_next_weight: 0.0
    delta_patch_weight: 0.0
    contribution_weight: 0.0
    mask_align_weight: 0.0
    chamfer_weight: 0.0
    gate_next_weight: 0.0
```

---

## 17. 最终判断标准

v2.5 是否成功，不应该只看 validation loss。它至少要同时满足下面五类标准。

第一，global semantic prediction 不能丢：

```text
global_next_loss 稳定下降；
global_only planning 不显著弱于 v2.4；
去掉 global_next 的 ablation 明显变差。
```

第二，attribution tokens 必须真实承担空间结构：

```text
每个 token 有非平凡 attribution；
没有单 token 吃掉全图；
per-token center trajectory 有规律；
zero/shuffle/pos-only decoder tests 显示 tokens 被使用。
```

第三，predicted next patch map 要学起来：

```text
pred next PCA 不再随机；
patch-next high-error 区域集中在真实变化/接触区域；
focal weight 可视化能聚焦 target delta 区域。
```

第四，latent distribution 不能 collapse：

```text
global/spatial/patch target/recon feature variance 正常；
SIGReg 不爆；
cosine offdiag 不接近 1。
```

第五，planning 不能被 spatial cost 破坏：

```text
global + small spatial cost 有净收益；
spatial cost 与 task distance 正相关；
CEM selected trajectories 不出现明显 cost exploitation。
```

如果前四项成立但第五项不成立，说明 v2.5 学到了可归因 predictive tokens，但还没有形成 planning-aligned cost。此时不要否定 representation 本身，应该继续校准 planning cost。

---

## 18. 一句话总结

WT-LeWM v2.5 的完整目标是：

> 用 patch attribution 定义 global token 和 spatial tokens，用 action-conditioned predictor 同时预测 next global token 和 next spatial tokens，再让 predicted tokens 解码下一帧 dense patch feature map；训练目标保持简洁，只保留 token prediction、patch-next prediction、SIGReg 和极弱 attribution regularization，同时用详细 diagnostics 判断 attribution、decoder、patch feature 和 planning cost 是否真的工作。

这版方案既保留了 LeWM 的 next global token prediction，用于全局语义和 planning 对齐；又避免 v2.4 中自由 query token 缺少空间归因的问题；同时也避免 v2.1/v2.2 中 Slot Attention、gate、Chamfer、mask alignment、contribution supervision 等复杂目标互相拉扯。
