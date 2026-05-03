# WT-LeWM v2.3：基于 EUPE ViT-T/16 的 Object-Centric Planning World Model 方案与实验计划

## 0. 核心结论

WT-LeWM v2.3 的核心改动是：**不再让模型从随机初始化 ViT 中艰难学习 patch feature**，而是使用一个轻量预训练视觉 backbone —— **EUPE ViT-T/16** —— 作为 dense feature 起点，然后通过 **表达力更强的 Concept-Query Transformer Adaptor**、concept-consistent slots、world-model predictor、patch-map decoder 和 planning cost 联合学习，让 object-centric representation 直接服务于 planning。

这版模型不是把 EUPE 当作一个 frozen teacher 去做简单模仿，也不是把 object-centric learning 和 world-model learning 拆开。EUPE 的作用是提供一个更好的 dense visual prior。真正被优化的状态仍然是：

$$
Y_t = [g_t, s_t^1, s_t^2, \dots, s_t^{K_o}, r_t^1, \dots, r_t^{K_r}]
$$

其中 $g_t$ 是 global planning token，$s_t^k$ 是 concept-consistent object slot，$r_t^j$ 是 register/background slot。模型通过 action-conditioned predictor 预测下一帧的 global token 和 slots，再用 decoder 从预测出的 $[\hat{g}_{t+1}, \hat{S}_{t+1}]$ 解码下一帧 patch feature map。训练目标会同时约束 global prediction、slot prediction、dense patch-map prediction、SIGReg anti-collapse 和 adaptive slot budget。

v2.3 的目标不是单纯让 slot mask 看起来更好，而是验证：

> **更好的预训练 dense visual prior + 联合 object-centric world-model learning，是否能学出更稳定、更可预测、更适合 planning 的 global+slot 表征。**

---

## 1. 为什么需要 v2.3

此前 v2.1 / v2.2 的核心困难是 patch feature 本身学不好。模型从随机初始化 ViT 开始，同时要学习：

```text
视觉 patch feature
object-centric slot binding
slot identity consistency
global latent prediction
slot dynamics
patch-map decoding
planning geometry
```

这件事情太难。只要最前面的 patch feature 不稳定，后面的 slot attention 就会被拖垮：slot 看不到清楚的对象结构，decoder 只能重建一堆不稳定 feature，predictor 学到的状态也不适合 planning。

当前代码中，v2.1 / v2.2 分支仍然主要使用 `spt.backbone.utils.vit_hf(..., pretrained=False)` 构建视觉 encoder，然后从该 encoder 的 `last_hidden_state` 中取 CLS token 和 patch tokens，再接 `projector`、`patch_projector`、slot tokenizer、predictor 和 decoder。也就是说，dense patch feature 是从零开始和所有下游目标一起学习的。这个设计在理论上干净，但训练上非常困难。

v2.3 的改动是引入 EUPE ViT-T/16：

```text
image
  -> EUPE ViT-T/16 pretrained encoder
  -> class token + patch tokens
  -> Concept-Query Transformer Adaptor
  -> WT-LeWM patch feature P_t, global init c_t, and concept slot seeds Q_t
  -> concept-consistent slots
  -> global+slot world predictor
  -> patch-map decoder
  -> planning cost
```

EUPE ViT-T/16 是轻量模型，参数约 6M。它是 ViT 架构，patch size 为 16；在 $224 \times 224$ 输入下会产生 1 个 class token 和 $14 \times 14 = 196$ 个 patch tokens；在 $256 \times 256$ 输入下会产生 $16 \times 16 = 256$ 个 patch tokens。v2.3 主实验建议使用 $256 \times 256$，这样 patch 数与当前 LeWM / WT-LeWM 使用 $224$ 图像、patch size $14$ 时的 $16 \times 16 = 256$ patch grid 对齐。

---

## 2. v2.3 与 v2.2 的区别

v2.2 的重点是 concept-consistent slots。它尝试解决 slot index 不稳定的问题：相同 slot token 必须对应同一概念。v2.3 保留这个思想，但修正 v2.2 中更底层的问题：**patch feature 学习太难**。

v2.3 不改变以下原则：

1. slots 不是无序集合，而是 concept-consistent object files；
2. same-index slot loss 和 same-index planning cost 是默认目标；
3. Chamfer 只作为 diagnostic 或 ablation，不作为主损失；
4. final planning state 是 global token + active object slots；
5. global、slots、patch features 都需要 anti-collapse regularization；
6. decoder 要从 predicted global+slots 重建 next patch feature map，而不是只重建当前帧。

v2.3 改变的是视觉前端：

```text
v2.2:
  random ViT -> patch_projector -> slots

v2.3:
  EUPE ViT-T/16 -> adaptor -> slots
```

这意味着 slot tokenizer 不再从随机 feature 开始，而是从已经具有较强通用视觉和 dense perception 先验的 patch tokens 开始。这样 slot binding、patch-map decoder 和 world-model predictor 都会更容易训练。

---

## 3. EUPE 在 v2.3 中的角色

EUPE 不应该被理解成“最终 object teacher”。它只是一个视觉 backbone 和初始化先验。

错误用法是：

```text
slots -> reconstruct frozen EUPE patch features
```

这样会退化成“模仿 EUPE 的 patch feature”，object-centric learning 和 world-model learning 仍然分开。

正确用法是：

```text
EUPE patch tokens -> adaptor -> planning patch features P_t
P_t -> concept slots
[g_t, S_t] -> predictor -> [g_{t+1}, S_{t+1}]
[g_{t+1}, S_{t+1}] -> decoder -> next patch map P_{t+1}
```

也就是说，EUPE 给模型一个更好的 dense feature 起点，但 adaptor、slots、predictor、decoder 的训练仍然由 WT-LeWM 的 structured prediction loss、patch-next focal loss、SIGReg 和 planning diagnostics 共同塑造。

如果启用 LoRA，则 EUPE 的一小部分参数也会被 world-model loss 适配。但第一阶段建议冻结 EUPE backbone，只训练 adaptor 和 WT-LeWM 后端，以保证实验变量清楚。

---

## 4. 模型结构

### 4.1 EUPE wrapper

EUPE ViT-T/16 的 wrapper 需要输出和当前代码中 HuggingFace ViT 类似的对象：

```python
output.last_hidden_state: (B, 1 + N, D_e)
```

其中第 0 个 token 是 class token，后面 $N$ 个 token 是 patch tokens。

EUPE 原始 forward 可以通过 `forward_features()` 获取：

```python
outputs = eupe.forward_features(images)
cls_token = outputs["x_norm_clstoken"]
patch_tokens = outputs["x_norm_patchtokens"]
```

wrapper 伪代码：

```python
class EUPEViTWrapper(nn.Module):
    def __init__(self, eupe_model):
        super().__init__()
        self.eupe = eupe_model
        self.config = SimpleNamespace(hidden_size=eupe_hidden_dim)

    def forward(self, x, interpolate_pos_encoding=True):
        out = self.eupe.forward_features(x)
        cls = out["x_norm_clstoken"]
        patches = out["x_norm_patchtokens"]
        hidden = torch.cat([cls[:, None], patches], dim=1)
        return SimpleNamespace(last_hidden_state=hidden)
```

`interpolate_pos_encoding` 参数只是为了兼容现有 `JEPA.encode()` / `JointAdaptiveWTJEPA.encode()` 的调用，不一定被 EUPE 使用。

### 4.2 输入分辨率与 patch 数

v2.3 默认建议：

```text
img_size = 256
patch_size = 16
num_patches = 256
```

这样 patch grid 是：

$$
256 / 16 = 16
$$

$$
N = 16 \times 16 = 256
$$

如果显存或速度不够，可以用 $224$：

$$
224 / 16 = 14
$$

$$
N = 14 \times 14 = 196
$$

但 PushT 中 pusher、T-block、goal marker 和接触区域都比较小，$196$ patches 可能让小区域更难被 slots 捕捉。因此主实验建议使用 $256$。

### 4.3 图像 normalization

EUPE 使用 ImageNet normalization：

```text
mean = (0.485, 0.456, 0.406)
std  = (0.229, 0.224, 0.225)
```

因此 v2.3 不能直接沿用不匹配的 image preprocessing。需要在 `get_img_preprocessor()` 或 v2.3 专用 transform 中确保：

```text
uint8 image -> float [0,1] -> resize to img_size -> ImageNet normalize
```

如果 normalization 不匹配，EUPE patch features 会显著退化，后续 slot 和 decoder 诊断也会误导。

---

## 5. Adaptor 设计：Concept-Query Transformer Adaptor

### 5.1 为什么不能再用浅 MLP adaptor

EUPE patch tokens 不应该直接进入 slot tokenizer，但 adaptor 也不能只是逐 patch 的 MLP。逐 patch MLP 只能做通道映射：

$$
F_{t,i}^{\text{EUPE}} \rightarrow P_{t,i}
$$

它没有 patch-to-patch communication，也没有 global-to-patch communication，更没有 concept query 和 patch 之间的交互。因此它很难学会：哪些 patch 属于同一个物体、哪些 patch 是前景或背景、哪些区域是接触边界、哪些 patch 对 planning 有用。

v2.3 的 adaptor 应该改成 **Concept-Query Transformer Adaptor**。它的作用不是简单把 EUPE hidden dim 映射到 $192$，而是让 global token、concept query tokens 和 patch tokens 在同一个 non-causal transformer 里充分交互，形成更适合 object-centric slots 和 planning 的 dense feature field。

一个关键实现注意事项是：不能直接复用当前代码里默认 causal 的 `Transformer / Block` 来做图像 adaptor。图像 patch tokens 没有自回归顺序，adaptor 内部 self-attention 必须是 **non-causal attention**。否则 patch token 会按 raster order 被错误地限制可见上下文，造成不必要的信息不对称。

### 5.2 输入与输出

EUPE 输出：

$$
F_t^{\text{cls}}, F_t^{\text{patch}} = E_{\text{EUPE}}(x_t)
$$

其中：

$$
F_t^{\text{cls}} \in \mathbb{R}^{D_e}
$$

$$
F_t^{\text{patch}} \in \mathbb{R}^{N \times D_e}
$$

先做浅投影，把 EUPE 原始维度映射到 WT-LeWM world dimension：

$$
c_t^0 = A_g(F_t^{\text{cls}}) \in \mathbb{R}^{D}
$$

$$
P_t^0 = A_p(F_t^{\text{patch}}) \in \mathbb{R}^{N \times D}
$$

其中 v2.3 继续保持：

$$
D = 192
$$

然后引入 $K=K_o+K_r$ 个固定 concept query tokens：

$$
Q^0 = \{q^1, q^2, \dots, q^K\}, \quad q^k \in \mathbb{R}^{D}
$$

这些 query tokens 和后续 slot identity 是同一组 concept index 的前端表示。Adaptor 的输入序列是：

$$
X_t^0 = [c_t^0, q^1, \dots, q^K, P_t^{0,1}, \dots, P_t^{0,N}]
$$

送入 non-causal transformer adaptor：

$$
X_t = \text{TransformerAdaptor}(X_t^0)
$$

输出拆成三部分：

$$
g_t^{\text{init}} = X_t[0]
$$

$$
Q_t^{\text{concept}} = X_t[1:1+K]
$$

$$
P_t = X_t[1+K:]
$$

其中：

- $g_t^{\text{init}}$ 是 adaptor 产生的 global init token；
- $Q_t^{\text{concept}}$ 是 image-conditioned concept slot seeds；
- $P_t$ 是 adapted patch feature map，进入 slot tokenizer、decoder 和 patch-next loss。

### 5.3 为什么需要 concept query tokens

只做 `patches -> transformer -> patches` 仍然不够。我们要的是 fixed-index concept slots，而 concept query tokens 正好提供这种 index anchor。

每个 concept query $q^k$ 在所有样本中 index 固定。它通过 adaptor 的 self-attention 从 EUPE patch tokens 中读取当前图像内容，生成 image-conditioned seed：

$$
q_t^k = Q_t^{\text{concept},k}
$$

然后第 $k$ 个 slot 的初始值不再只是 learned static `slots_mu`，而是：

$$
s_{t,0}^k = q_t^k + \lambda_c c^k
$$

其中 $c^k$ 是第 $k$ 个 slot identity embedding。这样第 $k$ 个 slot 同时有：

1. 固定 concept identity；
2. 当前图像条件化的 concept seed；
3. 后续 temporal carry 带来的 object permanence。

如果保留 temporal carry，可以用：

$$
s_{t,0}^k = \beta_t^k s_{t-1}^k + (1-\beta_t^k)q_t^k + \lambda_c c^k
$$

其中 $\beta_t^k$ 可以先设成常数，例如 $0.5$，后续再改成 learned gate。这样 slot tokenizer 不再从随机或静态初始化开始，而是从 adaptor 给出的 concept-consistent seed 开始 refine。

### 5.4 Adaptor 的深度与表达力

这个 adaptor 不能太浅。2 层 transformer 只能作为 smoke test，不适合作为主实验。主模型建议：

```yaml
adaptor:
  type: concept_query_transformer
  dim: 192
  depth: 6
  heads: 6
  dim_head: 32
  mlp_ratio: 4
  dropout: 0.0
  emb_dropout: 0.0
  residual_scale_init: 0.1
  use_concept_queries: true
  num_concept_tokens: K_object + K_register
```

建议的深度设置：

```text
2 layers: 只用于 smoke test，验证 wiring 和显存
4 layers: 轻量 ablation
6 layers: 主实验默认
8 layers: 表达力上限 ablation
```

在 $D=192$、$N=256$、$K \leq 8$ 时，输入 token 数约为：

$$
1 + K + N \approx 265
$$

6 层、6 heads 的 adaptor 参数量大约只有几百万级别，和 EUPE ViT-T/16 的 6M 参数量相匹配，不会变成一个过大的新 backbone，但表达力明显强于 per-patch MLP。

### 5.5 Non-causal transformer block

Adaptor 内部必须使用 non-causal attention。建议单独实现 `NonCausalBlock`，不要依赖默认 causal 的 `Transformer`：

```python
class NonCausalBlock(nn.Module):
    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x), causal=False)
        x = x + self.mlp(self.norm2(x))
        return x
```

也可以直接用 `torch.nn.MultiheadAttention(batch_first=True)` 或自定义 SDPA，只要保证：

$$
\text{adaptor attention is non-causal}
$$

### 5.6 Residual adaptor，避免破坏 EUPE 先验

Adaptor 要有足够表达力，但也不能一开始把 EUPE 预训练特征完全打乱。因此建议 residual 形式：

$$
X_t = X_t^0 + \gamma \Delta X_t
$$

其中：

$$
\Delta X_t = T_\phi(X_t^0)
$$

$\gamma$ 是可学习 residual scale，初始为 $0.1$。如果训练非常不稳，可以改成 $0$；但如果 $\gamma=0$，要监控它是否长期不增长，否则 adaptor 实际没有参与学习。

推荐实现：

```python
self.res_scale = nn.Parameter(torch.tensor(0.1))
x_delta = self.transformer(tokens0)
tokens = tokens0 + self.res_scale.tanh() * x_delta
```

也可以在每个 transformer block 内使用 layer scale，初始化为 $10^{-2}$ 到 $10^{-1}$。

### 5.7 Adaptor 和 slot tokenizer 的接口

v2.3 的 `encode()` 不应再是：

```python
hidden = encoder(pixels).last_hidden_state
cls_emb = projector(hidden[:, 0])
patches = patch_projector(hidden[:, 1:])
slots = slot_tokenizer(patches)
```

而应改成：

```python
hidden = eupe_encoder(pixels).last_hidden_state
raw_cls = hidden[:, 0]
raw_patches = hidden[:, 1:]

global_init, patch_features, concept_seeds = adaptor(raw_cls, raw_patches)

slots, assignment, gate_prob, gate_hard, gate_logits = slot_tokenizer(
    patch_features,
    init_slots=concept_seeds,
)

global_emb = fuse_global(global_init, slots, gate)
```

也就是说，`projector` 和 `patch_projector` 不再是两个独立 MLP，而是合并成一个 joint transformer adaptor。Adaptor 同时输出 global init、adapted patch map 和 concept seed tokens。

### 5.8 Adaptor 维度契约

EUPE 原始 hidden dim 可以是 $D_e$，但进入 WT-LeWM 后所有 token 维度必须统一为原来的 world dimension：

$$
D_{\text{world}} = 192
$$

因此：

$$
A_g: \mathbb{R}^{D_e} \rightarrow \mathbb{R}^{192}
$$

$$
A_p: \mathbb{R}^{D_e} \rightarrow \mathbb{R}^{192}
$$

$$
T_\phi: \mathbb{R}^{(1+K+N) \times 192} \rightarrow \mathbb{R}^{(1+K+N) \times 192}
$$

最终：

$$
g_t^{\text{init}}, q_t^k, P_t^i, s_t^k, \hat{g}_{t+1}, \hat{s}_{t+1}^k, \hat{P}_{t+1}^i \in \mathbb{R}^{192}
$$

必须显式检查：

```python
assert slot_dim == embed_dim == 192
assert patch_features.size(-1) == embed_dim
assert concept_seeds.size(-1) == embed_dim
assert global_init.size(-1) == embed_dim
```

### 5.9 Adaptor health diagnostics

因为 adaptor 表达力变强，必须防止它出现三类失败：

1. adaptor 不学习，长期接近 identity；
2. adaptor 过强，破坏 EUPE prior；
3. concept queries collapse，所有 concept seeds 变成同一个向量。

必须记录：

```text
adaptor_res_scale
adaptor_output_norm_mean/std
patch_feature_variance_per_dim_mean/min
concept_seed_norm_mean/std
concept_seed_cosine_offdiag_mean/max
concept_seed_to_slot_cosine
raw_eupe_to_adapted_cosine
patch_feature_drift_from_initial
```

如果使用 LoRA，还要记录：

```text
lora_update_norm
lora_grad_norm
eupe_anchor_loss
```

Adaptor 的可视化需要包括：

```text
EUPE raw patch PCA map
adapted patch PCA map
concept query attention-to-patch heatmaps
concept seed cosine matrix
adaptor residual delta PCA map
patch feature drift heatmap
```

---

## 6. Concept-consistent slots

v2.3 继承 v2.2 的 concept-consistent slot 设计。

最大 object slots：

$$
K_o = 4 \text{ or } 6
$$

register slots：

$$
K_r = 1 \text{ or } 2
$$

每个 slot 有固定 identity embedding：

$$
c^k \in \mathbb{R}^{D}
$$

第 $k$ 个 object slot 的语义可以由模型自己学习，但相同 index 必须稳定。换句话说，我们接受：

```text
slot0 eventually learns pusher, slot1 eventually learns T-block
```

也接受：

```text
slot0 eventually learns T-block, slot1 eventually learns pusher
```

但不接受：

```text
slot0 in one frame = T-block, slot0 in another frame = background or pusher
```

### 6.1 Tokenizer

输入 patch features：

$$
P_t = A_p(F_t^{\text{patch}})
$$

tokenizer：

$$
S_t, R_t, A_t, m_t = Q_{\phi}(P_t, S_{t-1}, C)
$$

其中：

- $S_t = \{s_t^1, \dots, s_t^{K_o}\}$ 是 object slots；
- $R_t = \{r_t^1, \dots, r_t^{K_r}\}$ 是 register slots；
- $A_t \in \mathbb{R}^{N \times (K_o+K_r)}$ 是 patch-to-slot assignment；
- $m_t \in [0,1]^{K_o}$ 是 object active gates；
- $C = \{c^1, \dots, c^{K_o+K_r}\}$ 是 slot identity embeddings。

query 使用 slot content + identity：

$$
q_t^k = W_q \text{LN}(s_{t-1}^k + \lambda_c c^k)
$$

assignment：

$$
A_{t,i,k} = \text{softmax}_k\left(\frac{q_t^k \cdot W_k P_t^i}{\sqrt{D}} \cdot \alpha\right)
$$

gate 需要看 slot identity：

$$
m_t^k = \sigma(G(s_t^k, c^k, o_t^k, h_t^k))
$$

其中：

$$
o_t^k = \frac{1}{N}\sum_i A_{t,i,k}
$$

$$
h_t^k = -\frac{1}{N}\sum_i A_{t,i,k}\log(A_{t,i,k}+\epsilon)
$$

### 6.2 Gate 的实现注意事项

不要用 hard `clamp()` 截断 gate 概率，因为这会让边界区域梯度为 0。建议使用 affine sigmoid：

$$
m_t^k = m_{\min} + (1 - 2m_{\min})\sigma(\ell_t^k)
$$

如果使用 straight-through gate，建议先 soft warmup：

```text
phase 0: soft gate only
phase 1: soft gate + low-weight budget
phase 2: optional straight-through gate
```

inactive slot 的 update 要被真正阻断。也就是说，如果 $m_t^k$ 很低，slot $k$ 不应该在第二轮 refine 中被 patch update 改写。实现中需要：

$$
s_t^k \leftarrow m_t^k \cdot \text{Update}(s_t^k) + (1-m_t^k)\cdot s_{t-1}^k
$$

否则 gate 只是影响 assignment，却没有真正关闭 slot state。

---

## 7. Global token 与 slots 的融合

EUPE class token 经过 adaptor 得到 global init：

$$
c_t = A_g(F_t^{\text{cls}})
$$

object pool：

$$
\bar{s}_t = \frac{\sum_k m_t^k s_t^k}{\sum_k m_t^k + \epsilon}
$$

register pool：

$$
\bar{r}_t = \frac{1}{K_r}\sum_j r_t^j
$$

global token：

$$
g_t = c_t + F_{\omega}(c_t, \bar{s}_t, \bar{r}_t)
$$

这里的 $g_t$ 不是独立 CLS latent，而是被 slots 融合后的 planning token。这样 global prediction loss 会反向影响 slot representation，而 object-centric learning 和 world-model learning 不会被拆开。

为了避免 global token 完全 bypass slots，需要记录并控制：

```text
global_fusion_norm / cls_norm
object_pool_norm / global_norm
register_pool_norm / global_norm
```

如果 global fusion 长期很小，说明 global token 仍然主要依赖 EUPE CLS；如果 object_pool 对 global 没贡献，slots 可能不会真正服务于 planning。

---

## 8. Predictor

v2.3 的 predictor 预测完整 state：

$$
Y_t = [g_t, S_t, R_t]
$$

$$
\hat{Y}_{t+1} = P_{\psi}(Y_{\leq t}, a_{\leq t})
$$

其中：

$$
\hat{Y}_{t+1} = [\hat{g}_{t+1}, \hat{S}_{t+1}, \hat{R}_{t+1}]
$$

Predictor 要保留 slot identity。global token 有一个 global identity embedding $c^g$，object/register slots 使用 $c^k$。

推荐结构：Factorized predictor。

1. 同一帧内部做 token mixing，让 global、object slots 和 register slots 交换信息；
2. 沿时间维做 action-conditioned temporal prediction；
3. 输出下一步完整 token state；
4. gate head 从 predicted object slots 和 slot identity 中预测下一帧 gate。

同帧 token mixer 可以先沿用当前 mean-context MLP，但主实验建议增加一个 same-frame self-attention ablation，因为 PushT 中 pusher 和 T-block 的接触关系是 pairwise interaction，mean context 可能太弱。

---

## 9. Decoder

v2.3 的 decoder 是一个 slot-conditioned patch-map decoder。它不是 RGB decoder，也不是单纯当前帧重建器，而是要验证：**预测出来的 global+slots 是否能解释下一帧 dense patch feature map**。

decoder 输入：

$$
(g_t, S_t, R_t, m_t)
$$

对每个 patch $i$ 和 slot $k$：

$$
u_{t,i,k} = y_t^k + p_i + b(g_t) + \lambda_c c^k
$$

其中 $y_t^k$ 是某个 object 或 register slot，$p_i$ 是 patch position embedding，$b(g_t)$ 是 global bias。

decoder 输出：

$$
[F_{t,i,k}, \Delta F_{t,i,k}, \ell_{t,i,k}] = D_{\rho}(u_{t,i,k})
$$

active gate 进入 mask logits：

$$
\bar{\ell}_{t,i,k} = \ell_{t,i,k} + \log(m_t^k + \epsilon)
$$

register slots 的 gate 默认为 1。mask：

$$
M_{t,i,k} = \text{softmax}_k(\bar{\ell}_{t,i,k})
$$

absolute patch map：

$$
\hat{P}_{t,i} = \sum_k M_{t,i,k}F_{t,i,k}
$$

delta patch map：

$$
\widehat{\Delta P}_{t,i} = \sum_k M_{t,i,k}\Delta F_{t,i,k}
$$

对于 prediction，decoder 使用 predicted tokens：

$$
D(\hat{g}_{t+1}, \hat{S}_{t+1}, \hat{R}_{t+1}, \hat{m}_{t+1}) \rightarrow \hat{P}_{t+1}
$$

---

## 10. 损失函数

v2.3 要保持比 v2.1 更简洁，但比原始 LeWM 多一个 dense patch-map prediction，因为我们的 state 是 structured state。

总损失建议写成：

$$
L = L_{\text{structured-pred}} + \lambda_{\text{sig}}L_{\text{SIGReg}} + \lambda_{\text{budget}}L_{\text{budget}} + \lambda_{\text{anchor}}L_{\text{EUPE-anchor}}
$$

其中：

$$
L_{\text{structured-pred}} =
\lambda_g L_{\text{global-next}}
+ \lambda_s L_{\text{slot-next}}
+ \lambda_p L_{\text{patch-next-focal}}
$$

默认不要打开太多辅助 loss。以下默认关闭，仅记录为 metric：

```text
slot_chamfer_loss
gate_next_loss
patch_current_loss
delta_patch_loss
slot_dup_loss
sig_joint_loss
```

### 10.1 Global next loss

$$
L_{\text{global-next}} = \|\hat{g}_{t+1} - \text{sg}(g_{t+1})\|_2^2
$$

### 10.2 Slot next loss

因为 v2.3 使用 concept-consistent slots，默认是 same-index slot loss：

$$
L_{\text{slot-next}} =
\frac{
\sum_k m_{t+1}^k\|\hat{s}_{t+1}^k - \text{sg}(s_{t+1}^k)\|_2^2
}{
\sum_k m_{t+1}^k + \epsilon
}
$$

Chamfer 只作为 diagnostic：

$$
D_{\text{Chamfer}}(\hat{S}_{t+1}, S_{t+1})
$$

并记录 same-index / Hungarian ratio：

$$
R_{\text{id}} = \frac{D_{\text{same-index}}}{D_{\text{Hungarian}} + \epsilon}
$$

### 10.3 Patch-next focal loss

next patch feature target：

$$
P_{t+1} = A_p(E_{\text{EUPE}}(x_{t+1})_{\text{patch}})
$$

prediction decoder 输出：

$$
\hat{P}_{t+1} = D(\hat{g}_{t+1}, \hat{S}_{t+1}, \hat{R}_{t+1}, \hat{m}_{t+1})
$$

每个 patch 的误差：

$$
e_i = \|\hat{P}_{t+1,i} - \text{sg}(P_{t+1,i})\|_2^2
$$

使用 SmoothL1 作为基础误差：

$$
\rho_i = \text{SmoothL1}(\hat{P}_{t+1,i}, \text{sg}(P_{t+1,i}))
$$

focal-style 权重由 change、hard、rarity 组成。

change-aware：

$$
d_i^{\text{chg}} = \|P_{t+1,i} - P_{t,i}\|_2^2
$$

$$
w_i^{\text{chg}} = 1 + \alpha_{\text{chg}}\left(\frac{d_i^{\text{chg}}}{\frac{1}{N}\sum_j d_j^{\text{chg}} + \epsilon}\right)^{\gamma_{\text{chg}}}
$$

hard-patch：

$$
w_i^{\text{hard}} = 1 + \alpha_{\text{hard}}\left(\frac{\text{sg}(e_i)}{\frac{1}{N}\sum_j\text{sg}(e_j)+\epsilon}\right)^{\gamma_{\text{hard}}}
$$

rarity：

$$
d_i^{\text{rarity}} = \|P_{t+1,i} - \bar{P}_{t+1}\|_2^2
$$

$$
\bar{P}_{t+1} = \frac{1}{N}\sum_i P_{t+1,i}
$$

$$
w_i^{\text{rarity}} = 1 + \alpha_{\text{rarity}}\left(\frac{d_i^{\text{rarity}}}{\frac{1}{N}\sum_j d_j^{\text{rarity}} + \epsilon}\right)^{\gamma_{\text{rarity}}}
$$

总权重：

$$
w_i = \text{clip}(w_i^{\text{chg}} w_i^{\text{hard}} w_i^{\text{rarity}}, 1, w_{\max})
$$

patch-next loss：

$$
L_{\text{patch-next-focal}} = \frac{\sum_i w_i\rho_i}{\sum_i w_i + \epsilon}
$$

### 10.4 SIGReg

v2.3 必须对 global、slot、patch target 和 patch reconstruction 做 anti-collapse。

建议：

$$
L_{\text{SIGReg}} =
\lambda_{sg}L_{\text{sig-global}}
+ \lambda_{ss}L_{\text{sig-slot}}
+ \lambda_{sp}L_{\text{sig-patch-target}}
+ \lambda_{sr}L_{\text{sig-patch-recon}}
+ \lambda_{stat}L_{\text{patch-stat}}
$$

其中：

$$
L_{\text{sig-global}} = \text{SIGReg}(g_t)
$$

$$
L_{\text{sig-slot}} = \text{MaskedSIGReg}(S_t, m_t)
$$

如果暂时没有 masked SIGReg，可先对所有 object slots 做普通 SIGReg，但必须记录 active/inactive slot 的 norm 和 variance。

patch target SIGReg：

$$
L_{\text{sig-patch-target}} = \text{SIGReg}(P_t)
$$

patch reconstruction SIGReg：

$$
L_{\text{sig-patch-recon}} = \text{SIGReg}(\hat{P}_{t+1})
$$

patch stat loss：

$$
L_{\text{patch-stat}} = \|\mu(\hat{P}_{t+1}) - \mu(P_{t+1})\|_2^2 + \|\sigma(\hat{P}_{t+1}) - \sigma(P_{t+1})\|_2^2
$$

`patch_recon` 的 SIGReg 权重不要太大。它只负责防止 decoder 输出坍塌，不应该强行把 decoder 输出推成和 latent token 完全一样的分布。

### 10.5 Slot budget

建议使用 budget range loss，而不是简单 active count penalty：

$$
K_t = \sum_k m_t^k
$$

$$
L_{\text{budget}} = \max(0, K_{\min}-K_t)^2 + \max(0, K_t-K_{\max})^2
$$

默认：

```text
K_min = 2
K_max = 4
```

如果 $K_o=6$，这个 budget 可以防止全部 slots 都被打开，同时不会强迫只有一个 slot active。

### 10.6 EUPE anchor

如果 EUPE backbone 完全 frozen，可以先不加 EUPE anchor。

如果启用 LoRA，需要一个弱 anchor 防止 LoRA 把 EUPE 表示拉崩：

$$
L_{\text{EUPE-anchor}} = 1 - \cos(\text{Norm}(P_t), \text{sg}(\text{Norm}(P_t^0)))
$$

其中 $P_t^0$ 是 frozen EUPE + frozen initial adaptor 或 EMA adaptor 得到的 reference patch feature。该权重要很小，例如：

```text
anchor_weight = 0.01
```

---

## 11. 默认训练配置建议

### 11.1 Stage 0 / Stage 1：EUPE frozen + adaptor

```yaml
wm:
  type: wt_lewm_v2_3_eupe
  backbone: eupe_vitt16
  img_size: 256
  patch_size: 16
  embed_dim: 192
  freeze_eupe: true
  lora:
    enabled: false
  adaptor:
    type: concept_query_transformer
    depth: 6
    heads: 6
    dim_head: 32
    mlp_ratio: 4
    residual_scale_init: 0.1
    use_concept_queries: true
  num_object_slots: 6
  num_register_slots: 1
  slot_id_strength: 0.5
  slot_attention_iters: 3
  min_gate: 0.02
  planning_cost_mode: global_slot
  planning_slot_cost_mode: same_index
  slot_cost_weight: 0.03
```

损失：

```yaml
loss:
  global_next:
    weight: 1.0
  slot_next:
    weight: 0.1
  patch_next:
    weight: 0.1
  slot_chamfer:
    weight: 0.0
  patch_current:
    weight: 0.0
  delta_patch:
    weight: 0.0
  adaptive:
    gate_next_weight: 0.0
    dup_weight: 0.0
  slot_budget:
    weight: 0.001
    k_min: 2
    k_max: 4
  sigreg:
    global_weight: 0.09
    slot_weight: 0.005
    patch_target_weight: 0.01
    patch_recon_weight: 0.001
    patch_stat_weight: 0.01
    joint_weight: 0.0
  patch_focal:
    alpha_chg: 2.0
    gamma_chg: 1.0
    alpha_hard: 1.0
    gamma_hard: 1.0
    alpha_rarity: 1.0
    gamma_rarity: 1.0
    w_max: 5.0
```

### 11.2 Stage 2：启用 LoRA

只在 EUPE 最后 2 到 4 个 block 的 attention q/v 上启用 LoRA：

```yaml
wm:
  freeze_eupe: true
  lora:
    enabled: true
    rank: 4
    alpha: 8
    target_modules: ["q", "v"]
    layers: last_4
loss:
  eupe_anchor:
    weight: 0.01
```

学习率建议：

```text
Concept-Query Transformer Adaptor: 1e-4 到 3e-4
slot tokenizer / predictor / decoder: 1e-4
LoRA: 1e-5 到 5e-5
EUPE base: 0
```

不要一开始全量微调 EUPE。

---

## 12. 实现计划

### 12.1 新增 EUPE wrapper

增加 `EUPEViTWrapper`，它输出 `last_hidden_state`，形状与当前 ViT encoder 兼容。

必须支持：

```text
encoder.config.hidden_size
output.last_hidden_state[:, 0]
output.last_hidden_state[:, 1:]
```

这样当前 `JointAdaptiveWTJEPA.encode()` 可以继续使用：

```python
output = self.encoder(pixels_flat, interpolate_pos_encoding=True)
hidden = output.last_hidden_state
```

### 12.2 增加 v2.3 model type

在 `train.py` 中新增：

```python
elif wm_type == "wt_lewm_v2_3_eupe":
    encoder = EUPEViTWrapper(...)
    hidden_dim = encoder.config.hidden_size

    adaptor = ConceptQueryTransformerAdaptor(
        input_dim=hidden_dim,
        world_dim=embed_dim,
        num_concept_tokens=num_object_slots + num_register_slots,
        num_patches=num_patches,
        depth=cfg.wm.adaptor.depth,
        heads=cfg.wm.adaptor.heads,
        dim_head=cfg.wm.adaptor.dim_head,
        mlp_ratio=cfg.wm.adaptor.mlp_ratio,
        residual_scale_init=cfg.wm.adaptor.residual_scale_init,
    )

    tokenizer = AdaptiveTemporalSlotTokenizer(
        input_dim=embed_dim,
        slot_dim=embed_dim,
        ...,
        use_external_init=True,
        slot_id_embedding=adaptor.concept_tokens or shared_slot_id_embedding,
    )

    decoder = SlotConditionedPatchDecoder(...)
    predictor = FactorizedSlotPredictor(...)
    world_model = JointAdaptiveWTJEPA(
        encoder=encoder,
        adaptor=adaptor,
        slot_tokenizer=tokenizer,
        ...
    )
    forward_fn = joint_concept_wtlejepa_v23_forward
```

这里 `projector` 和 `patch_projector` 不再是两个浅 MLP。它们被 `ConceptQueryTransformerAdaptor` 替代。`JointAdaptiveWTJEPA.encode()` 也要改成先调用：

```python
global_init, patch_features, concept_seeds = self.adaptor(raw_cls, raw_patches)
```

再把 `concept_seeds` 传给 tokenizer：

```python
slots, assignment, gate_prob, gate_hard, gate_logits = self.slot_tokenizer(
    patch_features,
    init_slots=concept_seeds,
)
```

如果为了兼容旧代码暂时保留 `projector` / `patch_projector` 字段，也应让它们指向 adaptor 内部模块，而不是继续独立逐 patch MLP。

### 12.3 normalization 专用配置

新增：

```yaml
encoder_preprocess: eupe_imagenet
```

并确保训练和 eval 使用同一个 image preprocessing。不能 train 用 256、eval 用 224。

### 12.4 维度检查

v2.3 应该显式检查：

```python
assert slot_dim == embed_dim == 192
assert adaptor.world_dim == embed_dim
assert adaptor.num_concept_tokens == num_object_slots + num_register_slots
assert decoder.output_dim == slot_dim
assert predictor.input_dim == embed_dim
assert num_patches == (img_size // 16) ** 2
```

如果 EUPE hidden dim 不是 192，不要让它直接进入 predictor；必须经过 adaptor。

### 12.5 gate 改动

必须把 gate `clamp(sigmoid)` 改成 affine sigmoid：

$$
m = m_{\min} + (1 - 2m_{\min})\sigma(\ell)
$$

训练初期建议使用 soft gate，不使用 straight-through。等 slot identity 稳定后再尝试 ST gate。

### 12.6 inactive slot update

如果 gate 关闭 slot，不能让它继续被 patch update 改写。实现上要做：

```python
updated = refine_update(...)
slots = gate * updated + (1 - gate) * slots_prev
```

这对 adaptive slots 很重要。

---

## 13. 实验计划总览

v2.3 的实验不应该只看最终 success rate，而要验证五个假设。

### 假设 A：EUPE-T/16 提供的 patch feature 让 slot binding 更稳定

判断：相比 random ViT v2.2，EUPE v2.3 应该有更低 assignment entropy、更高 mask pmax、更低 slot switch rate、更好的 object overlap。

### 假设 B：adaptor 后的 patch feature 不坍塌，并且 decoder 使用了 slots

判断：patch target / patch recon feature health 正常，pos-only reconstruction 明显差于 normal reconstruction，slot-shuffle reconstruction 也明显变差。

### 假设 C：concept-consistent slots 在 EUPE feature 上更容易成立

判断：same-index/Hungarian ratio 接近 1，same-index slot cost 比 Chamfer cost 更适合 planning。

### 假设 D：LoRA 可以进一步提升 planning-friendly feature，但不会破坏 EUPE prior

判断：启用 LoRA 后，slot masks、patch next focal、planning cost correlation 提升；同时 anchor drift、feature variance、slot stability 不恶化。

### 假设 E：global + active concept slots 能改善 CEM planning

判断：global + small same-index slot cost 比 global-only 更好，paired gains 多于 paired losses，slot cost 与真实 task distance 正相关。

---

## 14. Stage 0：实现与 smoke test

Stage 0 只验证实现是否正确，不追求性能。

### 14.1 必查 shape

必须打印和断言：

```text
EUPE hidden:              (B*T, 1+N, D_e)
EUPE cls:                 (B*T, D_e)
EUPE patches:             (B*T, N, D_e)
adapted cls/global init:  (B, T, D)
adapted patches P_t:      (B, T, N, D)
concept_seeds:            (B, T, K_total, D)
adaptor_res_scale:        scalar or per-block scalar
slot_emb:                 (B, T, K_total, D)
object_slot_emb:          (B, T, K_object, D)
register_slot_emb:        (B, T, K_register, D)
active_gate_prob:         (B, T, K_object)
assignment:               (B, T, N, K_total)
global_emb:               (B, T, D)
emb:                      (B, T, 1+K_total, D)
pred_emb:                 (B, T_pred, 1+K_total, D)
pred_next_recon:          (B, T_pred, N, D)
pred_masks:               (B, T_pred, N, K_total)
```

### 14.2 必查 gradient

在 2 到 10 个 batch 的 smoke run 中检查：

```text
EUPE base grad: 0 if frozen
adaptor grad: nonzero
concept query tokens grad: nonzero
slot tokenizer grad: nonzero
slot_id_embedding grad: nonzero
gate MLP grad: nonzero
global fusion grad: nonzero
predictor grad: nonzero
decoder grad: nonzero
action encoder grad: nonzero
LoRA grad: nonzero only when enabled
```

### 14.3 必查 NaN / nonfinite

记录：

```text
nonfinite_emb
nonfinite_pred_emb
nonfinite_patch_feature
nonfinite_slot
nonfinite_gate_logits
nonfinite_assignment
nonfinite_decoder_mask
nonfinite_recon
```

Stage 0 通过标准：

```text
所有主 loss finite
所有非零权重 loss 非零且可反传
EUPE frozen 时无 base grad
adaptor / slot / decoder / predictor 有 grad
CEM get_cost 能返回 (B,S)
```

---

## 15. Stage 1：EUPE frozen + adaptor 训练

这个阶段冻结 EUPE，只训练 adaptor、slot tokenizer、global fusion、predictor、decoder、action encoder。

核心比较：

```text
A: random ViT v2.2
B: EUPE-T/16 frozen @224 + MLP adaptor
C: EUPE-T/16 frozen @256 + MLP adaptor
D: EUPE-T/16 frozen @256 + Concept-Query Transformer Adaptor depth=4
E: EUPE-T/16 frozen @256 + Concept-Query Transformer Adaptor depth=6
F: EUPE-T/16 frozen @256 + Concept-Query Transformer Adaptor depth=8
```

其中 `depth=2` 只用于 smoke test，不作为正式结果。主实验默认应使用 `depth=6`。

主指标：

```text
patch_target_variance_per_dim_mean
patch_target_near_constant
patch_target_cosine_offdiag_mean
adaptor_res_scale
concept_seed_cosine_offdiag_mean
raw_eupe_to_adapted_cosine
assignment_entropy
assignment_pmax
decoder_mask_entropy
decoder_mask_pmax
same_hungarian_ratio
slot_switch_rate
active_slot_count_mean
pos_only_recon_delta
slot_shuffle_recon_delta
patch_next_loss
patch_next_top10_weight_error
```

可视化：

```text
input frame
EUPE patch PCA map
adapted patch PCA map
assignment heatmap per slot
decoder mask per slot
active gate bar chart
patch focal weight heatmap
patch next error heatmap
slot center trajectory
```

通过标准：

```text
EUPE frozen @256 比 random ViT 有更低 assignment entropy 或更高 mask pmax
same_hungarian_ratio 更接近 1
pos_only_recon_delta 和 slot_shuffle_recon_delta 为正且明显
patch features 不 collapse
```

---

## 16. Stage 2：LoRA 适配实验

只有 Stage 1 证明 EUPE frozen + adaptor 有效后，再打开 LoRA。

实验：

```text
D: EUPE-T/16 frozen + adaptor
E: EUPE-T/16 LoRA last_2 + adaptor
F: EUPE-T/16 LoRA last_4 + adaptor
```

LoRA target：

```text
attention q/v
```

记录：

```text
lora_grad_norm
lora_update_norm
euplex_anchor_loss
adapted_feature_drift
patch_target_variance
assignment_pmax
same_hungarian_ratio
patch_next_loss
planning success
```

LoRA 通过标准：

```text
LoRA 后 patch_next_loss 或 slot identity 改善
LoRA 后 feature variance 不 collapse
LoRA 后 masks 不变差
LoRA 后 planning cost correlation 改善
```

如果 LoRA 导致 masks 变差或 feature drift 过大，应降低 LoRA lr 或增加 anchor weight。

---

## 17. Stage 3：decoder 与 patch-map prediction 实验

目标是验证 decoder 是否真的使用 slots，并且 patch focal loss 是否关注小区域。

必须记录：

```text
patch_next_loss
patch_next_mse
patch_next_weight_mean
patch_next_weight_p90
patch_next_weight_p99
patch_next_error_top10_weight
patch_next_error_top20_weight
normal_recon_mse
pos_only_recon_mse
slot_shuffle_recon_mse
pos_only_recon_delta
slot_shuffle_recon_delta
patch_recon_variance_per_dim_mean
patch_recon_near_constant
```

可视化：

```text
current frame / next frame
adapted patch PCA current / next
predicted patch PCA next
patch change heatmap
focal weight heatmap
patch next error heatmap
per-slot decoder masks
mask argmax map
```

Ablation：

```text
plain MSE
hard-only focal
change-only focal
rarity-only focal
change + hard + rarity
with weak patch_recon SIGReg
without patch_recon SIGReg
```

通过标准：

```text
focal loss 的高权重区域集中在 pusher/T-block/goal/contact 等区域
高权重区域误差下降
pos-only 和 slot-shuffle 明显差于 normal
patch_recon 不 collapse
```

---

## 18. Stage 4：slot identity 与 adaptive slot 实验

必须验证 EUPE 特征是否让 concept-consistent slots 更容易成立。

记录：

```text
same_slot_distance
hungarian_slot_distance
same_hungarian_ratio
slot_switch_rate
slot_center_jump_mean
slot_center_jump_per_slot
assignment_occupancy_per_slot
decoder_mask_occupancy_per_slot
active_gate_prob_per_slot
active_slot_count_mean/std/min/max
slot_cosine_offdiag_mean/max
active_slot_cosine_offdiag_mean/max
register_slot_mass
object_slot_mass
```

可视化：

```text
slot0 assignment over time
slot1 assignment over time
...
slot0 decoder mask over time
slot1 decoder mask over time
...
active gate curves over time
slot center trajectories overlaid on frames
same-index matching vs Hungarian matching lines
```

Ablation：

```text
no slot identity in tokenizer
no slot identity in gate
no slot identity in decoder
no slot identity in predictor
sample_init=true vs false
soft gate vs straight-through gate
fixed all slots active vs adaptive gates
K_object = 2, 4, 6, 8
K_register = 0, 1, 2
```

通过标准：

```text
same_hungarian_ratio 接近 1
slot_switch_rate 明显低于 no-id ablation
active_slot_count 不全开、不全关
K_object 增大时 active count 不无脑增大
主要对象长期由稳定 slot 覆盖
```

---

## 19. Stage 5：planning calibration

规划实验必须和 public LeWM baseline、random ViT v2.2、EUPE v2.3 同时比较。

默认 PushT eval 设置：

```text
eval.num_eval: 50
plan_config.horizon: 5
solver.num_samples: 300
solver.n_steps: 30
solver.topk: 30
```

需要做 cost sweep：

```text
global_only
slot_only_same_index
global + 0.003 slot
global + 0.01 slot
global + 0.03 slot
global + 0.1 slot
global + gate cost
global + slot + gate cost
```

需要做 cost formulation ablation：

```text
same_index_slot_cost
chamfer_slot_cost
single_slot_k_cost for each k
gate_weighted_same_index
unweighted_same_index
```

每个 eval 记录：

```text
success_rate
both_success
both_fail
v2_3_only
baseline_only
paired_gains
paired_losses
net_delta
CEM_solve_time
selected_global_cost
selected_slot_cost
selected_gate_cost
selected_total_cost
mean_candidate_cost
std_candidate_cost
```

候选动作级别记录：

```text
C_global
C_slot_same_index
C_slot_chamfer
C_gate
C_total
true_final_task_distance
success_or_fail
```

计算 Spearman：

$$
\rho(C_{\text{global}}, d_{\text{task}})
$$

$$
\rho(C_{\text{slot}}, d_{\text{task}})
$$

$$
\rho(C_{\text{global}} + \lambda C_{\text{slot}}, d_{\text{task}})
$$

通过标准：

```text
slot cost 与 task distance 正相关
global + small slot 的 Spearman 高于 global_only
global + small slot 的 success 不低于 global_only
same-index cost 优于 Chamfer cost
paired gains 多于 paired losses
```

---

## 20. 总实验矩阵

建议按以下顺序推进。

### 20.1 Backbone ablation

```text
A0: random ViT v2.2 @224
A1: EUPE-T/16 frozen @224 + MLP adaptor
A2: EUPE-T/16 frozen @256 + MLP adaptor
A3: EUPE-T/16 frozen @256 + Concept-Query Transformer Adaptor depth=4
A4: EUPE-T/16 frozen @256 + Concept-Query Transformer Adaptor depth=6
A5: EUPE-T/16 frozen @256 + Concept-Query Transformer Adaptor depth=8
A6: EUPE-T/16 LoRA last_2 @256 + Concept-Query Transformer Adaptor depth=6
A7: EUPE-T/16 LoRA last_4 @256 + Concept-Query Transformer Adaptor depth=6
```

可选对照：

```text
DINOv2-S/14 frozen @224
EUPE-S/16 frozen @256
```

### 20.2 Adaptor ablation

```text
per-patch MLP adaptor
patch-only non-causal transformer adaptor
concept-query transformer adaptor depth=4
concept-query transformer adaptor depth=6
concept-query transformer adaptor depth=8
concept-query transformer adaptor without residual scale
concept-query transformer adaptor with residual_scale_init=0.0 / 0.1 / 0.5
concept-query transformer adaptor without concept queries
concept-query transformer adaptor with concept queries but no external slot init
```

关键判断不是 adaptor 自身 loss 是否下降，而是它是否让 slots 和 planning 变好：

```text
concept_seed_cosine_offdiag_mean 不能过高
same_hungarian_ratio 更接近 1
assignment_pmax / decoder_mask_pmax 提升
patch_next_top10_weight_error 下降
slot_shuffle_recon_delta 增大
global + small slot planning 不低于 global_only
```

### 20.3 Slot ablation

```text
K_object = 2, 4, 6, 8
K_register = 0, 1, 2
soft gate vs ST gate
budget off vs budget range
identity off vs identity on
```

### 20.4 Loss ablation

```text
patch_next MSE vs focal
SIGReg global only vs global+slot+patch
gate_next off vs small weight
slot_chamfer off vs diagnostic-only vs small auxiliary
patch_recon SIGReg off vs weak
```

---

## 21. 必须记录的指标清单

### 21.1 Backbone / patch feature health

```text
patch_target_norm_mean
patch_target_norm_std
patch_target_variance_per_dim_mean
patch_target_variance_per_dim_min
patch_target_cosine_offdiag_mean
patch_target_near_constant
patch_target_absmax
patch_recon_norm_mean
patch_recon_norm_std
patch_recon_variance_per_dim_mean
patch_recon_variance_per_dim_min
patch_recon_cosine_offdiag_mean
patch_recon_near_constant
patch_recon_absmax
EUPE_anchor_loss
LoRA_update_norm
LoRA_grad_norm
adaptor_res_scale
adaptor_output_norm_mean
adaptor_output_norm_std
concept_seed_norm_mean
concept_seed_norm_std
concept_seed_cosine_offdiag_mean
concept_seed_cosine_offdiag_max
raw_eupe_to_adapted_cosine
patch_feature_drift_from_initial
```

### 21.2 Slot metrics

```text
assignment_entropy
assignment_pmax
assignment_occupancy_k
decoder_mask_entropy
decoder_mask_pmax
decoder_mask_occupancy_k
active_slot_count_mean
active_slot_count_std
active_slot_count_min
active_slot_count_max
gate_prob_k_mean
gate_prob_k_std
gate_entropy
slot_norm_mean/std
slot_cosine_offdiag_mean/max
active_slot_cosine_offdiag_mean/max
same_slot_distance
hungarian_slot_distance
same_hungarian_ratio
slot_switch_rate
slot_center_jump
```

### 21.3 Decoder metrics

```text
patch_next_loss
patch_next_mse
patch_next_weight_mean
patch_next_weight_p90
patch_next_weight_p99
patch_next_error_top10_weight
patch_next_error_top20_weight
normal_recon_mse
pos_only_recon_mse
slot_shuffle_recon_mse
pos_only_recon_delta
slot_shuffle_recon_delta
```

### 21.4 World-model metrics

```text
global_next_loss
slot_next_loss
slot_chamfer_metric
gate_next_metric
pred_global_norm_mean/std
pred_slot_norm_mean/std
pred_emb_absmax
nonfinite_pred_emb
```

### 21.5 SIGReg metrics

```text
sig_global_loss
sig_slot_loss
sig_patch_target_loss
sig_patch_recon_loss
patch_stat_loss
sigreg_total_loss
```

### 21.6 Planning metrics

```text
success_rate
paired_gains
paired_losses
both_success
both_fail
v2_3_only
baseline_only
cost_task_spearman_global
cost_task_spearman_slot
cost_task_spearman_total
selected_global_cost
selected_slot_cost
selected_total_cost
CEM_solve_time
```

### 21.7 System metrics

```text
train_step_time
val_step_time
samples_per_sec
GPU_memory_allocated
GPU_memory_reserved
trainable_params_total
trainable_params_EUPE_LoRA
trainable_params_adaptor
trainable_params_slot_predictor_decoder
```

---

## 22. 必须做的可视化

每个阶段都要固定若干 validation rows，生成相同格式的视频和图片。

### 22.1 Feature maps

```text
input image
EUPE patch PCA map
adapted patch PCA map
patch change heatmap
patch rarity heatmap
```

### 22.2 Slots

```text
assignment argmax
per-slot assignment heatmap
per-slot decoder mask
active gate probability per slot
slot center trajectory overlay
register slot mask
```

### 22.3 Decoder

```text
predicted patch PCA next
target patch PCA next
patch next error heatmap
focal weight heatmap
pos-only reconstruction error
slot-shuffle reconstruction error
```

### 22.4 Identity

```text
same-index matching lines
Hungarian matching lines
slot switch visualization over time
per-slot object overlap curves
```

### 22.5 Planning failures

```text
public LeWM rollout
global_only v2.3 rollout
global+slot v2.3 rollout
selected actions
start/goal/predicted final slot masks
per-slot final cost contribution
candidate cost scatter: model cost vs true task distance
```

---

## 23. 成功标准

v2.3 的成功标准分层定义。

### 23.1 实现成功

```text
EUPE wrapper shape 正确
img_size / patch_size / num_patches 一致
normalization 正确
所有 loss finite
EUPE frozen 时 base grad 为 0
adaptor / slot / predictor / decoder 有梯度
```

### 23.2 Feature 成功

```text
patch_target 不 collapse
patch_recon 不 collapse
EUPE patch PCA / adapted patch PCA 有清晰结构
patch_next_loss 比 random ViT v2.2 更稳定
```

### 23.3 Slot 成功

```text
assignment / decoder mask 更 sharp
same_hungarian_ratio 接近 1
slot_switch_rate 降低
active gate 不全开、不全关
主要对象有稳定 slot 覆盖
```

### 23.4 Decoder 成功

```text
pos_only_recon_delta 显著为正
slot_shuffle_recon_delta 显著为正
高权重 patch 区域误差下降
focal weight 聚焦小对象/变化/接触区域
```

### 23.5 Planning 成功

```text
slot cost 与 task distance 正相关
global + small same-index slot cost 优于 global_only
global + same-index slot 优于 global + Chamfer slot
paired gains 多于 paired losses
最终 default-budget eval 至少接近 public LeWM，并在部分设置中超过 global-only
```

---

## 24. 失败时的定位流程

如果 EUPE v2.3 仍然学不好，按下面顺序定位。

### 24.1 patch feature 失败

现象：patch_target variance 很低，patch PCA 无结构。

处理：

```text
检查 EUPE preprocessing 是否是 ImageNet normalization
检查 img_size 是否是 16 的倍数
检查 EUPE 是否真的加载 pretrained weights
检查 adaptor 是否学习率过大导致 feature 被破坏
提高 patch_target SIGReg
冻结 adaptor 前几步做 smoke
```

### 24.2 slot 失败

现象：assignment 仍然高熵，mask 不追对象。

处理：

```text
降低 slot_attention temperature 或提高 logit_scale
检查 slot identity 是否进入 tokenizer/gate/decoder/predictor
关闭 random init
使用 soft gate warmup
降低 global bias scale，避免 decoder bypass slots
```

### 24.3 decoder 失败

现象：patch loss 下降，但 pos-only/shuffle delta 很小。

处理：

```text
降低 decoder capacity
降低 global_bias_scale
增加 patch_next focal 权重
增加 patch_recon health regularization
可视化 focal weight 是否聚焦小区域
```

### 24.4 planning 失败

现象：masks 好，但 CEM 差。

处理：

```text
检查 slot cost 和 task distance Spearman
做 slot_weight sweep
比较 same-index vs Chamfer
看 per-slot cost contribution
检查 global token 是否 bypass slots
降低 slot cost weight，只作为 auxiliary
```

---

## 25. 推荐最小可行版本

最小可行版本不应该再使用浅 MLP adaptor。推荐 MVP 是：

```text
EUPE ViT-T/16 frozen @256
Concept-Query Transformer Adaptor depth=6, heads=6, dim=192
K_object=6, K_register=1
soft gate first, no straight-through gate in first run
same-index slot loss
same-index planning cost
patch-next focal loss
SIGReg on global / slot / patch target / weak patch recon
slot budget range loss
```

这个 MVP 的目标不是立刻击败 public LeWM，而是确认：

```text
1. EUPE + expressive adaptor 能产生健康 patch features；
2. concept query seeds 不 collapse；
3. slots 能从 concept seeds 开始形成稳定概念通道；
4. decoder 真的使用 slots，而不是 position-only shortcut；
5. global + small same-index slot cost 不再像 v1 那样污染 CEM。
```

推荐第一轮配置：

```yaml
wm:
  type: wt_lewm_v2_3_eupe
  backbone: eupe_vitt16
  img_size: 256
  patch_size: 16
  embed_dim: 192
  freeze_eupe: true
  adaptor:
    type: concept_query_transformer
    depth: 6
    heads: 6
    dim_head: 32
    mlp_ratio: 4
    residual_scale_init: 0.1
    use_concept_queries: true
  num_object_slots: 6
  num_register_slots: 1
  slot_id_strength: 0.5
  slot_cost_weight: 0.03
```

`depth=2` 只作为 wiring smoke；如果正式实验中 depth=2 的结果较差，不能据此否定 EUPE+adaptor 路线。v2.3 的主假设需要至少 depth=4，推荐 depth=6。

---

## 26. 最终总结

WT-LeWM v2.3 的核心不是“换一个 encoder”这么简单，而是让整个 object-centric world model 从更好的 dense visual prior 出发，同时保持 joint learning：

```text
EUPE gives better patch features.
Adaptor turns EUPE features into planning patch features.
Concept slots bind these patch features into stable object files.
Predictor predicts next global+slot state.
Decoder forces predicted state to explain next patch map.
SIGReg prevents global/slot/patch collapse.
Planning cost tests whether global+slots actually help CEM.
```

如果 v2.3 成功，它应该解决当前最根本的问题：随机 ViT patch feature 太难学，导致 slot attention、patch decoder 和 planning cost 全部不稳定。EUPE ViT-T/16 提供轻量且更可靠的 dense perception 起点，而 WT-LeWM 的 structured prediction 和 planning objectives 继续把这个起点塑造成 action-conditioned、object-centric、planning-useful 的 world representation。
