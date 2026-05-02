# World-Tokenized LeWorldModel：实现思路与初步实验计划

**版本：v0.2**  
**写作目标：基于上传的 `le-wm-main.zip` 代码，整理当前方法的可实现版本，并给出一个围绕核心假设设计的详细实验计划。**  
**公式格式说明：本文所有公式均使用 Typora 友好的 `$...$` 或 `$$...$$`。**

---

## 1. 研究总目标

本研究的目标不是做一个更好看的无监督视频分割模型，也不是简单地把 LeWorldModel 的全局 embedding 换成多个 object slots。真正的问题是：**世界模型到底应该以什么作为状态 token？**

LeWorldModel 已经展示了一个非常重要的方向：可以从原始 pixels 端到端训练一个 joint-embedding world model，不重建 RGB，不依赖 frozen pretrained encoder，不使用 EMA teacher，而是通过下一步 latent prediction 和 SIGReg 这种 Gaussian latent regularization 来稳定训练。它的状态表示非常简洁：每一帧图像被编码为一个全局 latent embedding，然后 action-conditioned predictor 在这个 latent space 中预测未来。

你的研究想法可以在这个基础上推进一步：**如果一帧图像只被压缩成一个全局向量，模型很容易把物体、关系、遮挡、接触、支撑、局部因果和背景混在一起。空间智能需要的状态更可能是一组跨时间稳定、动态充分、对干预敏感的 world tokens。**

因此，本方案的总体目标是：

> 从视频像素中端到端学习一种 world tokenizer，使模型能够把 patch / pixel-level observations 绑定成一组 entity / relation-level world tokens，并在这些 tokens 上训练 LeWM-style latent world model。好的 tokens 不由颜色、纹理或 mask 边界定义，而由它们是否能让未来动力学更简单、是否能局部化物理异常、是否能支持规划来定义。

这个目标可以用一句话概括：

> **Pixel clustering is only the mechanism; world-state discovery is the goal.**

或者更具体地说：

> **Pixels are observations, not world states. The model should discover temporally persistent and dynamically sufficient world tokens from pixels, then learn action-conditioned latent dynamics over those tokens.**

---

## 2. 对 LeWorldModel 当前代码实现的理解

这一节先说明上传的 LeWM 代码当前是怎么工作的，因为后面的实现思路要尽量复用它已有的训练、rollout、planning 闭环。

### 2.1 代码结构非常集中

上传的代码仓库很小，核心文件主要是：

- `jepa.py`：定义 `JEPA` 模型，包括 `encode`、`predict`、`rollout`、`criterion` 和 `get_cost`。
- `module.py`：定义 `SIGReg`、Transformer block、action `Embedder`、`MLP` 和 `ARPredictor`。
- `train.py`：定义训练 forward，即 LeWM 的训练目标。
- `eval.py`：调用 `stable_worldmodel` 的环境、solver 和 policy，用模型的 `get_cost` 做 MPC / CEM 规划。
- `config/train/lewm.yaml`：训练默认配置。
- `config/eval/*.yaml`：PushT、Cube、TwoRoom、Reacher 等评估配置。

这个代码库的优点是：它几乎把 LeWM 的核心贡献压缩到了最少的代码中。因此，我们的 world-token 方法也应该尽量保持这种风格：**不要一开始引入过多重建损失、teacher-student 机制或复杂多阶段训练；最好在 LeWM 的 `encode -> predict -> loss -> rollout -> cost` 这条链上做结构化替换。**

### 2.2 当前 LeWM 的状态表示是单一全局 token

在 `jepa.py` 的 `JEPA.encode()` 中，输入 `info['pixels']` 的形状是 $(B,T,C,H,W)$。代码先把 batch 和 time 展平：

$$
(B,T,C,H,W) \rightarrow (B \cdot T,C,H,W)
$$

然后调用 ViT encoder，取 `output.last_hidden_state[:, 0]`，也就是 CLS token，作为整帧图像的表示。接着经过 `projector` 得到 embedding，并 reshape 回：

$$
\text{emb} \in \mathbb{R}^{B \times T \times D}
$$

因此，LeWM 当前的世界状态是：

$$
S_t = z_t, \quad z_t \in \mathbb{R}^D
$$

也就是说，每个时间步只有一个全局 latent vector。这个设计非常高效，也使得 planning cost 很简单。但它的表达瓶颈也很明显：如果一个场景里有多个物体和关系，所有信息都会被压进同一个向量。

### 2.3 当前 LeWM 的 action conditioning 很简洁

在 `JEPA.encode()` 中，如果 batch 里有 `action`，代码会通过 `action_encoder` 得到：

$$
\text{act\_emb} \in \mathbb{R}^{B \times T \times D_a}
$$

`module.py` 里的 `Embedder` 是一个很轻量的 action embedding 模块：先用 `Conv1d` 做一层 smoothing / projection，再用 MLP 得到 action embedding。训练配置里，action 维度会乘以 `frameskip`，即：

$$
\text{effective\_act\_dim} = \text{frameskip} \times \text{action\_dim}
$$

这说明当前代码已经把跨 frameskip 的动作块合并到单个时间步的 action 表示中。我们的 world-token 模型应尽量保留这个 action encoder，只是在 predictor 里把 action embedding 广播到 entity tokens 或作为条件输入。

### 2.4 当前 LeWM 的 predictor 是 action-conditioned autoregressive Transformer

`module.py` 里的 `ARPredictor` 接收历史 latent embeddings 和 action embeddings：

$$
z_{1:T} \in \mathbb{R}^{B \times T \times D}, \quad a_{1:T} \in \mathbb{R}^{B \times T \times D_a}
$$

它先给每个时间位置加 positional embedding，然后用 `Transformer` 预测未来 embedding。Transformer block 是 `ConditionalBlock`，其中 action embedding 通过 AdaLN-zero 的方式调制 attention 和 MLP。概念上可以理解为：

$$
\hat z_{t+1} = P_\psi(z_{\leq t}, a_{\leq t})
$$

这里不是每次只预测最后一步，而是在训练时对 context 序列中的每个位置都做 shifted prediction。默认配置里 `history_size=3`，`num_preds=1`，dataset 一次加载 $4$ 帧。训练时：

$$
\text{ctx} = z_{0:2}, \quad \text{target} = z_{1:3}
$$

因此 predictor 的第 $t$ 个输出用于预测 $z_{t+1}$。

### 2.5 当前 LeWM 的训练目标只有两个核心项

`train.py` 里的 `lejepa_forward()` 是最关键的训练逻辑。它做了三件事：

第一，编码视频和动作：

$$
z_{0:T} = f_\theta(x_{0:T}), \quad \alpha_{0:T} = g_\phi(a_{0:T})
$$

第二，用 context embedding 和 action embedding 预测 shifted target embedding：

$$
\hat z_{t+1} = P_\psi(z_{\leq t}, \alpha_{\leq t})
$$

第三，计算 LeWM loss：

$$
L_{\text{LeWM}} = L_{\text{pred}} + \lambda L_{\text{SIGReg}}
$$

其中：

$$
L_{\text{pred}} = \frac{1}{BTD}\sum_{b,t,d}(\hat z_{b,t+1,d} - z_{b,t+1,d})^2
$$

`SIGReg` 作用在整个 embedding 序列上，用来防止 representation collapse。代码中调用方式是：

$$
L_{\text{SIGReg}} = \text{SIGReg}(z^\top), \quad z^\top \in \mathbb{R}^{T \times B \times D}
$$

这个极简训练目标是 LeWM 最值得继承的部分。我们的 world-token 方法不应该一开始就堆很多辅助 loss，否则会失去 LeWM 的美感，也会难以判断真正起作用的是 world tokenization 还是额外监督。

### 2.6 当前 LeWM 的 planning cost 是 final latent distance

`JEPA.rollout()` 和 `JEPA.get_cost()` 构成了评估时的 MPC / CEM 接口。流程是：

1. 把当前历史 observation 编码为 latent history。
2. 对每个 candidate action sequence 进行 latent rollout。
3. 把 goal image 编码为 goal embedding。
4. 用最后一步 predicted embedding 和 goal embedding 的 MSE 作为 cost。

当前 cost 是：

$$
C(a_{1:H}) = \|\hat z_{t+H} - z_{\text{goal}}\|_2^2
$$

CEM / MPC 会选择 cost 最低的 action sequence。这个设计也可以自然推广到 world tokens：把全局 latent distance 替换为 entity-set distance 或 entity-aware goal distance。

---

## 3. 当前方法的实现思路：World-Tokenized LeWM

### 3.1 核心改造原则

本方法不应该彻底推翻 LeWM，而应该回答 LeWM 留下的一个问题：**如果不用单一 CLS token 表示世界状态，应该如何从 pixels 中发现可用于 world modeling 的 tokens？**

因此，最合理的实现路线是保持 LeWM 的训练闭环不变：

$$
\text{pixels} \rightarrow \text{encoder} \rightarrow \text{latent state} \rightarrow \text{predictor} \rightarrow \text{future latent state}
$$

但把 latent state 从一个 vector：

$$
z_t \in \mathbb{R}^{D}
$$

替换为一组 tokens：

$$
S_t = \{g_t, e_t^1, e_t^2, \ldots, e_t^K\}
$$

其中：

- $g_t$ 是 global scene token，可以来自 ViT CLS token。
- $e_t^k$ 是第 $k$ 个 entity / world token，由 patch tokens 通过 differentiable grouping 得到。
- $K$ 是最大 entity token 数，可以固定，比如 $K=6,8,12$，后续再探索动态 token 数。
- 每个 $e_t^k$ 不要求一开始就对应人类语义物体，但它应该在训练中逐渐变成动态充分的局部世界状态。

最终世界状态变成：

$$
S_t \in \mathbb{R}^{(K+1) \times D}
$$

这就是 World-Tokenized LeWM，简称 WT-LeWM。

### 3.2 从 CLS-only 编码改成 patch-aware 编码

当前 LeWM 在 `encode()` 里只使用 ViT 的 CLS token：

$$
h_t^{\text{cls}} = \text{ViT}(x_t)_0
$$

WT-LeWM 需要同时使用 CLS token 和 patch tokens：

$$
(h_t^{\text{cls}}, h_t^1, h_t^2, \ldots, h_t^N) = \text{ViT}(x_t)
$$

其中 $N$ 是 patch 数。对于 $224 \times 224$ 图像和 patch size $14$，patch grid 是 $16 \times 16$，因此：

$$
N = 256
$$

然后通过 projector 把 patch hidden states 投影到 world-token 维度：

$$
p_t^i = W_p h_t^i, \quad p_t^i \in \mathbb{R}^{D}
$$

全局 token 可以继续用 CLS token 投影得到：

$$
g_t = W_g h_t^{\text{cls}}
$$

这样，我们没有丢掉 LeWM 的 global scene 表示，同时保留了用于 entity discovery 的 dense patch features。

### 3.3 World tokenizer：让 patch tokens 绑定成 entity tokens

World tokenizer 的输入是每帧 patch tokens：

$$
P_t = \{p_t^1, p_t^2, \ldots, p_t^N\}
$$

输出是 assignment matrix：

$$
A_t \in \mathbb{R}^{N \times K}
$$

其中 $A_t^{i,k}$ 表示第 $i$ 个 patch 属于第 $k$ 个 world token 的软分配概率。

entity token 通过加权池化得到：

$$
e_t^k = \frac{\sum_{i=1}^{N} A_t^{i,k} v_t^i}{\epsilon + \sum_{i=1}^{N} A_t^{i,k}}
$$

其中 $v_t^i$ 是 patch value projection，$\epsilon$ 用来避免空 token 的数值问题。

关键点是：这里的 tokenizer 不应该被定义为“分割物体”，而应该被定义为“寻找让动力学预测更简单的 latent state variables”。因此，assignment 的质量不是由 mask 是否好看决定，而是由这些 tokens 是否能预测未来、是否能在交互中承担稳定角色决定。

### 3.4 tokenizer 不应每帧独立聚类，而应具有时间记忆

如果每一帧独立聚类，slot identity 很容易乱跳。对于 world model 来说，token 的跨时间持久性很重要。一个更合理的设计是让上一帧 tokens 作为当前帧 grouping 的 queries：

$$
A_t^{i,k} = q_\phi(k \mid p_t^i, e_{t-1}^k)
$$

直观上，模型在做的不是“重新分割这一帧”，而是：

> 我上一帧认为世界里有这些 entities；现在它们在当前图像中对应哪些 patches？

这会让 tokenizer 逐渐学到 object permanence。初始版本可以先做每帧独立的 Slot Attention Lite，以减少工程风险；主版本应该加入 recurrent slot initialization。推荐实现路径是：

- 第一版：使用 $K$ 个 learnable queries，对每帧 patch tokens 做 differentiable grouping。
- 第二版：当前帧 queries 由上一帧 tokens 初始化，即 $q_t^k = \text{GRU}(e_{t-1}^k, \bar p_t)$ 或直接使用 $e_{t-1}^k$。
- 第三版：加入 background token 和 global token，使模型不用把背景硬塞进 entity tokens。

这里建议保留一个显式 background token，因为 PushT、Cube 和 navigation 场景中背景面积很大。如果没有 background token，entity slots 很容易被背景占用。

### 3.5 predictor：从 global temporal predictor 改成 entity-set temporal predictor

当前 LeWM predictor 的输入是：

$$
z_{1:T} \in \mathbb{R}^{B \times T \times D}
$$

WT-LeWM 的输入变成：

$$
S_{1:T} \in \mathbb{R}^{B \times T \times (K+1) \times D}
$$

其中第一个 token 是 global token，后面 $K$ 个是 entity tokens。

最小可行实现是把 tokens 在时间和 token 维度上展平成一个 Transformer sequence，但要保留 causal mask：

$$
\{S_1,S_2,\ldots,S_T\} \rightarrow \text{sequence length } T(K+1)
$$

这个 Transformer 应该允许时间 $t$ 的 tokens 看到同一时间的其他 tokens 和过去时间的 tokens，但不能看到未来时间的 tokens。action embedding 可以按时间广播到每个 token：

$$
\alpha_t \rightarrow \{\alpha_t^0, \alpha_t^1, \ldots, \alpha_t^K\}
$$

于是 predictor 学习：

$$
\hat S_{t+1} = P_\psi(S_{\leq t}, \alpha_{\leq t})
$$

更强的主版本可以使用 alternating predictor：

1. frame-level relation block：同一帧内 tokens 互相 attention，用于建模接触、遮挡、支撑、相对位置。
2. temporal block：同一 token identity 跨时间 attention，用于建模持久性和动态。
3. action-conditioned block：动作通过 AdaLN-zero 或 cross-attention 影响 tokens。

但是第一版不必过度复杂。为了尽快验证假设，推荐先实现一个 token-sequence Transformer，并复用 `module.py` 里的 `ConditionalBlock` 和 AdaLN-zero 条件调制。

### 3.6 loss：保留 LeWM 极简风格，但把 prediction 变成 set prediction

核心训练目标仍然应该是：

$$
L = L_{\text{pred}} + \lambda L_{\text{SIGReg}}
$$

只不过 $L_{\text{pred}}$ 从 global MSE 变成 entity-set prediction loss。

因为 entity tokens 是一个 set，不应强依赖 slot 编号。对于预测 tokens $\hat E_{t+1}$ 和目标 tokens $E_{t+1}$，可以定义：

$$
d_{\text{set}}(\hat E, E) = \min_{\pi \in \Pi_K} \frac{1}{K}\sum_{k=1}^{K} \|\hat e^k - e^{\pi(k)}\|_2^2
$$

其中 $\Pi_K$ 是所有 permutation。工程上可以用 Hungarian matching；如果希望更平滑，可以用 Sinkhorn / optimal transport 近似。

完整 prediction loss 可以写为：

$$
L_{\text{entity-pred}} = \frac{1}{BT}\sum_{b=1}^{B}\sum_{t=1}^{T} d_{\text{set}}(\hat E_{b,t+1}, E_{b,t+1})
$$

global token 仍然可以用普通 MSE：

$$
L_{\text{global-pred}} = \frac{1}{BT}\sum_{b,t}\|\hat g_{b,t+1} - g_{b,t+1}\|_2^2
$$

因此第一版推荐：

$$
L_{\text{pred}} = L_{\text{global-pred}} + \eta L_{\text{entity-pred}}
$$

其中 $\eta$ 初始可以设为 $1$，后续做 ablation。

### 3.7 SIGReg 应该作用在 global token 和 entity tokens 上

LeWM 的 SIGReg 防止单一 embedding collapse。WT-LeWM 有两种 collapse 风险：

1. 所有视频帧 collapse 到相似 global embedding。
2. 所有 entity tokens collapse 到相似 token，或者所有 patches 被分配到一个 token。

因此，SIGReg 应该作用在 tokens 的集合上。可以先把 batch 和 token 维度合并：

$$
\tilde S \in \mathbb{R}^{T \times B(K+1) \times D}
$$

然后调用当前 `SIGReg`：

$$
L_{\text{SIGReg}} = \text{SIGReg}(\tilde S)
$$

也可以分开记录：

$$
L_{\text{SIGReg}} = L_{\text{SIGReg-global}} + L_{\text{SIGReg-entity}}
$$

但初始实现建议尽量简单：把所有 tokens 合并后使用一个 SIGReg，保持与 LeWM 风格一致。

### 3.8 token usage regularization 只能作为轻量辅助项

如果完全不约束 assignment，tokenizer 可能出现空 token、单 token 吃掉所有 patches、所有 tokens 语义重复等问题。因此可以加入轻量 usage loss，但它不能成为主角。

定义平均 token occupancy：

$$
p_k = \frac{1}{BTN}\sum_{b,t,i} A_{b,t}^{i,k}
$$

可以用 balance loss 防止过度塌缩：

$$
L_{\text{balance}} = \sum_{k=1}^{K}\left(p_k - \frac{1}{K}\right)^2
$$

也可以记录 effective number of used tokens：

$$
N_{\text{eff}} = \exp\left(-\sum_{k=1}^{K} p_k \log(p_k + \epsilon)\right)
$$

但需要注意：真实场景中 token 占用本来就不一定均匀，所以 balance loss 的权重应该很小，并且最好只在训练早期防 collapse，后期衰减。

建议第一版总 loss 为：

$$
L = L_{\text{global-pred}} + \eta L_{\text{entity-pred}} + \lambda L_{\text{SIGReg}} + \beta L_{\text{balance}}
$$

其中 $\beta$ 应该明显小于 prediction 和 SIGReg 的权重。

### 3.9 intervention loss 放在第二阶段，而不是第一阶段

我们最终希望 tokens 具有 intervention sensitivity，也就是 mask 掉某个 entity token 后，模型应该能体现其对其他 tokens 的影响。但这个目标不建议第一版就加入，因为它会增加调参复杂度。

第二阶段可以加入 token-level masking：随机选择一部分 current tokens，用 mask token 替换：

$$
\tilde e_t^m = e_{\text{mask}}
$$

然后要求模型预测下一步 tokens：

$$
\hat S_{t+1} = P_\psi(\tilde S_{\leq t}, a_{\leq t})
$$

intervention loss 可以关注被 mask token 的 future prediction，也可以关注所有 tokens 的 future prediction：

$$
L_{\text{interv}} = d_{\text{set}}(\hat E_{t+1}^{\text{masked}}, E_{t+1})
$$

它的意义是迫使模型学习：哪些 tokens 对未来变化真的重要，哪些 tokens 只是外观背景。这个 loss 在 interaction-heavy 场景里尤其重要，例如 PushT 和 Cube。

### 3.10 planning cost：从 global latent MSE 改成 token-set goal distance

当前 LeWM 的规划 cost 是：

$$
C(a_{1:H}) = \|\hat z_{t+H} - z_{\text{goal}}\|_2^2
$$

WT-LeWM 的 cost 可以是：

$$
C(a_{1:H}) = \|\hat g_{t+H} - g_{\text{goal}}\|_2^2 + \rho d_{\text{set}}(\hat E_{t+H}, E_{\text{goal}})
$$

其中 $\rho$ 控制 entity goal distance 的权重。第一版可以让 $\rho=1$。如果 planning 不稳定，可以先保留 global cost，并逐步增加 entity cost。

更有价值的是 object-specific goal：如果任务只关心某个目标物体，cost 不应该惩罚背景或无关 distractors。可以定义目标相关 token subset：

$$
C_{\text{object-goal}} = \min_k \|\hat e_{t+H}^k - e_{\text{goal}}^{k^*}\|_2^2
$$

这里 $k^*$ 是 goal 中与目标物体对应的 token。初始实验如果没有人工 token 标注，可以用 state / mask / attention centroid 离目标物最近的 token 来近似。

---

## 4. 推荐的实现版本划分

### 4.1 Version 0：复现 LeWM baseline

在任何 world-token 实验之前，必须先确认上传代码可以在目标数据上复现 LeWM 的基本训练和评估流程。这个阶段不改模型，只跑原始 `train.py` 和 `eval.py`。

目标不是追求完全复现论文数字，而是建立本地 baseline：

- 训练 loss 是否稳定下降；
- SIGReg loss 是否没有爆炸；
- embedding norm 是否不 collapse；
- PushT / Cube 等任务的 planning evaluation 是否能跑通；
- `get_cost()` 接口和 CEM solver 是否正常工作。

这个阶段的结果会成为后续所有相对改进的参照。

### 4.2 Version 1：WT-LeWM-Lite

第一版 world-token 模型应尽量少改代码，只验证“多个 learned entity tokens 是否能改善 latent prediction 和 planning”。推荐设计：

- ViT encoder 仍然从 scratch 训练。
- 使用 CLS token 作为 global token。
- 使用 patch tokens 通过 lightweight tokenizer 得到 $K$ 个 entity tokens。
- predictor 输入 $(K+1)$ 个 tokens。
- loss 使用 global prediction + entity set prediction + SIGReg + 轻量 balance。
- planning cost 使用 global distance + entity set distance。

这一版不加 relation tokens，不加 intervention loss，不加复杂 recurrent tokenizer。其作用是验证最基本假设：**world tokenization 是否值得继续做。**

### 4.3 Version 2：WT-LeWM-Recurrent

第二版重点解决 token identity 和 object permanence。改造 tokenizer，使上一帧 tokens 参与当前帧 grouping：

$$
E_t = \text{Tokenizer}(P_t, E_{t-1})
$$

这一版需要重点记录 token switch rate、token trajectory、遮挡重现后的 token identity 是否稳定。它是从“多 token representation”走向“世界状态 token”的关键版本。

### 4.4 Version 3：WT-LeWM-Intervention

第三版加入 token-level masking / intervention objective。目标不是提升普通 prediction loss，而是让模型显式学习 entity interaction。它应该主要在 PushT、Cube 和带接触 / 碰撞 / 支撑的诊断数据上评估。

这一版的重点指标是：

- 物理异常 surprise 是否更敏感；
- 被 mask 的关键 token 是否导致相关 token 预测误差上升；
- influence graph 是否与接触关系或动作影响对象一致；
- object-specific planning 是否改善。

### 4.5 Version 4：WT-LeWM-Relation

第四版可以加入显式 relation / event tokens，表示接触、支撑、遮挡和相对运动。形式上可以是：

$$
r_t^{ij} = R(e_t^i, e_t^j)
$$

或使用少量 learned relation tokens，通过 cross-attention 从 entity pairs 中聚合信息。这个版本不建议过早实现，因为 relation tokens 会增加模型复杂度和调参难度。只有当 Version 1-3 已经证明 entity tokens 有价值后，再进入这个阶段。

---

## 5. 实验整体目标与核心假设

实验设计要围绕假设，而不是围绕“展示模型好看”。本研究的实验总目标是判断：**从 pixels 中学习出来的 world tokens 是否真的比单一 global latent 更适合作为 world model 的状态。**

核心假设可以分成五个。

### 5.1 假设 H1：world tokens 具有更强的动态充分性

如果 world tokens 是好的世界状态变量，那么在 action-conditioned latent prediction 中，它们应该让未来预测更容易，尤其是在多物体、交互丰富、遮挡明显的场景中。

可检验表述：

> 在相同数据、相近模型规模和相同训练预算下，WT-LeWM 的 one-step 和 long-horizon latent rollout error 应低于原始 LeWM，尤其是在 PushT、Cube 和多物体诊断环境中。

数学上，我们希望：

$$
E_H^{\text{WT}} < E_H^{\text{LeWM}}
$$

其中 $E_H$ 是 rollout $H$ 步后的 latent prediction error。

### 5.2 假设 H2：world tokens 能改善 goal-conditioned planning

如果 world tokens 更接近真实世界状态，那么用它们做 goal distance 应该比单一 global embedding 更适合规划，尤其是目标只涉及局部物体时。

可检验表述：

> 在 MPC / CEM evaluation 中，WT-LeWM 应该在 multi-object manipulation 或 object-specific goal task 上取得更高 success rate、更低 final goal distance，且 planning latency 仍保持可接受。

### 5.3 假设 H3：world tokens 能局部化物理异常

如果 world tokens 对应实体或关系，那么 physical violation 不应该只表现为一个全局 surprise，而应该可以定位到某个 token 或 token relation。

可检验表述：

> 当某个物体发生 teleport、穿透、非物理消失或接触异常时，WT-LeWM 的 per-token surprise 应该在该物体对应 token 上显著升高，并且 physical violation 的 surprise 应高于颜色变化、背景变化等视觉 nuisance。

per-token surprise 可以定义为：

$$
S_{t+1}^k = \min_j \|\hat e_{t+1}^k - e_{t+1}^j\|_2^2
$$

或在已有 matching 后定义为：

$$
S_{t+1}^k = \|\hat e_{t+1}^k - e_{t+1}^{\pi(k)}\|_2^2
$$

### 5.4 假设 H4：world tokens 会涌现出可解释的实体绑定

虽然训练目标不是 segmentation，但如果 tokenizer 真的是由 dynamics 塑造出来的，那么它的 assignments 应该与对象、部件、运动区域或交互区域有一定对齐。

可检验表述：

> 在有 mask 或 state-derived pseudo-mask 的环境中，WT-LeWM 的 token assignments 应该比 appearance-only clustering 更稳定、更能跟踪实体；在没有 mask 的环境中，token attention centroid 应该与关键物体状态有较高相关性。

这个假设不是主假设。即使 mask 不完美，只要 tokens 在 prediction、planning 和 surprise 上有效，研究仍有价值。但如果 tokens 完全不可解释，也需要谨慎判断其是否真是 world tokens。

### 5.5 假设 H5：intervention objective 会增强 interaction reasoning

如果 token-level masking 逼迫模型从其他 tokens 推断被遮 token 的未来，那么它应该增强模型对接触、支撑、推动、遮挡等关系的敏感性。

可检验表述：

> 加入 intervention loss 后，模型在接触事件、物体推动、物理异常检测和 object-specific planning 上应优于没有 intervention 的 WT-LeWM。

可以用 token masking 后的误差增量构造 influence score：

$$
\Delta_{i \rightarrow j} = L_j(S_t \setminus e_t^i) - L_j(S_t)
$$

如果 $i$ token 对 $j$ token 有真实物理影响，那么 $\Delta_{i \rightarrow j}$ 应该较大。

---

## 6. 实验数据与任务选择

### 6.1 第一批实验应优先使用 LeWM 已有环境

因为上传代码已经提供了 PushT、Cube、TwoRoom 和 Reacher 的 train / eval config，第一批实验应该优先使用这些环境，以减少环境工程量。

PushT 是最重要的第一任务。它有明确的 agent-object interaction：动作主体推动 T 形物体到目标位置。这个任务适合观察 entity token 是否能区分 agent、目标物、背景和目标区域，也适合评估 object-specific planning。

Cube 是第二重要任务。它是 3D manipulation，物体状态、目标位置和相机投影更复杂，适合测试 tokens 是否能处理 3D 视角和物体位姿。

TwoRoom 更偏导航，物体交互较少，但可以作为 sanity check。它可以测试 world tokens 是否在简单导航任务上不明显退化。

Reacher 是连续控制和 articulated body 场景，适合测试 tokens 是否能表示 agent body parts 和目标状态，但它不是多物体交互任务，因此不应作为主要证明场景。

### 6.2 需要构造诊断型 evaluation set

仅使用原始 control task 不足以判断 token 是否是 world state。应该额外构造诊断集。诊断集不一定用于训练，可以只用于 evaluation。

推荐构造四类诊断集。

第一类是 physical violation set。给定真实轨迹，在某个时间步人为制造非物理变化，例如目标物体 teleport、突然消失、穿过障碍物、接触后没有运动、没有接触却移动。这个集合用于测试 surprise。

第二类是 visual nuisance set。给定真实轨迹，只改变颜色、光照、背景纹理或轻微图像噪声，不改变物理状态。这个集合用于判断模型是否把 surprise 主要给了物理异常，而不是低层视觉变化。

第三类是 object-specific goal set。目标只要求某个 object 到达目标状态，其他对象和背景可以不同。这个集合用于测试 entity-aware cost 是否优于 global cost。

第四类是 distractor set。向场景中加入无关物体或视觉干扰，目标任务不变。这个集合用于测试 global latent 是否被 distractors 干扰，以及 WT-LeWM 是否能把目标相关 token 与无关 token 分开。

如果环境暂时无法渲染额外 distractors，也可以先做较简单的视觉干扰，例如随机颜色、背景遮挡、小 patch occlusion 或图像扰动。但必须把 physical violation 和 visual nuisance 分开，因为这是判断模型是否学物理而不是学外观的关键。

---

## 7. Baselines 与 ablations

### 7.1 必须包含原始 LeWM

原始 LeWM 是最重要 baseline。它使用上传代码的原始结构：ViT CLS token、global latent prediction、SIGReg、global latent planning cost。所有 WT-LeWM 结果都必须和它比较。

需要注意，WT-LeWM 通常会比原始 LeWM 多一些 token-level 参数。因此应至少提供两个 LeWM baseline：

1. LeWM-default：使用原配置。
2. LeWM-param-matched：增大 predictor hidden size 或 depth，使参数量接近 WT-LeWM。

这样可以排除“只是因为参数更多”的解释。

### 7.2 Patch-token baseline

为了判断 tokenizer 是否有价值，需要一个 patch-token baseline。这个 baseline 不做 grouping，而是直接使用 ViT patch tokens 做 prediction，或者对 patch tokens 做简单 pooling。

如果 patch-token baseline 已经达到 WT-LeWM 的效果，那么说明性能提升可能来自 dense tokens，而不是 world tokenization。相反，如果 WT-LeWM 在更少 tokens 下达到更好 prediction / planning，则说明 grouping 有价值。

### 7.3 Appearance-clustering baseline

需要一个 appearance-only clustering baseline。它可以使用同样的 patch features，但 assignment 只由当前帧 patch feature 相似性决定，不接受 dynamics loss 反向塑造。

这个 baseline 用来回答：

> 学到的 tokens 是不是只是颜色/纹理聚类？

如果 appearance-clustering 在 mask 指标上还可以，但在 prediction、surprise 和 planning 上明显弱于 WT-LeWM，就能支持“dynamics-shaped tokenizer”的论点。

### 7.4 WT-LeWM ablations

WT-LeWM 自身至少需要以下 ablations：

- no entity loss：只保留 global token prediction，检查 entity tokens 是否真的参与训练。
- no global token：只用 entity tokens，检查 global token 是否必要。
- no SIGReg on entity tokens：检查 entity token 是否 collapse。
- no balance loss：检查 token usage 是否稳定。
- no recurrent tokenizer：检查 temporal memory 对 object permanence 的影响。
- no intervention loss：检查 interaction reasoning 是否下降。
- different $K$：例如 $K=4,8,12,16$，检查 token 数量对性能和 collapse 的影响。
- different cost：global-only cost、entity-only cost、global+entity cost。

---

## 8. 主要指标：训练期间必须记录什么

训练期间记录的指标不能只包含 total loss。为了判断假设，需要同时记录 prediction、regularization、token usage、representation collapse 和计算成本。

### 8.1 LeWM-style loss 指标

每个训练 step 和 validation epoch 应记录：

- `train/loss_total`
- `train/loss_pred_global`
- `train/loss_pred_entity`
- `train/loss_sigreg`
- `train/loss_balance`
- `train/loss_intervention`，如果启用 intervention
- 对应的 validation 指标：`val/...`

其中 entity prediction loss 应单独记录一阶和多阶版本。如果训练只做 one-step，validation 应额外做 rollout，计算 $H$ 步误差。

### 8.2 token usage 指标

必须记录 token 是否被使用，以及是否 collapse。推荐指标如下。

平均 occupancy：

$$
p_k = \frac{1}{BTN}\sum_{b,t,i} A_{b,t}^{i,k}
$$

记录：

- `token/occupancy_mean`
- `token/occupancy_std`
- `token/occupancy_min`
- `token/occupancy_max`
- `token/empty_rate`

empty token rate 定义为：

$$
R_{\text{empty}} = \frac{1}{BTK}\sum_{b,t,k} \mathbb{1}\left[\sum_i A_{b,t}^{i,k} < \tau\right]
$$

effective number of tokens：

$$
N_{\text{eff}} = \exp\left(-\sum_k p_k \log(p_k + \epsilon)\right)
$$

记录：

- `token/effective_num_tokens`
- `token/effective_ratio = N_eff / K`

assignment entropy：

$$
H_A = -\frac{1}{BTN}\sum_{b,t,i,k} A_{b,t}^{i,k}\log(A_{b,t}^{i,k}+\epsilon)
$$

记录：

- `token/assignment_entropy`
- `token/assignment_max_prob`

这里要同时避免两个极端：entropy 过高说明 assignments 太软，tokens 没有形成明确绑定；entropy 过低但 occupancy 不均匀说明可能出现单 token 吞噬。

### 8.3 representation 健康度指标

为了判断 SIGReg 是否有效，需要记录 embeddings 的统计性质：

- `emb/global_norm_mean`
- `emb/global_norm_std`
- `emb/entity_norm_mean`
- `emb/entity_norm_std`
- `emb/cosine_similarity_between_tokens`
- `emb/cov_eig_max`
- `emb/cov_eig_min`
- `emb/cov_condition_number`
- `emb/effective_rank`

有效秩可以定义为：

$$
\text{erank}(C) = \exp\left(-\sum_i \tilde \lambda_i \log(\tilde \lambda_i + \epsilon)\right)
$$

其中 $\tilde \lambda_i$ 是 covariance eigenvalues 归一化后的分布。

如果 effective rank 很低，或者 token cosine similarity 长期接近 $1$，说明出现 representation collapse。

### 8.4 计算成本指标

因为 LeWM 的一个优势是 planning 快，WT-LeWM 不能完全牺牲效率。训练和评估都应记录：

- `compute/train_step_time`
- `compute/val_step_time`
- `compute/gpu_memory_peak`
- `compute/num_parameters`
- `compute/planning_time_per_episode`
- `compute/planning_time_per_mpc_step`
- `compute/action_candidates_per_second`

判断标准不是 WT-LeWM 必须和 LeWM 一样快，而是额外计算成本要换来明确的 prediction / planning / surprise 收益。

---

## 9. 预测实验计划

### 9.1 实验目标

预测实验用于验证 H1：world tokens 是否具有更强动态充分性。这里不要只看训练 loss，而要看 validation one-step prediction 和 long-horizon rollout。因为 world model 最终用于 planning，长期 rollout 稳定性比单步训练 loss更重要。

### 9.2 实验设置

对每个环境训练以下模型：

- LeWM-default
- LeWM-param-matched
- Patch-token baseline
- WT-LeWM-Lite
- WT-LeWM-Recurrent
- WT-LeWM-Intervention，第二阶段再加入

每个模型至少跑 $3$ 个 random seeds。所有模型使用相同 train / validation split、相同 image size、相同 frameskip 和相同 optimizer budget。若 WT-LeWM 参数更多，需要报告参数量并加入 param-matched LeWM。

### 9.3 记录指标

one-step latent prediction error：

$$
E_1 = \frac{1}{BT} \sum_{b,t} d(\hat S_{b,t+1}, S_{b,t+1})
$$

其中 WT-LeWM 使用 global+entity distance，LeWM 使用 global MSE。

为了公平比较，可以额外使用 state probing error。用线性 probe 从 predicted latent 预测真实 environment state，例如 PushT 的 object pose、agent position，Cube 的 object position / quaternion，Reacher 的 qpos / qvel。这样不同 latent 形式可以落到同一个 state metric 上比较。

$H$ 步 rollout error：

$$
E_H = \frac{1}{B} \sum_b d(\hat S_{b,t+H}, S_{b,t+H})
$$

需要记录 $H=1,2,3,5,10$ 或按环境 horizon 设置。对于 LeWM，$d$ 是 embedding MSE；对于 WT-LeWM，$d$ 是 global+set distance。为了跨模型公平，也应报告 probe-based rollout state error。

state probe 指标包括：

- position MSE
- velocity MSE，如果 state 中有 velocity
- orientation error，如果有 quaternion 或角度
- $R^2$ score
- Pearson / Spearman correlation

### 9.4 可视化

预测实验至少要可视化以下内容：

1. one-step validation prediction error 曲线。
2. long-horizon rollout error 随 $H$ 增长的曲线。
3. predicted latent 和 target latent 的 PCA / UMAP 投影轨迹。
4. predicted state probe trajectory 与真实 state trajectory 的对比。
5. 每个 token 的 rollout surprise 随时间变化的 heatmap。
6. 不同模型在同一条 trajectory 上的 error accumulation 对比。

对于 WT-LeWM，建议画：

$$
\text{time} \times \text{token id}
$$

的 prediction error heatmap。这样可以观察错误是集中在某个 entity，还是所有 tokens 一起漂移。

### 9.5 判断 H1 成立的标准

H1 不应只凭某一个 loss 下降来判断。建议使用以下标准。

H1 强成立：

- 在 PushT 和 Cube 至少两个 interaction-rich 任务上，WT-LeWM 的 probe-based long-horizon state error 相比 LeWM-default 降低至少 $15\%$，且 bootstrap 95% CI 不跨 $0$。
- 相比 LeWM-param-matched 仍有至少 $8\%$ 的改善，说明不是单纯参数量导致。
- 在 TwoRoom 或 Reacher 这种相对简单任务上，WT-LeWM 不应比 LeWM-default 退化超过 $5\%$。
- WT-LeWM 的 token usage 没有 collapse，`effective_ratio` 长期大于 $0.6$，empty rate 小于 $10\%$。

H1 弱成立：

- WT-LeWM 的 embedding-space rollout error 有改善，但 probe-based state error 改善较小。
- 或只在 PushT / Cube 其中一个任务上明显改善。

H1 不成立：

- WT-LeWM 只在训练 loss 上更低，但 long-horizon rollout 更差。
- 改善完全被 LeWM-param-matched baseline 抵消。
- tokens collapse 或长期被背景占用。

---

## 10. Planning 实验计划

### 10.1 实验目标

Planning 实验用于验证 H2：world tokens 是否能改善 goal-conditioned control。这个实验应直接复用 `eval.py` 的框架，因为 LeWM 已经把模型接入了 `stable_worldmodel` 的 CEM / MPC 规划流程。

### 10.2 实验设置

对每个训练好的模型，运行相同 evaluation episodes。需要至少包含：

- PushT：主要 planning 任务。
- Cube：3D object manipulation planning。
- TwoRoom：导航 sanity check。
- Reacher：连续控制 sanity check。

每个任务保持相同：

- `eval.num_eval`
- `goal_offset_steps`
- `eval_budget`
- CEM horizon
- action block
- random seed list

如果计算资源允许，每个模型至少用 $3$ 个训练 seeds，每个 seed 下用相同 evaluation episodes。

### 10.3 planning cost ablation

WT-LeWM 至少比较三种 cost：

global-only cost：

$$
C_g = \|\hat g_{t+H} - g_{\text{goal}}\|_2^2
$$

entity-only cost：

$$
C_e = d_{\text{set}}(\hat E_{t+H}, E_{\text{goal}})
$$

global+entity cost：

$$
C = C_g + \rho C_e
$$

需要扫描 $\rho$，例如：

$$
\rho \in \{0.1, 0.3, 1.0, 3.0\}
$$

这样可以判断 entity tokens 是否真的提供了 useful planning signal，而不是训练时有用、规划时无用。

### 10.4 记录指标

每个 episode 记录：

- success flag，如果环境提供成功判定；
- final distance to goal；
- normalized return 或 environment score；
- episode length；
- number of MPC replans；
- best candidate cost at each replanning step；
- chosen action cost vs actual progress；
- collision / constraint violation，如果环境提供；
- planning time per step；
- total evaluation time；
- CEM candidate count 和 effective candidates per second。

对于 PushT，建议额外记录：

- T-block center position error；
- T-block orientation error；
- agent-to-object contact frequency；
- goal coverage / overlap，如果环境提供；
- object progress over time。

对于 Cube，建议记录：

- cube position error；
- cube orientation error；
- target position error；
- grasp / contact success proxy，如果可获得。

### 10.5 可视化

Planning 实验必须保存视频，不只是数字。建议可视化：

1. 每个模型同一初始状态和同一 goal 的 rollout 视频。
2. MPC 每一步选择的 candidate rollout cost 曲线。
3. 实际 trajectory 和 goal trajectory 的 state-space 对比。
4. WT-LeWM 的 token masks overlaid on frames，观察规划过程中哪些 tokens 被目标 cost 激活。
5. per-token cost contribution，如果使用 entity-aware cost。
6. final distance 的 episode-level boxplot。
7. success rate 的 bootstrap confidence interval。

### 10.6 判断 H2 成立的标准

H2 强成立：

- 在 PushT 或 Cube 上，WT-LeWM global+entity cost 的 success rate 相比 LeWM-default 提升至少 $10\%$ absolute，或 final distance 降低至少 $15\%$。
- 相比 LeWM-param-matched 仍有稳定改善。
- planning latency 不超过 LeWM 的 $3\times$，且仍能完成相同 evaluation budget。
- 在 TwoRoom / Reacher 上不出现明显退化。

H2 弱成立：

- WT-LeWM 的 planning 成功率没有显著提升，但 final distance 或 object-specific metric 有改善。
- 或只在 object-specific cost / distractor setting 中改善明显。

H2 不成立：

- WT-LeWM prediction 更好但 planning 更差，说明 latent distance 不适合作为 cost。
- entity cost 导致规划被无关 token 干扰。
- planning latency 太高，导致实际控制不可用。

---

## 11. Token 质量与可解释性实验计划

### 11.1 实验目标

这个实验用于验证 H4：world tokens 是否涌现出可解释的实体绑定。需要强调，它不是主实验。mask 好看不是目标，但如果 tokens 完全无法对应任何实体、部件或动态区域，那么“world token”这个说法会变弱。

### 11.2 数据标注来源

如果环境能提供 ground-truth masks，应直接使用。如果不能，可以用 state-derived pseudo-labels：

- PushT：根据 simulator state 生成 T-block、agent、goal 区域的几何 mask。
- Cube：根据 object pose 和 camera projection 生成 cube projected mask，或者使用环境渲染 segmentation，如果可用。
- Reacher：根据 joint / link geometry 生成 arm link pseudo-mask。
- TwoRoom：用 agent position 生成 agent mask，用地图区域生成 room / wall mask。

如果这些 mask 暂时无法生成，可以先用弱指标：token attention centroid 与物体中心的距离。

### 11.3 记录指标

如果有 mask，记录：

- foreground Adjusted Rand Index，记作 FG-ARI；
- mean IoU；
- boundary F-score；
- token purity；
- token coverage；
- ID switch rate；
- track consistency；
- object-token assignment stability。

如果没有 mask，记录：

- token attention centroid 与 object center 的 L2 distance；
- token attention area 与 object bounding box 的 overlap；
- token trajectory 与 object trajectory 的 correlation；
- 最相关 token 的 state-probe $R^2$。

token centroid 可以定义为：

$$
c_t^k = \frac{\sum_i A_t^{i,k} u_i}{\epsilon + \sum_i A_t^{i,k}}
$$

其中 $u_i$ 是 patch $i$ 的图像坐标。若物体中心为 $o_t$，则定位误差为：

$$
D_t^k = \|c_t^k - o_t\|_2
$$

对每个物体取最接近 token：

$$
D_t^{\text{obj}} = \min_k \|c_t^k - o_t\|_2
$$

### 11.4 可视化

必须保存下列可视化：

1. token assignment masks overlay 到原视频上。
2. 每个 token 的 attention mask 随时间变化视频。
3. token centroid trajectory 与 object trajectory 叠加图。
4. token-object matching matrix heatmap。
5. token ID switch 的时间线。
6. failure cases，例如 token 被背景占用、两个物体合并、一个物体被切成太碎。

### 11.5 判断 H4 成立的标准

H4 强成立：

- WT-LeWM 的 token tracking stability 明显优于 appearance-clustering baseline。
- 在 PushT / Cube 中，关键 object 的 token centroid error 明显低于 patch baseline 或 appearance clustering。
- token ID switch rate 较低，遮挡或接触后仍能恢复主要 token identity。
- mask / centroid 指标与 prediction / planning 指标正相关。

H4 弱成立：

- tokens 不完全对齐语义 object，但能稳定追踪动态区域，例如 agent、目标物、接触区域。
- segmentation 指标一般，但 state-probe 和 planning 指标强。

H4 不成立：

- tokens 长期只分割背景纹理或颜色块。
- token assignments 看似好看，但与 prediction / planning 改善无关。
- recurrent tokenizer 仍然出现大量 identity switching。

---

## 12. Surprise 与物理异常实验计划

### 12.1 实验目标

这个实验用于验证 H3：WT-LeWM 是否能局部化物理异常，并区分 physical violation 和 visual nuisance。

LeWM 原始设计已经可以用 global prediction error 表示 surprise。WT-LeWM 的优势应该是 per-token surprise：不仅知道“异常发生了”，还知道“哪个 entity 或 relation 异常”。

### 12.2 构造异常类型

推荐构造以下异常：

Physical violation：

- object teleport：物体突然跳到不连续位置；
- impossible disappearance：未遮挡情况下物体消失；
- impossible penetration：物体穿过墙或其他物体；
- contact violation：agent 接触物体但物体完全不动，或没有接触物体却移动；
- support violation：支撑消失但物体悬空不落，若环境支持。

Visual nuisance：

- object color swap；
- background texture change；
- random lighting perturbation；
- small image noise；
- camera brightness / contrast shift。

关键是 physical violation 和 visual nuisance 的像素差异幅度可以相近，否则模型可能只是检测 pixel difference。最好记录 pixel-level difference 作为 control：

$$
D_{\text{pixel}} = \|x_{\text{normal}} - x_{\text{perturbed}}\|_2
$$

### 12.3 surprise 指标

global surprise：

$$
S_{\text{global}} = \|\hat g_{t+1} - g_{t+1}\|_2^2
$$

entity surprise：

$$
S_{\text{entity}} = d_{\text{set}}(\hat E_{t+1}, E_{t+1})
$$

per-token surprise：

$$
S^k = \|\hat e_{t+1}^k - e_{t+1}^{\pi(k)}\|_2^2
$$

记录：

- ROC-AUC：区分 normal vs physical violation；
- ROC-AUC：区分 physical violation vs visual nuisance；
- PR-AUC；
- surprise margin；
- physical-to-visual surprise ratio；
- perturbed-object localization Top-1 / Top-3；
- surprise 与 perturbation magnitude 的 Spearman correlation。

surprise margin 可定义为：

$$
M_{\text{phys}} = \mathbb{E}[S_{\text{phys}}] - \mathbb{E}[S_{\text{normal}}]
$$

physical-to-visual ratio：

$$
R_{\text{phys/vis}} = \frac{\mathbb{E}[S_{\text{phys}}]}{\mathbb{E}[S_{\text{visual}}] + \epsilon}
$$

### 12.4 可视化

必须可视化：

1. normal trajectory vs violation trajectory 的视频对比。
2. per-token surprise heatmap，横轴时间、纵轴 token id。
3. surprise overlay 到图像上，用 assignment mask 加权显示异常区域。
4. normal / physical / visual 三类 surprise 分布图。
5. ROC curve 和 PR curve。
6. 物理异常 magnitude 与 surprise 的 scatter plot。

### 12.5 判断 H3 成立的标准

H3 强成立：

- physical violation detection ROC-AUC 大于 $0.80$。
- physical vs visual nuisance 的 ROC-AUC 大于 $0.70$。
- $R_{\text{phys/vis}} > 1.5$，说明模型对物理异常比对纯视觉扰动更敏感。
- perturbed-object localization Top-1 大于 $60\%$，Top-3 大于 $85\%$。
- LeWM-global surprise 可以检测异常但不能定位，而 WT-LeWM 可以定位到 token。

H3 弱成立：

- global / entity surprise 能区分 physical violation，但定位准确率一般。
- 对 teleport 敏感，但对 contact violation 不敏感。

H3 不成立：

- surprise 主要由 pixel difference 驱动，visual nuisance 和 physical violation 无法区分。
- per-token surprise 与实际被扰动物体无关。
- WT-LeWM 不比 LeWM-global surprise 更有信息量。

---

## 13. Intervention 与 interaction reasoning 实验计划

### 13.1 实验目标

这个实验用于验证 H5：token-level intervention 是否能增强 interaction reasoning。

核心思想是：如果 token $i$ 对 token $j$ 的未来有因果影响，那么 mask 掉 token $i$ 后，预测 token $j$ 的误差应该上升。这个实验不声称发现严格因果，只是测量 learned latent influence。

### 13.2 实验设置

选择 interaction-rich trajectories，例如：

- PushT 中 agent 接触并推动 T-block 的片段；
- Cube 中 gripper 接触 cube 的片段；
- collision / support 诊断环境中的接触片段；
- no-contact 片段作为负样本。

对每个时间步，逐个 mask 当前 tokens：

$$
S_t^{\setminus i} = \{e_t^1, \ldots, e_{\text{mask}}, \ldots, e_t^K\}
$$

然后预测下一步：

$$
\hat S_{t+1}^{\setminus i} = P(S_{\leq t}^{\setminus i}, a_{\leq t})
$$

定义 influence score：

$$
\Delta_{i \rightarrow j} = \|\hat e_{t+1,j}^{\setminus i} - e_{t+1,j}\|_2^2 - \|\hat e_{t+1,j} - e_{t+1,j}\|_2^2
$$

如果 token $i$ 是 agent / hand，token $j$ 是 object，那么接触时 $\Delta_{i \rightarrow j}$ 应该上升。

### 13.3 记录指标

- influence matrix $\Delta \in \mathbb{R}^{K \times K}$；
- contact vs no-contact 的 influence difference；
- influence graph 与 ground-truth contact graph 的 ROC-AUC，如果 contact graph 可得；
- top influencing token 是否对应 agent / hand；
- token masking 后 planning cost 是否变化；
- intervention loss ablation 对这些指标的影响。

### 13.4 可视化

1. 每个时间步的 influence matrix heatmap。
2. contact event 前后 influence score 的时间曲线。
3. token mask overlay 与 influence graph 叠加。
4. agent-token 到 object-token influence 的分布图。
5. no-intervention-loss vs with-intervention-loss 的对比图。

### 13.5 判断 H5 成立的标准

H5 强成立：

- 加入 intervention loss 后，contact graph AUC 提升至少 $10\%$ relative。
- contact 时 agent-to-object influence 显著高于 no-contact，bootstrap 95% CI 不跨 $0$。
- intervention model 在 object-specific planning 或 physical violation localization 上有稳定改善。

H5 弱成立：

- influence score 与 contact 有相关性，但提升主要体现在诊断集，不明显改善 planning。

H5 不成立：

- mask 任意 token 都造成类似误差，说明 tokens 没有明确功能分工。
- influence graph 与实际接触无关。
- intervention loss 只增加训练难度，不改善任何下游指标。

---

## 14. Robustness、OOD 与 scaling 实验计划

### 14.1 实验目标

这些实验不是第一优先级，但对证明“world tokens 是可扩展空间智能表征”很重要。目标是检查 WT-LeWM 是否比 global LeWM 更能处理 distractors、object count 变化、颜色变化和数据规模变化。

### 14.2 OOD object / distractor 实验

在测试时加入训练中较少出现或未出现的 distractors，或者改变目标无关区域。记录：

- planning success drop；
- final distance drop；
- token assignment 是否给 distractor 单独 token；
- goal-relevant token 是否保持稳定；
- surprise 是否错误集中到 distractor。

判断标准：WT-LeWM 的 performance drop 应小于 global LeWM，或者至少 surprise / token visualization 显示 distractor 被局部吸收，而不是污染整个 global state。

### 14.3 visual shift 实验

改变颜色、背景、亮度、纹理。记录：

- prediction error increase；
- planning success drop；
- token-object tracking stability；
- physical surprise vs visual surprise ratio。

理想情况是 WT-LeWM 对 visual shift 有一定鲁棒性，因为 tokens 被 dynamics 塑造，而不是纯 appearance。

### 14.4 data scaling 实验

使用不同训练数据比例：

$$
\{10\%, 25\%, 50\%, 100\%\}
$$

记录 prediction、planning、token quality 随数据量变化的曲线。若 WT-LeWM 是一个更好的 state factorization，它可能在低数据下更有归纳偏置，也可能在高数据下优势更明显。两种结果都可以解释，但必须记录。

### 14.5 token number scaling 实验

扫描：

$$
K \in \{4, 6, 8, 12, 16\}
$$

记录：

- prediction error；
- planning success；
- effective token usage；
- empty token rate；
- compute cost；
- token quality。

理想情况下，性能应随 $K$ 增长到某个点后饱和，而不是 token 越多越 collapse。如果 $K$ 太小，多个实体会被合并；如果 $K$ 太大，会出现空 token 或 token fragmentation。

---

## 15. 实验记录与日志规范

为了让实验结论可信，每次训练和评估都必须保存足够信息。建议每个 run 保存以下内容。

### 15.1 配置与版本

- git commit hash，如果纳入版本管理；
- model type：LeWM / WT-LeWM-Lite / WT-LeWM-Recurrent / WT-LeWM-Intervention；
- dataset name；
- train split seed；
- model seed；
- image size；
- patch size；
- $K$；
- embed dim；
- predictor depth；
- loss weights：$\lambda, \eta, \beta, \rho$；
- parameter count；
- training budget；
- hardware info。

### 15.2 训练日志

必须保存：

- loss curves；
- token usage curves；
- embedding health curves；
- validation rollout curves；
- periodic token mask videos；
- checkpoint；
- final config yaml；
- training time。

### 15.3 评估日志

每个 evaluation episode 保存：

- initial frame；
- goal frame；
- final frame；
- full rollout video；
- selected actions；
- planned candidate costs；
- success / failure；
- final distance；
- per-step prediction cost；
- per-token surprise；
- token overlay video。

### 15.4 统计报告

每个主要表格应报告：

- mean；
- standard error；
- bootstrap 95% confidence interval；
- number of seeds；
- number of evaluation episodes；
- parameter count；
- planning latency。

不要只报告最好的 seed。所有结论应基于多 seed 和固定 evaluation episodes。

---

## 16. 关键可视化清单

为了判断模型是否真的学到 world tokens，建议每个主要实验至少产出以下图。

### 16.1 训练过程图

- total loss / pred loss / SIGReg loss 曲线；
- entity pred loss 和 global pred loss 分开曲线；
- token effective number 曲线；
- empty token rate 曲线；
- assignment entropy 曲线；
- embedding effective rank 曲线；
- covariance eigenvalue spectrum。

### 16.2 token 可解释性图

- token masks overlay 到视频；
- 每个 token 单独显示的视频；
- token centroid trajectory；
- token-object matching heatmap；
- token ID switch timeline；
- failure cases gallery。

### 16.3 预测与 rollout 图

- long-horizon error vs horizon；
- predicted state trajectory vs true trajectory；
- latent PCA trajectory；
- per-token prediction error heatmap；
- rollout uncertainty / error accumulation。

### 16.4 planning 图

- success rate bar plot with confidence intervals；
- final distance boxplot；
- planning cost over MPC steps；
- action candidate cost distribution；
- planning videos；
- entity cost contribution over time。

### 16.5 surprise / intervention 图

- surprise distribution for normal / physical / visual；
- ROC / PR curves；
- per-token surprise heatmap；
- surprise overlay on image；
- influence matrix heatmap；
- contact event influence timeline。

---

## 17. 初步实验顺序

第一阶段应非常克制：先复现、再最小改造、再增加复杂性。

### 17.1 Stage A：LeWM baseline 复现

先在 PushT 上跑原始 LeWM。确认训练、checkpoint、eval 和 videos 都能正常产生。然后再跑 Cube。如果 PushT baseline 没有跑通，不要开始 WT-LeWM。

这个阶段的完成标准：

- 原始 LeWM 训练 loss 稳定下降；
- SIGReg loss 不爆炸；
- eval.py 能完成 planning；
- 保存 baseline metrics 和 videos；
- 建立日志模板。

### 17.2 Stage B：WT-LeWM-Lite on PushT

在 PushT 上实现最小 world-token 版本。只使用：

$$
L = L_{\text{global-pred}} + L_{\text{entity-pred}} + \lambda L_{\text{SIGReg}} + \beta L_{\text{balance}}
$$

不加 intervention，不加 relation。先验证 token usage、prediction 和 planning 是否稳定。

这个阶段的完成标准：

- tokens 不 collapse；
- validation entity prediction loss 稳定；
- planning 能跑通；
- token overlay 视频可解释；
- 与 LeWM baseline 有初步比较。

### 17.3 Stage C：WT-LeWM-Lite on Cube and TwoRoom

如果 PushT 有初步积极结果，再跑 Cube 和 TwoRoom。Cube 用来检查 3D manipulation，TwoRoom 用来检查不会在简单导航上明显退化。

这个阶段的重点不是调到最好，而是判断方法是否跨任务稳定。

### 17.4 Stage D：加入 recurrent tokenizer

在 PushT 上加入 temporal memory。重点比较：

- token ID switch rate；
-遮挡或接触时 token 是否稳定；
- long-horizon rollout 是否改善；
- planning 是否更稳定。

如果 recurrent tokenizer 增加训练不稳定，可以先冻结部分 tokenizer 或降低 recurrent 更新强度，但最终目标应该是端到端训练。

### 17.5 Stage E：surprise diagnostic

构造 physical violation 和 visual nuisance evaluation。先不训练新模型，只评估 LeWM、WT-LeWM-Lite 和 WT-LeWM-Recurrent。

这个阶段可以非常清楚地展示 WT-LeWM 相比 global LeWM 的优势：global LeWM 只能给出整帧 surprise，而 WT-LeWM 可以给出 per-token surprise。

### 17.6 Stage F：intervention loss

最后加入 intervention loss，评估 contact / influence / object-specific planning。只有当 WT-LeWM-Lite 和 Recurrent 已经稳定时，才进入这一阶段。

---

## 18. 风险与失败判据

这个研究方向有潜力，但也有清晰风险。实验计划必须能识别失败，而不是只寻找正结果。

### 18.1 风险一：tokens 只是视觉聚类

如果 tokens 主要按颜色、纹理、背景区域分配，它们可能在 mask 可视化上看起来还不错，但对 prediction / planning 没有帮助。

识别方式：appearance-clustering baseline 与 WT-LeWM 表现接近，或者 visual nuisance surprise 远高于 physical surprise。

应对方式：减少 RGB / appearance 相关目标，不引入重建损失；加强 latent prediction、intervention 和 dynamics-based evaluation。

### 18.2 风险二：tokens collapse 或被背景占用

如果 $K$ 个 tokens 只有一两个被使用，或者大部分 tokens 都在背景上，world-token 假设无法验证。

识别方式：`effective_ratio < 0.5`，empty rate 高，token cosine similarity 高，mask overlay 显示背景占用。

应对方式：加入 background token、轻量 balance、调整 $K$、使用 recurrent tokenizer、降低 entity loss 权重或改进 tokenizer 初始化。

### 18.3 风险三：prediction 改善但 planning 不改善

这说明 latent distance 不适合 goal cost，或者 entity matching 在 planning 中不稳定。

识别方式：validation rollout error 下降，但 eval success / final distance 不升反降。

应对方式：比较 global-only、entity-only、global+entity cost；引入 object-specific cost；用 state-probe calibration 检查 latent distance 与真实 goal distance 的相关性。

### 18.4 风险四：性能提升来自参数量而不是结构

识别方式：LeWM-param-matched 达到相同改善。

应对方式：报告参数量、计算量、param-matched baseline；如果 WT-LeWM 在 surprise localization 或 object-specific planning 上仍独有优势，则结构仍有价值。

### 18.5 风险五：intervention loss 增加训练难度

如果 intervention loss 太早加入，可能导致训练不稳定或 tokens 学不到基础动态。

应对方式：分阶段训练；先不用 intervention；后续小权重加入；只在 validation 诊断中评估 token masking，不一定加入训练。

---

## 19. 最终如何判断这个研究方向值得继续

建议用一个四条件标准来判断。

第一，WT-LeWM 必须稳定训练。tokens 不能 collapse，loss 不能爆炸，planning 接口必须能跑。

第二，WT-LeWM 必须在至少一个 interaction-rich task 上带来明确收益。这个收益可以是 long-horizon prediction、planning success、object-specific goal 或 surprise localization，但不能只是在 mask 可视化上好看。

第三，WT-LeWM 必须展示 global LeWM 做不到的能力。最有力的例子是 per-token physical surprise localization 和 influence graph。如果只是整体 score 略高，贡献会不够清晰。

第四，WT-LeWM 的收益不能完全被 param-matched global LeWM 或 patch-token baseline 解释。否则说明方法的核心不是 world tokenization。

如果以上四点满足，这个方向就值得继续推进到 relation tokens、passive video pretraining 和更大规模空间智能表征。

---

## 20. 预计第一篇工作可以主打的贡献

如果初步实验成功，论文贡献可以表述为以下三点。

第一，提出 world-tokenized JEPA world model，把 LeWM 的单一 global latent 扩展为从 pixels 中端到端发现的 entity-level world tokens。

第二，提出 dynamics-shaped tokenizer：tokenizer 不是用 segmentation supervision 或 RGB reconstruction 训练，而是由 latent future prediction、SIGReg anti-collapse 和轻量 token usage regularization 共同塑造。

第三，证明 world tokens 在 interaction-rich control 中带来更好的 long-horizon prediction / planning，并能通过 per-token surprise 局部化 physical violations。

最核心的研究主张可以写成：

> **The tokenizer is not trained to segment objects; it is trained to make dynamics simple.**

中文是：

> **tokenizer 不是为了分割物体而训练的，而是为了让世界动力学变简单而训练的。**

这句话能把本方法和普通 video segmentation、Slot Attention reconstruction、global LeWM 区分开来。

---

## 21. 简短结论

基于当前 LeWM 代码，最自然的实现方向是：保留 LeWM 的端到端 JEPA 训练框架、SIGReg 稳定机制和 MPC planning 接口，但把 `encode()` 中的 CLS-only global embedding 改造成 patch-aware world tokenizer，让模型输出 global token 加一组 entity tokens。训练时用 shifted latent prediction 预测未来 tokens，用 SIGReg 防止 collapse，用轻量 token usage 防止空 slot。评估时用 global+entity set distance 替换原始 final latent MSE，并增加 per-token surprise 和 influence diagnostics。

这个方案的实验不能只证明“mask 看起来像物体”，而要围绕更强的假设展开：**好的 world tokens 应该让未来预测更简单，让规划更局部，让物理异常更可定位，让交互影响更可测。**

如果 WT-LeWM 在 PushT / Cube 这类交互任务上实现了更好的 long-horizon rollout、goal-conditioned planning 和 physical surprise localization，同时保持训练稳定，那么这个方向就从“视频 pixel clustering”升级成了一个真正有研究价值的 spatial intelligence tokenizer 方案。
