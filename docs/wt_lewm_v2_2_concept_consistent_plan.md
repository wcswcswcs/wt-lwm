# WT-LeWM v2.2：Concept-Consistent Slots for Planning 的完整方案与实验计划

## 0. 这版 v2.2 要解决什么问题

WT-LeWM v2.2 的核心目标不是继续堆更多 slots，也不是继续沿用普通 Slot Attention 的“无序对象集合”假设，而是把模型状态明确设计成一组**概念一致的世界状态变量**：一个 global token 加上一组固定 index 的 concept slots。这里的“固定”不是指 slot 固定看图像中的某个空间位置，而是指同一个 slot index 在当前帧、下一帧、goal image、rollout 和 planning cost 里都对应同一个语义/动力学概念。

我们希望模型最终学习到类似下面这样的状态结构：

```text
slot0: 某个稳定概念通道，例如 pusher / agent / tool-like object
slot1: 某个稳定概念通道，例如 T-block / pushed object
slot2: 某个稳定概念通道，例如 goal / target marker / task-relevant small object
slot3: 某个稳定概念通道，例如 obstacle / secondary object
register slots: background / residual / non-planning information
```

这些概念的名字不需要人为指定，模型可以自己决定 slot0 最终表示什么。真正重要的是：一旦模型学出某种分工，**slot0 必须一直是 slot0 的概念，slot1 必须一直是 slot1 的概念**。如果同一个 index 的 slot 在不同帧、不同样本或 goal encoding 中随意交换概念，那么 same-index slot loss、gate prediction、slot planning cost 都会变成噪声。

当前 v2.1 的主要问题是：模型内部已经有很多地方默认 slot index 有意义，但 tokenizer/gate/decoder/planning cost 又没有真正保证这个假设成立。比如 predictor 里有 slot position embedding，训练里有 same-index slot loss 和 gate next loss，但 planning cost 仍然使用 Chamfer 这样的 set matching；同时 gate 只根据 slot content、occupancy 和 entropy 预测，并不知道“这是第几个概念通道”。这导致模型目标混乱：一部分模块把 slots 当有序状态变量，另一部分模块又把 slots 当无序集合。

v2.2 的核心修正是：**完全转向 concept-consistent slots**。Slot Attention 可以继续作为一个实现模块，但它不再是普通 permutation-equivariant Slot Attention；它会被 concept identity embedding、deterministic initialization、fixed-index losses、gate-aware decoder 和 same-index planning cost 改造成一个面向 planning 的 anchored object-file 系统。

---

## 1. 当前实现中需要被 v2.2 修正的关键问题

当前 `JointAdaptiveWTJEPA` 已经比 v1 更接近我们想要的方向：它使用 trainable encoder，提取 CLS 和 patch features；patch features 经过 adaptive temporal slot tokenizer 得到 slots、assignment 和 object gates；global token 由 CLS、object pool、register pool 融合得到；decoder 从 global token 和 slots 解码当前 patch feature map；predictor 预测下一帧 global token 和 slots；训练里包含 global next、slot next、slot Chamfer、patch current、patch next、delta patch、gate next、adaptive count、duplicate loss 和 global/slot/joint SIGReg。

但是这里有几个结构性不一致必须修。

第一，`gate_next_loss` 默认按相同 slot index 预测下一帧 gate：

$$
\hat{m}_{t+1}^k \rightarrow m_{t+1}^k
$$

这个 loss 只有在 slot $k$ 的概念跨帧稳定时才合理。如果 slot index 会交换，比如 $t$ 时刻 slot0 是 T-block，$t+1$ 时刻 slot0 变成 pusher，那么 `gate_next_loss` 会直接把错误标签监督给 predictor。因此 v2.2 必须先让 slot index 本身成为稳定概念通道，否则 gate prediction 没有意义。

第二，当前训练同时用了 same-index `slot_next_loss` 和 set-level `slot_chamfer_loss`。这两个目标背后的假设不同。Same-index loss 假设 slot index 有语义：

$$
\hat{s}_{t+1}^k \leftrightarrow s_{t+1}^k
$$

Chamfer loss 则假设 slots 是无序集合：

$$
\{\hat{s}_{t+1}^1, \dots, \hat{s}_{t+1}^K\}
\leftrightarrow
\{s_{t+1}^1, \dots, s_{t+1}^K\}
$$

v2.2 要明确放弃“Chamfer 是主目标”的做法。Chamfer 可以保留为诊断指标，最多早期小权重辅助稳定，但不能再作为主规划 cost 或主 slot dynamics loss。否则模型会继续逃避 slot identity 问题。

第三，当前 adaptive gate 的输入没有显式 slot identity。gate MLP 输入大致是：

$$
[s_t^k, o_t^k, h_t^k]
$$

其中 $o_t^k$ 是 occupancy，$h_t^k$ 是 assignment entropy。这样 gate 只知道“这个 slot 当前长什么样”，不知道“这是第几个概念通道”。如果两个 slots 交换内容，gate 模块无法分辨这是正常变化还是 identity switch。v2.2 要让 gate 看到 slot identity：

$$
m_t^k = G(s_t^k, c^k, o_t^k, h_t^k)
$$

其中 $c^k$ 是第 $k$ 个 concept identity embedding。

第四，当前 decoder 也没有显式 slot identity。decoder 从 global token、slot content 和 patch position 解码 patch feature map，但它并不知道 slot0 和 slot1 应该承担不同概念角色。这样 decoder 对 slot permutation 不够敏感，可能允许 slots 交换后仍然重建成功。v2.2 要把 slot identity 注入 decoder：

$$
u_{t,i,k} = s_t^k + p_i + b(g_t) + \lambda_c c^k
$$

这样 decoder mask 和 feature proposal 都被固定概念通道约束。

第五，当前 planning cost 在 `JointAdaptiveWTJEPA.criterion()` 中仍然对 object slots 使用 Chamfer。v2.2 的 planning state 是有序的：

$$
Y_t = [g_t, s_t^1, \dots, s_t^{K_{\max}}]
$$

因此 planning cost 也应该是 same-index、gate-weighted 的：

$$
C_{\text{slot}} =
\frac{
\sum_k \alpha_k \|\hat{s}_T^k - s_{\text{goal}}^k\|_2^2
}{
\sum_k \alpha_k + \epsilon
}
$$

其中 $\alpha_k$ 可以取 $m_{\text{goal}}^k$ 或 $\hat{m}_T^k m_{\text{goal}}^k$。Chamfer 只能作为对照实验，而不是默认 cost。

---

## 2. v2.2 的核心假设

v2.2 的研究假设可以写成一句话：

> A planning-useful object-centric world model should learn concept-consistent slots: fixed-index latent state variables whose active gates, dynamics, dense patch-map decoding, SIGReg regularization, and planning cost all refer to the same concept channel.

中文说就是：

> 一个适合 planning 的 object-centric world model，不应该只学一组无序 slots，而应该学一组固定概念通道。每个通道可以 active/inactive，可以移动，可以被 action 改变，但同一个 index 在时间和 goal 中必须代表同一个概念。

这和原版 Slot Attention 的哲学不同。原版 Slot Attention 强调 permutation equivariance，slot 集合的顺序没有意义。但对于 world model 和 planning，状态变量的 index 稳定性非常重要。因为 predictor、gate、decoder、planner 都需要知道：第 $k$ 个 latent 变量到底在预测什么。

因此 v2.2 的目标不是“让 Slot Attention 保持原教旨无序集合”，而是把 slot 从“无序对象容器”改造成“anchored concept file”。

---

## 3. 模型总体结构

v2.2 的状态表示为：

$$
Y_t = [g_t, s_t^1, s_t^2, \dots, s_t^{K_o}, r_t^1, \dots, r_t^{K_r}]
$$

其中：

- $g_t$ 是 global planning token；
- $s_t^k$ 是第 $k$ 个 object concept slot；
- $r_t^j$ 是第 $j$ 个 register/background/residual slot；
- $K_o$ 是最大 object concept slots 数量；
- $K_r$ 是 register slots 数量；
- 每个 object slot 有一个 active gate $m_t^k \in [0,1]$；
- register slots 默认 always-on，但不直接进入 object slot planning cost。

输入图像先经过 trainable ViT encoder：

$$
(g_t^{\text{cls}}, P_t) = E_\theta(x_t)
$$

其中 $P_t \in \mathbb{R}^{N \times D_p}$ 是 patch feature map。patch features 经过 projector：

$$
Z_t = W_p(P_t)
$$

然后 concept-consistent tokenizer 产生 slots：

$$
S_t, R_t, A_t, m_t = Q_\phi(Z_t, S_{t-1}, C)
$$

其中 $C = \{c^1, \dots, c^{K_o + K_r}\}$ 是固定 slot identity embeddings。global token 不再是纯 CLS，而是由 CLS 和 slots 共同融合：

$$
g_t = g_t^{\text{cls}} + F_\omega(g_t^{\text{cls}}, \text{Pool}(S_t, m_t), \text{Pool}(R_t))
$$

最终 predictor 预测下一步完整状态：

$$
\hat{Y}_{t+1} = P_\psi(Y_{\leq t}, a_{\leq t})
$$

也就是同时预测下一帧 global token 和所有 concept slots。

同时，gate predictor 预测下一帧 object gate：

$$
\hat{m}_{t+1}^k = G_\eta(\hat{s}_{t+1}^k, c^k)
$$

decoder 从当前 tokens 和预测 tokens 解码 dense patch feature map：

$$
D_\rho(g_t, S_t, R_t, m_t) \rightarrow \tilde{P}_t, \widetilde{\Delta P}_t, M_t
$$

$$
D_\rho(\hat{g}_{t+1}, \hat{S}_{t+1}, \hat{R}_{t+1}, \hat{m}_{t+1}) \rightarrow \hat{P}_{t+1}, \widehat{\Delta P}_{t+1}, \hat{M}_{t+1}
$$

这里 $M_t$ 是 decoder masks，用于可视化和 slot 责任分配。

---

## 4. Concept-consistent tokenizer 设计

v2.2 的 tokenizer 不必严格叫 Slot Attention。它可以继承 Slot Attention 的 iterative attention + GRU update 形式，但必须加入 concept identity anchoring。

每个 slot 有一个固定 concept identity embedding：

$$
c^k \in \mathbb{R}^{D_s}
$$

初始化时，第 $k$ 个 slot 使用确定性初始化：

$$
s_0^k = \mu^k + \lambda_c c^k
$$

这里不要使用随机 slot initialization。随机 init 会破坏我们想要的固定 index 语义。训练早期尤其要禁用随机初始化，后续若要增强鲁棒性，也只能加入很小的 dropout-style perturbation，而不是原版 Slot Attention 那种高方差采样。

在每一帧 refine 时，slot query 使用 slot content 和 identity：

$$
q_t^k = W_q \text{LN}(s_{t-1}^k + \lambda_c c^k)
$$

patch keys 和 values 为：

$$
k_t^i = W_k z_t^i
$$

$$
v_t^i = W_v z_t^i
$$

attention logits：

$$
\ell_{t,k,i} = \frac{q_t^k \cdot k_t^i}{\sqrt{D_s}} \cdot \alpha
$$

如果 object gate 已知或来自 coarse pass，可以对 inactive object slots 加 mask：

$$
\ell_{t,k,i} \leftarrow \ell_{t,k,i} + \log(m_t^k + \epsilon)
$$

attention 仍然在 slot 维度竞争：

$$
A_{t,i,k} = \text{softmax}_k(\ell_{t,k,i})
$$

slot update 通过 GRU：

$$
u_t^k = \sum_i \bar{A}_{t,k,i} v_t^i
$$

$$
s_t^k = \text{GRU}(u_t^k, s_{t-1}^k)
$$

再接 MLP residual：

$$
s_t^k \leftarrow s_t^k + \text{MLP}(\text{LN}(s_t^k))
$$

和普通 Slot Attention 不同的是，$c^k$ 始终参与 query、gate、decoder 和 predictor。这样第 $k$ 个 slot 不只是一个可交换容器，而是一个固定概念通道。

---

## 5. 自适应 slot 数：active gate 的设计

v2.2 不再试图找到一个固定最优 slot 数。我们设置一个最大候选 object slot 数 $K_o$，例如 $K_o=4$ 或 $K_o=6$，再用 gate 决定每个样本、每一帧、每个 concept slot 是否 active。

每个 object slot 的 gate 由 slot content、slot identity、occupancy 和 entropy 决定：

$$
m_t^k = \sigma(G_\eta(s_t^k, c^k, o_t^k, h_t^k))
$$

其中：

$$
o_t^k = \frac{1}{N} \sum_i A_{t,i,k}
$$

$$
h_t^k = - \frac{1}{N} \sum_i A_{t,i,k}\log(A_{t,i,k}+\epsilon)
$$

训练时可以使用 straight-through gate：

$$
\tilde{m}_t^k = \text{ST}(m_t^k)
$$

用于 decoder masking 和 slot pooling；同时保留 soft $m_t^k$ 用于 loss 和 logging。

v2.2 的 gate 设计要吸收 AdaSlot 的思想：不要预先固定每张图必须使用多少 slots，而是从候选 slots 中选择 active slots，并用 masked decoder 抑制未选中的 slots。AdaSlot 的核心是通过 discrete slot sampling 和 masked decoder 动态决定 slot 数；v2.2 借鉴这个机制，但不完全照搬，因为我们的 slots 还必须是 concept-consistent，并且要服务于 dynamics 和 planning。

同时也要避免一个常见问题：如果只给 count penalty，模型可能为了少用 slots 而牺牲 reconstruction；如果只给 reconstruction，模型可能 greedily 开启所有 slots。因此 v2.2 的 adaptive loss 要比较温和，不强制每张图用固定数量，也不允许所有 slots 永远 active。

active count loss 设计为：

$$
L_{\text{count}} = \mathbb{E}_{b,t}\left[\sum_k m_{b,t}^k\right]
$$

这是一个稀疏性压力，权重必须很小。为了避免所有 slots 都关掉，需要配合 decoder loss、slot next loss、patch next loss 和 minimum-active diagnostic。必要时可加一个软下界：

$$
L_{\text{min-active}} = \mathbb{E}_{b,t}\left[\max(0, K_{\min} - \sum_k m_{b,t}^k)^2\right]
$$

但这个 loss 只建议作为调试工具，而不是默认强约束。

Duplicate loss 用于防止多个 active slots 表示同一个概念：

$$
L_{\text{dup}} =
\frac{
\sum_{k \neq l} m^k m^l \max(0, \cos(s^k, s^l) - \rho)^2
}{
\sum_{k \neq l} m^k m^l + \epsilon
}
$$

这个 loss 只惩罚 active object slots，不惩罚 register slots。

---

## 6. Predictor：预测 global、slots 和 gates

v2.2 的 predictor 输入是完整 world state：

$$
Y_t = [g_t, s_t^1, \dots, s_t^{K_o}, r_t^1, \dots, r_t^{K_r}]
$$

它输出下一帧：

$$
\hat{Y}_{t+1} = [\hat{g}_{t+1}, \hat{s}_{t+1}^1, \dots, \hat{s}_{t+1}^{K_o}, \hat{r}_{t+1}^1, \dots, \hat{r}_{t+1}^{K_r}]
$$

Predictor 要保留 fixed slot identity。对于第 $k$ 个 slot，输入 token 加上同一套 concept identity embedding：

$$
y_t^k \leftarrow y_t^k + c^k
$$

这里 $g_t$ 可以有自己的 global identity embedding $c^g$。时间维度使用 causal prediction，帧内 token 可以通过 relation/set mixer 交互，但同一帧内不应该因为 index 顺序而产生伪因果关系。

推荐 predictor 结构是 factorized predictor：

1. 每一帧内部进行 token mixing，让 global、object slots、register slots 交换信息；
2. 每个 concept channel 沿时间做 action-conditioned temporal prediction；
3. 输出完整下一步 tokens；
4. gate head 从 predicted object slots 和 concept identity 预测下一帧 gates。

帧内 token mixer 不应该只是 mean context。mean context 简单但太弱，不能显式建模 pusher 和 T-block 的接触。v2.2 的主版本建议用同帧 self-attention 或轻量 relation transformer：

$$
R_t^{k,l} = \text{MLP}(s_t^k, s_t^l, c^k, c^l)
$$

或者直接用 Set Transformer over $[g_t, S_t, R_t]$。如果显存不够，先保留 mean-context mixer作为 MVP，但实验中必须做 ablation：mean-context vs same-frame self-attention。

---

## 7. Decoder：从 predicted global+slots 解码 patch feature map

v2.2 的 decoder 不是为了生成好看的 RGB，而是为了让 predicted world state 能解释下一帧 dense patch feature map。它必须接在 predictor 后面，而不是只重建当前 encoded slots。

对每个 patch $i$、每个 slot $k$，构造 decoder input：

$$
u_{t,i,k} = s_t^k + p_i + b(g_t) + \lambda_c c^k
$$

其中：

- $p_i$ 是 patch position embedding；
- $b(g_t)$ 是 global token 经过小 MLP 得到的 bias；
- $c^k$ 是 slot identity embedding；
- $\lambda_c$ 控制 identity 注入强度。

decoder 输出三项：

$$
[F_{t,i,k}, \Delta F_{t,i,k}, \ell_{t,i,k}] = D_\rho(u_{t,i,k})
$$

其中：

- $F_{t,i,k}$ 是 slot $k$ 对 patch $i$ 的 absolute feature proposal；
- $\Delta F_{t,i,k}$ 是 slot $k$ 对 patch $i$ 的 delta feature proposal；
- $\ell_{t,i,k}$ 是 mask logit。

active gate 参与 mask：

$$
\bar{\ell}_{t,i,k} = \ell_{t,i,k} + \log(m_t^k + \epsilon)
$$

register slots 的 gate 默认为 1。mask：

$$
M_{t,i,k} = \text{softmax}_k(\bar{\ell}_{t,i,k})
$$

absolute feature map：

$$
\hat{P}_{t,i} = \sum_k M_{t,i,k} F_{t,i,k}
$$

delta feature map：

$$
\widehat{\Delta P}_{t,i} = \sum_k M_{t,i,k} \Delta F_{t,i,k}
$$

对于下一帧预测，使用 predicted tokens：

$$
(\hat{g}_{t+1}, \hat{S}_{t+1}, \hat{m}_{t+1}) \rightarrow \hat{P}_{t+1}, \widehat{\Delta P}_{t+1}, \hat{M}_{t+1}
$$

这一步非常关键，因为它使得 predictor 不只是预测 latent token，还必须预测一个能解释下一帧 dense feature map 的 world state。

Decoder 不能太强。它必须受到以下限制：

- global bias scale 要小，例如 $0.05$ 到 $0.1$；
- position embedding 可以有 dropout 或 norm 限制，避免 position-only shortcut；
- decoder MLP 不要太深；
- 必须做 pos-only reconstruction test；
- 必须做 slot-shuffle reconstruction test；
- 必须同时可视化 tokenizer assignment 和 decoder masks。

---

## 8. Patch feature loss：focal-style regression

Patch feature map 大部分区域通常相似。如果用普通 MSE，模型很容易把大面积背景拟合好，却忽略 pusher、T-block、目标点、接触边界这些极小但对 planning 很关键的区域。因此 v2.2 的 patch decoder loss 要使用 focal-style patch regression。

每个 patch 的误差为：

$$
e_i = \|\hat{P}_i - \text{sg}(P_i)\|_2^2
$$

或者使用 SmoothL1：

$$
\rho_i = \text{SmoothL1}(\hat{P}_i, \text{sg}(P_i))
$$

权重由三部分组成。

### 8.1 change-aware weight

强调发生变化的区域：

$$
d_i^{\text{chg}} = \|P_{t+1,i} - P_{t,i}\|_2^2
$$

$$
w_i^{\text{chg}} = 1 + \alpha_{\text{chg}} \left(\frac{d_i^{\text{chg}}}{\frac{1}{N}\sum_j d_j^{\text{chg}} + \epsilon}\right)^{\gamma_{\text{chg}}}
$$

### 8.2 hard-patch weight

强调当前预测错的区域：

$$
w_i^{\text{hard}} = 1 + \alpha_{\text{hard}} \left(\frac{\text{sg}(e_i)}{\frac{1}{N}\sum_j \text{sg}(e_j) + \epsilon}\right)^{\gamma_{\text{hard}}}
$$

这里 $e_i$ 必须 stop-gradient，否则模型可能通过改变误差来操纵权重。

### 8.3 rarity weight

强调小但特殊的区域：

$$
d_i^{\text{rarity}} = \|P_i - \bar{P}\|_2^2
$$

$$
\bar{P} = \frac{1}{N}\sum_i P_i
$$

$$
w_i^{\text{rarity}} = 1 + \alpha_{\text{rarity}} \left(\frac{d_i^{\text{rarity}}}{\frac{1}{N}\sum_j d_j^{\text{rarity}} + \epsilon}\right)^{\gamma_{\text{rarity}}}
$$

最终权重：

$$
w_i = \text{clip}(w_i^{\text{chg}} w_i^{\text{hard}} w_i^{\text{rarity}}, 1, w_{\max})
$$

focal patch loss：

$$
L_{\text{patch-focal}} = \frac{\sum_i w_i \rho_i}{\sum_i w_i + \epsilon}
$$

v2.2 中需要至少三种 patch loss：

当前帧 reconstruction：

$$
L_{\text{patch-cur}} = L_{\text{patch-focal}}(D(g_t, S_t), \text{sg}(P_t))
$$

下一帧 prediction reconstruction：

$$
L_{\text{patch-next}} = L_{\text{patch-focal}}(D(\hat{g}_{t+1}, \hat{S}_{t+1}), \text{sg}(P_{t+1}))
$$

delta patch prediction：

$$
L_{\Delta} = L_{\text{patch-focal}}(\widehat{\Delta P}_{t+1}, \text{sg}(P_{t+1} - P_t))
$$

其中 $L_{\text{patch-next}}$ 和 $L_\Delta$ 的权重应高于 $L_{\text{patch-cur}}$，因为我们真正关心的是 predicted world state 能否解释未来。

---

## 9. Loss 设计

v2.2 的总 loss 为：

$$
L =
\lambda_g L_{\text{global-next}}
+ \lambda_s L_{\text{slot-next}}
+ \lambda_m L_{\text{gate-next}}
+ \lambda_{pc} L_{\text{patch-cur}}
+ \lambda_{pn} L_{\text{patch-next}}
+ \lambda_\Delta L_\Delta
+ \lambda_{cnt} L_{\text{count}}
+ \lambda_{dup} L_{\text{dup}}
+ \lambda_{sig} L_{\text{SIGReg}}
+ \lambda_{id} L_{\text{identity-margin}}
$$

### 9.1 Global next loss

$$
L_{\text{global-next}} = \|\hat{g}_{t+1} - \text{sg}(g_{t+1})\|_2^2
$$

这个 loss 保持 LeWM 式 global latent prediction 能力，但 global token 已经融合了 slots，因此梯度会进入 object-centric representation。

### 9.2 Fixed-index slot next loss

$$
L_{\text{slot-next}} =
\frac{
\sum_k \tilde{m}_{t+1}^k \|\hat{s}_{t+1}^k - \text{sg}(s_{t+1}^k)\|_2^2
}{
\sum_k \tilde{m}_{t+1}^k + \epsilon
}
$$

这里 $\tilde{m}_{t+1}^k$ 建议使用 soft gate target $m_{t+1}^k$，而不是 hard gate。hard gate 可以用于 decoder mask，但 loss 权重最好用 soft gate，避免早期 gate 错误造成梯度不稳定。

### 9.3 Gate next loss

$$
L_{\text{gate-next}} =
\frac{1}{K_o}\sum_k
\text{BCEWithLogits}(\hat{\ell}_{t+1}^k, \text{sg}(m_{t+1}^k))
$$

这个 loss 在 v2.2 中是合理的，因为我们加入了 concept identity anchoring。但它仍然不能太早太重。建议训练前期权重很小，例如 $0.01$；等 same-index/Hungarian ratio 稳定后再提升。

### 9.4 Identity margin loss

为了让 fixed-index identity 更强，可以加一个 margin loss，使预测 slot $k$ 比其他 target slots 更接近 target slot $k$：

$$
L_{\text{id-margin}} =
\frac{1}{K_o}\sum_k
\max\left(0,
\|\hat{s}_{t+1}^k - s_{t+1}^k\|_2^2
- \min_{l \neq k}\|\hat{s}_{t+1}^k - s_{t+1}^l\|_2^2
+ \mu
\right)
$$

这个 loss 只应在 warmup 后开启。早期 slot 概念还没稳定时，过强的 identity margin 可能会固化错误分工。

### 9.5 Adaptive losses

Count loss：

$$
L_{\text{count}} = \mathbb{E}_{b,t}\sum_k m_{b,t}^k
$$

Duplicate loss：

$$
L_{\text{dup}} =
\frac{
\sum_{k \neq l} m^k m^l \max(0, \cos(s^k,s^l)-\rho)^2
}{
\sum_{k \neq l}m^k m^l + \epsilon
}
$$

这两个 loss 权重要低。v2.2 不追求“slot 越少越好”，而是追求“active slots 足够解释对象和 dynamics，但不过度重复”。

---

## 10. SIGReg 设计

v2.2 的 planning state 包括 global token 和 active concept slots，因此 SIGReg 不能只作用在 global token 上。

总 SIGReg：

$$
L_{\text{SIGReg}} =
\lambda_{sg} L_{\text{sig-global}}
+ \lambda_{ss} L_{\text{sig-slot}}
+ \lambda_{sj} L_{\text{sig-joint}}
$$

Global SIGReg：

$$
L_{\text{sig-global}} = \text{SIGReg}(g_{1:T})
$$

Slot SIGReg：

$$
L_{\text{sig-slot}} = \text{MaskedSIGReg}(S_{1:T}, m_{1:T})
$$

Joint SIGReg：

$$
L_{\text{sig-joint}} = \text{MaskedSIGReg}([g_t, S_t], [1, m_t])
$$

如果当前代码暂时没有 masked SIGReg，可以先用所有 object slots 做普通 SIGReg：

$$
\text{SIGReg}(\text{reshape}(S, T, B K_o, D))
$$

但正式 v2.2 应实现 masked SIGReg，因为 inactive slots 不应该污染高斯分布约束。否则模型可能通过 inactive slots 的零向量或 padding 破坏 SIGReg，或者 gate 和 SIGReg 互相打架。

预测 tokens 也要记录 SIGReg-style 诊断，但不建议一开始强加 predicted SIGReg。可以先只记录：

$$
\text{SIGReg}(\hat{g}_{t+1}), \quad \text{SIGReg}(\hat{S}_{t+1})
$$

如果 rollout tokens 出现 norm 爆炸或 collapse，再加小权重 predicted-state SIGReg。

---

## 11. Planning cost

v2.2 的 planning 输入是：

$$
Y_t = [g_t, S_t^{1:K_o}, R_t^{1:K_r}]
$$

但 planning cost 主要使用 global token 和 active object slots：

$$
C = C_{\text{global}} + \lambda_{slot} C_{\text{slot}} + \lambda_{gate} C_{\text{gate}}
$$

Global cost：

$$
C_{\text{global}} = \|\hat{g}_T - g_{\text{goal}}\|_2^2
$$

Fixed-index slot cost：

$$
C_{\text{slot}} =
\frac{
\sum_k \alpha_k \|\hat{s}_T^k - s_{\text{goal}}^k\|_2^2
}{
\sum_k \alpha_k + \epsilon
}
$$

其中推荐：

$$
\alpha_k = \hat{m}_T^k m_{\text{goal}}^k
$$

或更保守：

$$
\alpha_k = m_{\text{goal}}^k
$$

Gate cost：

$$
C_{\text{gate}} = \frac{1}{K_o}\sum_k \text{BCE}(\hat{m}_T^k, m_{\text{goal}}^k)
$$

默认规划不再使用 Chamfer。Chamfer planning cost 保留为 ablation：

```text
planning_slot_cost_mode = same_index
planning_slot_cost_mode = chamfer_ablation
planning_slot_cost_mode = single_slot_ablation
```

规划时必须做 slot weight sweep：

$$
\lambda_{slot} \in \{0, 0.003, 0.01, 0.03, 0.1\}
$$

如果 $\lambda_{slot}>0$ 后 CEM success 变差，说明 slot cost 还不可靠，不能直接进入规划主目标。

---

## 12. 实现计划

v2.2 不应在当前 v2.1 上只改一个 loss。它需要统一改 tokenizer、gate、decoder、predictor、planning cost 和 diagnostics。

### 12.1 新增共享 slot identity embeddings

新增一个模块级参数：

```python
slot_id_embedding: (1, K_total, D_slot)
```

它必须被 tokenizer、gate、decoder、predictor 共同使用。不要让每个模块各自有不一致的 slot_pos_embedding。可以让 predictor 保留自己的投影，但 identity source 应该一致。

建议接口：

```python
class ConceptConsistentSlotTokenizer(nn.Module):
    def __init__(..., slot_id_embedding=None):
        ...
```

或者把 `slot_id_embedding` 放在 `JointConceptWTJEPA` 顶层，并传给子模块。

### 12.2 修改 tokenizer query

当前 query 只来自 slots。v2.2 改为：

```python
q_input = slots + id_strength * slot_id
q = to_q(norm_slots(q_input))
```

训练时 `sample_init` 默认关闭。初始化必须 deterministic。

### 12.3 修改 gate MLP

gate input 从：

```python
[object_slots, occupancy, entropy]
```

改成：

```python
[object_slots, slot_id, occupancy, entropy]
```

gate target 用 soft probability，不要只用 hard gate。

### 12.4 修改 decoder

decoder input 加 slot identity：

```python
x = slots + pos_embedding + global_bias + id_strength * slot_id
```

active gate 继续进入 mask logits：

```python
mask_logits = mask_logits + log(gate + eps)
```

decoder 输出 absolute feature、delta feature、mask logits。

### 12.5 修改 predictor

predictor 输入 token 也加 shared identity embedding：

```python
tokens = tokens + time_pos + concept_id_embedding
```

global token 使用 global id，object/register slots 使用对应 slot id。帧内 mixer 推荐从 mean-context 升级到同帧 self-attention；如果先不改，也至少记录 relation weakness。

### 12.6 修改 planning cost

`JointAdaptiveWTJEPA.criterion()` 当前用 object slot Chamfer。v2.2 改为 gate-weighted same-index MSE。Chamfer 只作为 metric：

```python
slot_cost_same_index
slot_cost_chamfer_metric
slot_cost_single_k_metric
```

### 12.7 修改训练 forward

训练中默认关闭 `slot_chamfer.weight`，或将它设为极小并只作为 early auxiliary。主 loss 使用 same-index slot loss、gate loss、patch next/delta loss、SIGReg。

---

## 13. 实验计划总览

v2.2 的实验必须围绕四个假设进行，而不是只看最终 PushT success。

### 假设 A：Concept identity anchoring 能让同 index slot 对应稳定概念

如果这个假设不成立，gate_next_loss、same-index slot_next_loss 和 same-index planning cost 都没有意义。

### 假设 B：Adaptive gates 能避免 slot 太少或太多的问题

如果 gate 总是全开，模型退化成固定多 slot，容易对象破碎；如果 gate 总是全关，slot branch 无法解释 patch map。合理的 active gate 应该能按场景复杂度选择少量 slots，并且 register slots 吸收背景。

### 假设 C：Patch-map decoder + focal regression 能让 predicted slots 关注小对象、小变化和接触边界

如果 decoder loss 被背景主导，slots 仍然可能学成平滑语义模板，而不是 planning-relevant object state。

### 假设 D：Global + concept-consistent slots 能改善 planning cost 的相关性和 CEM 结果

最终目标不是 masks 好看，而是 slot state 能提高 planning。只有当 slot cost 和真实任务距离正相关，并且 global+slot cost 比 global-only 更好，才说明 v2.2 的核心假设成立。

---

## 14. Stage 0：实现正确性与 smoke test

Stage 0 不追求性能，只验证 v2.2 实现没有 shape、gradient、NaN、identity wiring 和 cost mode 错误。

必须检查所有 shape：

```text
patch_features:       (B, T, N, Dp)
global_emb:           (B, T, D)
slot_emb:             (B, T, K_total, D)
object_slot_emb:      (B, T, K_object, D)
register_slot_emb:    (B, T, K_register, D)
active_gate_prob:     (B, T, K_object)
active_gate_hard:     (B, T, K_object)
assignment:           (B, T, N, K_total)
slot_recon:           (B, T, N, Dp)
slot_delta_recon:     (B, T, N, Dp)
slot_recon_masks:     (B, T, N, K_total)
pred_emb:             (B, T_pred, K_total + 1, D)
pred_gate_logits:     (B, T_pred, K_object)
pred_next_recon:      (B, T_pred, N, Dp)
pred_delta:           (B, T_pred, N, Dp)
```

必须检查 gradient：

```text
encoder: 有梯度
patch_projector: 有梯度
concept tokenizer: 有梯度
slot identity embedding: 有梯度
gate MLP: 有梯度
slot decoder: 有梯度
predictor: 有梯度
action encoder: 有梯度
global fusion: 有梯度
```

如果使用 public LeWM 初始化，可以低学习率训练 encoder，但不能完全 frozen，否则 object-centric learning 和 world model learning 又被拆开。

Stage 0 需要跑 2 到 10 个 batch 的 smoke training，记录：

```text
loss 是否 finite
各 loss 是否非零
slot_id_embedding grad norm
gate MLP grad norm
decoder grad norm
predictor grad norm
encoder grad norm
SIGReg 是否 finite
patch_focal weights 是否有限
active gate 是否不是全 0 / 全 1
```

可视化至少输出一个 batch 的：

```text
原图
per-slot assignment heatmaps
per-slot decoder masks
active gate probabilities
patch focal weight heatmap
patch next error heatmap
delta target heatmap
delta predicted heatmap
```

Stage 0 通过标准：

```text
所有主 loss finite
没有非零权重 loss 恒为 0
active gate 平均值不全 0 或全 1
assignment 和 decoder mask 能正常显示
pos-only / shuffle diagnostics 能计算
same-index/Hungarian ratio 能计算
CEM get_cost 能返回 (B,S) 成本
```

---

## 15. Stage 1：Concept consistency 诊断实验

Stage 1 的目标是确认 v2.2 是否真的让同一个 slot index 对应稳定概念。这个阶段不以最终 PushT success 为主，而是以 slot identity 指标为主。

训练设置建议：

```text
K_object = 4 或 6
K_register = 1 或 2
slot_id_strength = 0.5 起步
sample_init = false
slot_chamfer.weight = 0
planning_slot_cost_mode = same_index
patch_current.weight = 0.2
patch_next.weight = 1.0
delta_patch.weight = 1.0
global_next.weight = 1.0
slot_next.weight = 0.1 到 0.3
gate_next.weight = 0.01
sigreg.global_weight = 0.09
sigreg.slot_weight = 0.01 到 0.03
sigreg.joint_weight = 0.005
adaptive.count_weight = 小，例如 0.001 到 0.01
adaptive.dup_weight = 0.01 到 0.05
```

需要记录的 concept consistency 指标如下。

### 15.1 Same-index vs Hungarian ratio

计算 same-index slot distance：

$$
D_{\text{same}} = \frac{1}{K}\sum_k \|\hat{s}_{t+1}^k - s_{t+1}^k\|^2
$$

计算 Hungarian 最优匹配 distance：

$$
D_{\text{hung}} = \min_\pi \frac{1}{K}\sum_k \|\hat{s}_{t+1}^k - s_{t+1}^{\pi(k)}\|^2
$$

记录：

$$
R_{\text{id}} = \frac{D_{\text{same}}}{D_{\text{hung}} + \epsilon}
$$

如果 $R_{\text{id}} \approx 1$，说明 same-index 匹配接近最优匹配，slot identity 稳定。如果 $R_{\text{id}} \gg 1$，说明 slots 仍然在换位。

必须分别记录：

```text
same_hungarian_ratio_train
same_hungarian_ratio_val
same_slot_distance
hungarian_slot_distance
```

### 15.2 Slot switch rate

对相邻帧的 slot embeddings 或 masks 做匹配，检查第 $k$ 个 slot 是否仍然最匹配第 $k$ 个 slot：

$$
\text{switch}_t^k = \mathbf{1}\left[\arg\min_l d(s_t^k, s_{t+1}^l) \neq k\right]
$$

记录：

```text
slot_switch_rate_mean
slot_switch_rate_per_slot_k
```

### 15.3 Per-slot mask center trajectory

从 decoder mask 或 assignment 计算 slot center：

$$
c_t^k = \frac{\sum_i M_{t,i,k} x_i}{\sum_i M_{t,i,k} + \epsilon}
$$

记录：

```text
slot_center_x_k
slot_center_y_k
slot_center_velocity_k
slot_center_jump_k
```

slot center 允许随对象移动，但不应频繁突然跳到无关区域。

### 15.4 Rough object overlap

PushT 有 state 信息，可以粗略画出 pusher、T-block、goal marker 的区域。即使 mask 不精确，也足以做弱诊断。

对每个 slot $k$ 和 object mask $O$：

$$
\text{coverage}(k,O)=\frac{\sum_i M_{i,k} O_i}{\sum_i O_i + \epsilon}
$$

$$
\text{purity}(k,O)=\frac{\sum_i M_{i,k} O_i}{\sum_i M_{i,k}+\epsilon}
$$

记录：

```text
slot_k_pusher_coverage / purity
slot_k_tblock_coverage / purity
slot_k_goal_coverage / purity
best_slot_for_pusher
best_slot_for_tblock
best_slot_for_goal
```

重要的是观察 same slot 是否长期对应同一个 object type，而不是某个单帧 overlap 高。

Stage 1 可视化必须包括：

```text
每个 slot 的 assignment heatmap over time
每个 slot 的 decoder mask over time
slot center trajectories 叠加在图像上
每个 slot 的 gate probability 曲线
same-index matching 和 Hungarian matching 的连线图
slot-object overlap 曲线
```

Stage 1 通过标准：

```text
same_hungarian_ratio 接近 1，至少显著低于无 identity anchor ablation
slot_switch_rate 明显低于 v2.1 / no-id ablation
每个主要对象最好有一个长期稳定 slot 覆盖
active gate 不全开、不全关
per-slot mask 不是固定空间模板
```

---

## 16. Stage 2：Dense next-map prediction 实验

Stage 2 验证 decoder 和 focal loss 是否真的让 predicted slots 关注小区域差异。

需要记录三类 patch loss：

```text
patch_current_loss
patch_next_loss
delta_patch_loss
patch_current_mse_metric
patch_next_mse_metric
delta_patch_mse_metric
patch_current_weight_mean
patch_next_weight_mean
patch_next_weight_p90
patch_next_weight_p99
```

需要记录分区域误差。基于 focal weights，把 patches 分成普通区域和高权重区域：

```text
patch_next_error_all
patch_next_error_top10_weight
patch_next_error_top20_weight
delta_error_all
delta_error_top10_change
```

如果 focal-style loss 有用，高权重区域的误差应该随着训练下降，而不是只看到全图平均 MSE 下降。

需要可视化：

```text
原图 current / next
目标 patch feature change heatmap
focal weight heatmap
predicted patch error heatmap
predicted delta error heatmap
decoder mask argmax
decoder per-slot masks
```

必须做 anti-shortcut 诊断。

### 16.1 Pos-only decoder test

把 slots 置零，只给 decoder global token 和 position embedding：

$$
D(g_t, 0, p_i) \rightarrow \hat{P}_{\text{pos-only}}
$$

记录：

```text
pos_only_recon_mse
normal_recon_mse
pos_only_delta = pos_only_recon_mse - normal_recon_mse
```

如果 pos-only loss 接近 normal loss，说明 decoder 没有真正使用 slots。

### 16.2 Slot-shuffle test

打乱 batch 里的 slots：

$$
S_t^b \leftarrow S_t^{b'}
$$

记录：

```text
slot_shuffle_recon_mse
slot_shuffle_delta = slot_shuffle_recon_mse - normal_recon_mse
```

如果 shuffle 后 loss 不明显上升，说明 slots 没有承载样本特定内容。

Stage 2 通过标准：

```text
patch_next_loss 和 delta_patch_loss 稳定下降
高权重/变化区域误差下降
pos_only_delta 显著为正
slot_shuffle_delta 显著为正
focal weight heatmap 聚焦 pusher/T-block/goal/contact 等区域，而不是随机噪声
```

---

## 17. Stage 3：SIGReg 和 latent health 实验

Stage 3 不是单独训练阶段，而是所有训练都必须持续记录的 latent health 检查。

需要记录：

```text
sig_global_loss
sig_slot_loss
sig_joint_loss
sig_total_loss
global_norm_mean / std
slot_norm_mean / std
active_slot_norm_mean / std
inactive_slot_norm_mean / std
pred_global_norm_mean / std
pred_slot_norm_mean / std
emb_absmax
pred_emb_absmax
nonfinite_emb
nonfinite_pred_emb
```

还要记录 collapse 指标：

```text
slot_cosine_offdiag_mean
slot_cosine_offdiag_max
active_slot_cosine_offdiag_mean
slot_variance_per_dim_mean
slot_variance_per_dim_min
global_variance_per_dim_mean
global_variance_per_dim_min
```

如果 slot SIGReg 有用，slots 不应该 collapse 成同一个向量，也不应该 norm 爆炸。

必须做 SIGReg ablation：

```text
A: no SIGReg
B: global SIGReg only
C: slot SIGReg only
D: global + slot SIGReg
E: global + slot + joint SIGReg
```

判断标准：

```text
global + slot SIGReg 应该比 no SIGReg 更稳定
slot SIGReg 不应破坏 slot objectness
joint SIGReg 权重过大如果伤 planning，应降低或关闭
```

---

## 18. Stage 4：Planning calibration 实验

Stage 4 的目标是验证 slot cost 是否真的服务于 planning。不能只看训练 loss。

首先在固定 eval rows 上做 cost sweep：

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

同时做 cost formulation ablation：

```text
same_index_slot_cost
chamfer_slot_cost
single_slot_k_cost for each k
gate_weighted_same_index
unweighted_same_index
```

必须记录：

```text
success_rate
paired both_success
paired both_fail
v2.2_only
baseline_only
net_delta
CEM solve time
selected global cost
selected slot cost
selected gate cost
selected total cost
best candidate cost
mean candidate cost
std candidate cost
```

还要做 candidate-level cost correlation。对每个 episode 的候选 action，记录模型 cost 和真实任务距离：

```text
C_global
C_slot_same_index
C_slot_chamfer
C_gate
C_total
true_final_task_distance
success/failure
```

计算 Spearman correlation：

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
slot cost 与 task distance 有正相关
global + small slot 的相关性高于 global_only
global + small slot 的 success rate 不低于 global_only
same-index cost 优于 Chamfer cost，或至少不差
slot_only 不必强，但不能完全随机
```

这里一定要和 public LeWM baseline 比较。此前 WT-LeWM-Lite 在 default PushT eval 下明显低于 public LeWM；global+小权重 entity 有弱提升，但仍没追上 public LeWM。因此 v2.2 至少要证明：slot cost 不再像 v1 那样污染 CEM，而且 fixed-index slots 能提供比 Chamfer 更可靠的规划信号。

---

## 19. Stage 5：完整 ablation 计划

v2.2 的 ablation 不能只做一个最终分数表。每个 ablation 都要看 identity、decoder、latent health 和 planning。

### 19.1 Slot identity ablation

```text
full v2.2
no slot identity in tokenizer
no slot identity in gate
no slot identity in decoder
no slot identity in predictor
random slot init instead of deterministic init
```

预期：full v2.2 的 same-index/Hungarian ratio、slot switch rate 和 planning cost 相关性最好。

### 19.2 Matching loss ablation

```text
same-index slot loss
Chamfer slot loss
same-index + small Chamfer
same-index + identity margin
```

预期：Chamfer 会降低 fixed-index identity；same-index + identity margin 更适合 planning。

### 19.3 Adaptive gate ablation

```text
fixed K no gates
adaptive gates without count loss
adaptive gates with count loss
adaptive gates with count + duplicate loss
all gates forced on
oracle-ish fixed active count for diagnostic
```

预期：adaptive gate 应该减少重复 slots 和对象破碎，同时不牺牲 patch next/delta loss。

### 19.4 Slot number ablation

```text
K_object = 2, 3, 4, 6, 8
K_register = 0, 1, 2
```

需要看：

```text
active_slot_count_mean
active_slot_count_std
slot_dup_loss
object overlap
planning success
```

v2.2 的理想结果不是某个固定 K 永远最好，而是当 $K_{\max}$ 增大时 active count 不会无脑增大，duplicate loss 和 gates 能防止过度碎片化。

### 19.5 Decoder loss ablation

```text
plain MSE
focal hard only
change-aware only
rarity only
change + hard + rarity
with delta head
without delta head
```

预期：focal + delta 应该显著改善小变化区域误差和规划相关性。

### 19.6 SIGReg ablation

```text
no SIGReg
global SIGReg only
slot SIGReg only
global + slot
global + slot + joint
masked slot SIGReg vs unmasked slot SIGReg
```

预期：global + masked slot SIGReg 最稳；unmasked slot SIGReg 可能与 inactive gates 冲突。

### 19.7 Planning cost ablation

```text
global_only
slot_only_same_index
slot_only_chamfer
global + same_index_slot
global + chamfer_slot
global + single_slot_k
global + gate cost
global + slot + gate cost
```

必须记录 paired gain/loss，不只记录 success rate。

---

## 20. 必须记录的日志指标清单

训练/验证每个 step 或 epoch 要记录以下指标。

### Losses

```text
global_next_loss
slot_next_loss
gate_next_loss
identity_margin_loss
patch_current_loss
patch_next_loss
delta_patch_loss
active_count_loss
slot_dup_loss
sig_global_loss
sig_slot_loss
sig_joint_loss
loss
```

### Slot identity metrics

```text
same_slot_distance
hungarian_slot_distance
same_hungarian_ratio
slot_switch_rate_mean
slot_switch_rate_k
slot_center_jump_mean
slot_center_jump_k
```

### Gate metrics

```text
active_slot_count_mean
active_slot_count_std
active_slot_count_min
active_slot_count_max
gate_prob_mean
gate_prob_std
gate_entropy
gate_prob_k_mean
gate_prob_k_std
gate_next_accuracy_soft
gate_next_bce_metric
```

### Assignment / mask metrics

```text
assignment_entropy
assignment_pmax
assignment_occupancy_k
decoder_mask_entropy
decoder_mask_pmax
decoder_mask_occupancy_k
object_slot_mass
register_slot_mass
```

### Decoder metrics

```text
patch_current_mse
patch_next_mse
delta_patch_mse
patch_next_weight_mean
patch_next_weight_p90
patch_next_weight_p99
patch_next_error_top10_weight
patch_next_error_top20_weight
delta_error_top10_change
normal_recon_mse
pos_only_recon_mse
slot_shuffle_recon_mse
pos_only_recon_delta
slot_shuffle_recon_delta
```

### SIGReg / latent health

```text
global_norm_mean/std
slot_norm_mean/std
active_slot_norm_mean/std
pred_global_norm_mean/std
pred_slot_norm_mean/std
slot_cosine_offdiag_mean/max
active_slot_cosine_offdiag_mean/max
emb_absmax
pred_emb_absmax
nonfinite_emb
nonfinite_pred_emb
nonfinite_slot
nonfinite_gate_logits
nonfinite_assignment
nonfinite_decoder_mask
nonfinite_recon
```

### Planning metrics

```text
success_rate
paired_gains
paired_losses
both_success
both_fail
v2_only
baseline_only
C_global_selected
C_slot_selected
C_gate_selected
C_total_selected
cost_task_spearman_global
cost_task_spearman_slot
cost_task_spearman_total
CEM_solve_time
```

---

## 21. 必须做的可视化

每个训练阶段都要保存固定 validation rows 的可视化，不能只看 W&B 标量。

### 21.1 Slot identity video

对每个固定 row，输出：

```text
原始视频帧
slot0 assignment heatmap over time
slot1 assignment heatmap over time
...
slot0 decoder mask over time
slot1 decoder mask over time
...
active gate probability per slot over time
slot center trajectory overlay
```

重点看同一个 slot 是否长期追踪同一个概念。

### 21.2 Decoder error visualization

输出：

```text
current frame
next frame
patch feature change heatmap
focal weight heatmap
predicted next patch error heatmap
predicted delta patch heatmap
target delta patch heatmap
decoder mask argmax
```

重点看 focal weight 是否集中在 pusher、T-block、目标点、接触边界，而不是随机背景。

### 21.3 Identity matching visualization

每个样本画两种匹配：

```text
same-index slot matching lines
Hungarian matching lines
```

如果 Hungarian 经常跨 index 匹配，说明 concept consistency 失败。

### 21.4 Planning failure visualization

对 CEM 失败样本输出：

```text
global-only rollout video
global+slot rollout video
public LeWM rollout video
selected action sequence
selected C_global / C_slot / C_gate over candidates
per-slot final goal cost contribution
slot masks at start / predicted final / goal
```

重点看：slot cost 是在帮助选择更接近目标的轨迹，还是诱导 CEM exploit 错误 latent。

### 21.5 Slot cost contribution plot

对每个 episode 画：

```text
slot0 final cost
slot1 final cost
slot2 final cost
...
gate probability for each slot
object overlap for each slot
```

这能帮助判断哪个 concept slot 真正对 planning 有贡献。

---

## 22. 成功标准

v2.2 的成功不能只用最终 success rate 判断。应该分层验收。

### 第一层：实现正确

```text
所有 loss finite
所有非零权重 loss 非零且下降
identity embedding 有梯度
gate、decoder、predictor 都使用 identity embedding
CEM cost 返回正常
same-index planning cost 可用
```

### 第二层：concept consistency 成立

```text
same_hungarian_ratio 接近 1
slot_switch_rate 明显低于 no-id ablation
同一 slot 的 mask/center/gate 随时间稳定
主要对象有稳定 slot 覆盖
```

### 第三层：adaptive gates 有效

```text
active_slot_count 不全开、不全关
Kmax 增大时 active count 不无脑增大
duplicate slots 减少
register slots 吸收背景
object slots 不被背景主导
```

### 第四层：decoder 真的使用 slots

```text
pos_only_recon_delta 显著为正
slot_shuffle_recon_delta 显著为正
高权重/变化区域误差下降
focal weight 可视化集中在小对象/变化/接触区域
```

### 第五层：latent health 稳定

```text
global、slot、joint SIGReg 不爆炸
slot variance 不 collapse
slot norm 不爆炸
predicted tokens 不漂移
```

### 第六层：planning 受益

```text
slot cost 与 task distance 正相关
global + small same-index slot cost 优于 global_only
global + same-index slot cost 优于 global + Chamfer slot cost
paired gains 多于 paired losses
```

最终目标是超过 public LeWM baseline，但在研究推进中，第一批成功标准应是：slot cost 不再污染 CEM，fixed-index slots 比 Chamfer slots 更稳定，并且在至少一组默认预算下提供稳定 net gain。

---

## 23. 失败时如何定位

如果 v2.2 失败，需要按下面顺序定位。

如果 `same_hungarian_ratio` 很高，说明 slots 还在换位。优先检查：identity embedding 是否进入 tokenizer/gate/decoder/predictor；sample_init 是否关闭；Chamfer loss 是否仍有较大权重；gate_next 是否过早过重。

如果 active gates 全开，说明 count pressure 太弱或 decoder/prediction loss greedily 使用所有 slots。优先降低 decoder capacity，增加 count/dup loss，检查 register slots 是否存在。

如果 active gates 全关，说明 count loss 太强或 patch decoder 可以靠 global/position bypass slots。优先降低 count loss，检查 pos-only test，降低 global bias scale。

如果 patch loss 下降但 masks 不像对象，检查 pos-only 和 shuffle。如果它们的 delta 很小，说明 decoder 没有真正使用 slots。

如果 slot masks 好看但 planning 差，说明 slot latent geometry 不适合 cost。优先看 cost-task Spearman、slot_next loss、same-index vs Chamfer cost、slot cost weight sweep。

如果 global_next loss 好但 slot_next loss 差，说明 global token bypass 了 slots。降低 global fusion bypass，提升 slot_next/patch_next/delta 权重，检查 global bias scale。

如果 SIGReg 爆炸或 nan，先降低 slot/joint SIGReg 权重，只保留 global SIGReg；检查 inactive slots 是否进入 unmasked SIGReg。

---

## 24. 最终总结

WT-LeWM v2.2 的核心不是“更多 slots”，而是“固定概念通道”。它明确承认：对于 planning world model，slot index 必须有意义。普通 Slot Attention 的 permutation equivariance 对 object discovery 很自然，但对 dynamics prediction、gate prediction 和 goal-conditioned planning 不够自然。

v2.2 因此把模型改成：

$$
\text{trainable encoder}
\rightarrow
\text{concept-consistent slots}
\rightarrow
[g_t, S_t, m_t]
\rightarrow
\text{predict next } [g_{t+1}, S_{t+1}, m_{t+1}]
\rightarrow
\text{decode next patch map}
\rightarrow
\text{planning cost}
$$

所有模块共享同一套 slot identity embedding；adaptive gates 决定哪些概念通道 active；decoder 用 focal-style patch regression 强迫模型关注小对象和局部变化；SIGReg 同时约束 global、active slots 和 joint planning state；planning cost 使用 gate-weighted same-index slot distance，而不是默认 Chamfer。

这版设计的关键判断是：

> Slot Attention 不是必须，concept-consistent world-state slots 才是必须。

只要 v2.2 能证明同 index slot 的概念稳定，slot cost 与真实任务距离相关，并且 global+slot planning 能稳定优于 global-only，我们就真正接近了最初的目标：用 object-centric learning 学出更好的、能进行 planning 的空间世界表征。
