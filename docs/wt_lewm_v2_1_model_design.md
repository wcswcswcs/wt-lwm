# WT-LeWM v2.1：联合 Object-Centric World Model 与 Planning 表征学习方案

## 0. 一句话版本

WT-LeWM v2.1 的核心目标是：**让 object-centric learning、world-model prediction 和 planning cost 使用同一套表征，而不是先分开学 slots、再分开学世界模型、最后再把两者拼起来。**

原始 LeWM 的 predictor 只预测下一帧的 global token；我们希望 v2.1 的 predictor 同时预测下一帧的 global token 和一组自适应数量的 active object slots。预测出的 global token 和 slots 不只是用于 latent MSE，还要通过一个 slot-conditioned decoder 还原下一帧的 dense patch feature map。这样，训练信号不只是“下一帧全局语义对齐”，而是同时约束：

1. global token 是否能保留 LeWM 式的整体 planning 表征；
2. object slots 是否能作为对象级世界状态；
3. 预测出来的 object slots 是否能解释下一帧的局部 patch feature map；
4. patch map 中小物体、小变化、接触边界、目标点等极小区域是否被模型重视；
5. 最终用于 CEM / MPC 的 planning state 是否由 $[g_t, S_t^{\text{active}}]$ 共同构成。

这个版本不再把 frozen LeWM patch features 当作 object-centric teacher。LeWM checkpoint 可以用于初始化和弱 global regularization，但 object-centric features 必须通过 slot bottleneck、dense next-map prediction、action-conditioned dynamics、adaptive slot selection 和 SIGReg 共同学出来。

---

## 1. 为什么需要 v2.1

当前实验已经说明，简单地把 LeWM 改成固定数量 entity tokens 并不会自动带来更好的 planning。WT-LeWM-Lite 在默认 PushT evaluation 下明显低于 public LeWM baseline；更关键的是，`entity_only` planning 很弱，而 `global + 小权重 entity` 只提供弱辅助信号。这说明当前 entity tokens 还不是可靠的 world state，而只是带有部分任务相关信息的辅助特征。

已有代码也解释了为什么会这样。原始 `JEPA.encode()` 只使用 ViT 输出的 CLS token 作为每帧状态，也就是 $g_t$；原始 LeWM 的 rollout 和 planning cost 都围绕这个 global embedding 展开。WT-LeWM-Lite 则把 CLS token 和固定数量 entity tokens 拼成 world-token state，但 entity tokens 来自 fixed token count 的 soft grouping，并且直接用 entity Chamfer 或 fixed-token MSE 进入 planning cost。当前 `ProtectedWTJEPA` 又走向另一个极端：冻结 public LeWM global path，用 frozen LeWM encoder 的 patch features 当作 teacher，让 slot branch 重建这些 patch features。这虽然降低显存并保护 baseline，但它把 object-centric learning 和 world-model learning 分开了。

v2.1 要解决的核心矛盾是：**我们不是想在已有 patch features 上做 clustering，而是想通过 object-centric world-model learning 学出更适合 planning 的 features。** 所以 object-centric branch 不能只做旁路辅助，也不能只模仿 LeWM patch tokens。它必须成为 world model 的主状态之一，并且 planning cost 也必须建立在这套状态上。

---

## 2. v2.1 的核心假设

v2.1 围绕三个假设设计。

第一个假设是：**planning 需要 global token，但 global token 不应该独自承担全部世界状态。** LeWM 的 global token 对 PushT 这类任务已经很强，它擅长提供整体 goal distance 和 compact planning geometry。但当任务包含多物体、遮挡、接触链、局部约束或小目标时，单一 global vector 容易混合局部因果结构。因此 v2.1 保留 global token $g_t$，但最终 planning state 变成：

$$
Y_t = [g_t, S_t^{\text{active}}]
$$

其中 $S_t^{\text{active}}$ 是自适应选择出的 active object slots。

第二个假设是：**object-centric slots 只有在 world-model loss 和 planning-oriented loss 反向作用于它们时，才会学成对 planning 有用的对象表征。** 如果 slots 只重建当前图像，容易学到外观分块；如果只预测 latent token，容易学到抽象平均池化；如果只靠 frozen LeWM patch features，可能继承非 object-centric 的 feature geometry。因此 v2.1 要让 slots 同时接受 dense patch prediction、slot dynamics、global dynamics、planning geometry 和 SIGReg 约束。

第三个假设是：**slot 个数必须自适应。** slot 少了会把多个对象合并，导致 pusher、T-block、goal marker、背景混在一起；slot 多了会让多个 slots 争夺同一对象，导致物体表示破碎，planning cost 也会变得不稳定。因此 v2.1 使用 $K_{\max}$ 个候选 slots，并学习一个 active gate $m_t^k$，让每个场景、每一帧或每一段 rollout 使用合适数量的 slots。

---

## 3. 当前 v1 / v2 暴露的问题如何映射到 v2.1 设计

### 3.1 WT-LeWM-Lite 的固定 slots 问题

WT-LeWM-Lite 使用固定数量 entity tokens。实验显示，entity cost 不能单独作为 planning cost；`entity_only` 很弱，而 `global + 0.03 entity` 能提升但仍低于 public LeWM。这说明固定 slots 可能含有弱信号，但还没有形成可靠的对象级 world state。

v2.1 的对应改法是：不用固定 $K$ 个 entity tokens 直接进入 planning，而是生成 $K_{\max}$ 个候选 slots，再通过 active gate 选择实际参与 dynamics、decoder 和 planning 的 slots。

### 3.2 当前 ProtectedWTJEPA 的 frozen patch teacher 问题

当前 `ProtectedWTJEPA` 使用 frozen public LeWM encoder 输出的 `hidden[:, 1:]` 作为 `teacher_patches`，slot branch 用 decoder 重建这些 patch features。这个设计可以作为 diagnostic baseline，但不应作为主方法。因为 LeWM 原始训练主要优化 CLS/global token 的 next-embedding prediction，patch tokens 并没有被显式训练成 object-centric representation。

v2.1 的对应改法是：dense patch features $P_t$ 来自 trainable encoder 或 EMA target encoder，而不是 frozen LeWM patch teacher。decoder 预测当前和下一帧 patch feature map，objectness 来自 slot bottleneck、temporal persistence、action dynamics 和 focal-style dense loss，而不是来自 LeWM patch feature 本身。

### 3.3 普通 patch MSE 忽略小区域的问题

PushT 这类任务中，大部分 patch feature map 在相邻帧之间是相似的。普通 MSE 会鼓励模型优先拟合大面积背景和静态区域，而忽略 pusher、T-block、目标点、接触边界这些小区域。v2.1 的 decoder loss 因此必须是 imbalance-aware 的，使用 change-aware、hard-patch、rarity-aware 的 focal-style regression loss。

### 3.4 SIGReg 只约束 global token 不够

最终 planning state 是 $[g_t, S_t^{\text{active}}]$。如果只对 global token 使用 SIGReg，slot tokens 仍可能 collapse、尺度漂移、过度相关或分布退化。v2.1 对 global token、active slots 和 joint state 分别做 SIGReg，并在自适应 slots 下使用 active-mask-aware SIGReg。

---

## 4. 模型总体结构

v2.1 的模型可以称为 **Joint Adaptive Slot LeWM**。它由六个部分组成：trainable dense encoder、adaptive temporal slot tokenizer、global-slot fusion / readout、joint action-conditioned predictor、slot-conditioned patch-map decoder、planning cost head。

整体流程如下：

$$
 x_{1:T} \rightarrow F_\theta \rightarrow (h^{\text{cls}}_t, P_t)
$$

$$
P_{1:T} \rightarrow \text{AdaptiveTemporalSlotTokenizer} \rightarrow S_{1:T}, A_{1:T}, m_{1:T}
$$

$$
(h^{\text{cls}}_t, S_t, m_t) \rightarrow \text{GlobalSlotFusion} \rightarrow g_t
$$

$$
Y_t = [g_t, S_t^{\text{active}}]
$$

$$
Y_{\leq t}, a_{\leq t} \rightarrow \text{JointPredictor} \rightarrow \hat{g}_{t+1}, \hat{S}_{t+1}, \hat{m}_{t+1}
$$

$$
(g_t, S_t) \rightarrow D_\phi \rightarrow \tilde{P}_t
$$

$$
(\hat{g}_{t+1}, \hat{S}_{t+1}) \rightarrow D_\phi \rightarrow \hat{P}_{t+1}, \widehat{\Delta P}_{t+1}
$$

最后 planning 使用：

$$
C = \alpha_g C_g + \alpha_s C_s + \alpha_p C_p
$$

其中 $C_g$ 是 global token goal distance，$C_s$ 是 active slots 的 goal distance，$C_p$ 是可选的 decoded patch-map goal distance。

---

## 5. Trainable dense encoder

v2.1 的 encoder 不再冻结 LeWM patch features。输入图像 $x_t$ 经过 trainable ViT 或轻量 CNN/ViT encoder，输出 CLS token 和 patch tokens：

$$
(h^{\text{cls}}_t, H_t) = E_\theta(x_t)
$$

其中：

$$
H_t = \{h_t^1, h_t^2, \dots, h_t^N\}
$$

再通过 patch projector 得到 dense patch feature map：

$$
P_t^i = W_p h_t^i
$$

CLS token 通过 projector 得到初始 global candidate：

$$
g_t^{\text{cls}} = W_g h_t^{\text{cls}}
$$

encoder 可以用 public LeWM 的 ViT 初始化，但不能把它永久冻结。为了避免 v1 那种 global branch 被过快破坏，可以使用分层学习率：

| 模块 | 初始化 | 学习率建议 |
|---|---|---|
| ViT encoder | public LeWM 或随机 | $0.1 \times$ base lr |
| action encoder | public LeWM | $0.1 \times$ base lr |
| slot tokenizer | random | $1.0 \times$ base lr |
| decoder | random | $1.0 \times$ base lr |
| predictor | LeWM / random mixed | $0.5 \sim 1.0 \times$ base lr |
| adaptive gate | random | $1.0 \times$ base lr |

这个设计不是把 LeWM 当 teacher，而是把 public LeWM 当初始化。训练过程中，object-centric losses 和 world-model losses 都会反向塑造 encoder 的 patch features。

---

## 6. Adaptive Temporal Slot Tokenizer

### 6.1 为什么必须自适应 slot 数

固定 slot 数会产生两个相反的问题。若 $K$ 太小，多个对象会被合并，例如 pusher 和 T-block 被同一个 slot 表示，模型很难学习接触和因果影响。若 $K$ 太大，多个 slots 会争夺同一个对象，T-block 可能被拆成多个部件，pusher 可能和背景边缘混合，最终 planning cost 变得不稳定。v2.1 因此使用候选 slots 和 active selection。

设最大候选 object slot 数为 $K_{\max}$，另有 $K_r$ 个 register/background slots。候选 object slots 是：

$$
S_t^{\text{cand}} = \{s_t^1, \dots, s_t^{K_{\max}}\}
$$

register slots 是：

$$
R_t = \{r_t^1, \dots, r_t^{K_r}\}
$$

最终参与 world state 和 planning 的是 active object slots：

$$
S_t^{\text{active}} = \{s_t^k : m_t^k = 1\}
$$

其中 $m_t^k \in [0,1]$ 是 active gate。

### 6.2 两阶段 slot selection

为了避免所有候选 slots 在 attention 中互相争夺，v2.1 使用两阶段机制。

第一阶段是 candidate refinement。所有候选 object slots 和 register slots 先对 patch features 做少量 Slot Attention 迭代，得到粗 slots 和粗 assignment：

$$
S_t^{0}, A_t^{0} = \text{SlotAttention}_{\text{coarse}}(P_t, S_{t-1})
$$

第二阶段是 quality-guided active selection。每个候选 slot 计算一个质量分数 $q_t^k$：

$$
q_t^k = Q_\eta(s_t^k, A_t^{k}, P_t, \Delta P_t)
$$

质量分数不仅看重建贡献，还看 assignment 是否清晰、是否覆盖变化区域、是否有时间连续性、是否对 dynamics 有贡献。然后通过 Gumbel-Sigmoid / Hard-Concrete 或 straight-through gate 得到 active mask：

$$
\pi_t^k = \sigma(q_t^k)
$$

$$
m_t^k = \text{ST-GumbelSigmoid}(q_t^k)
$$

第三阶段是 active refinement。最终 refinement 只让 active object slots 和 register slots 参与竞争：

$$
S_t, A_t = \text{SlotAttention}_{\text{active}}(P_t, S_t^0, m_t)
$$

实际实现中，可以把 active gate 加到 attention logits 上：

$$
\bar{\ell}_{t,k,i} = \ell_{t,k,i} + \log(m_t^k + \epsilon)
$$

这样 inactive slots 不会继续争夺 patch attention。

### 6.3 active slot 数的 regularization

v2.1 不应该简单地强迫 active slot 数越少越好。因为过强的 slot-count penalty 会和 patch prediction / reconstruction 冲突，导致模型为了少用 slots 而合并对象。更合理的做法是使用弱计算预算正则、slot quality regularization 和 anti-duplication regularization。

active count 是：

$$
K_t^{\text{active}} = \sum_{k=1}^{K_{\max}} m_t^k
$$

弱预算损失是：

$$
L_{\text{count}} = \mathbb{E}_t[K_t^{\text{active}}]
$$

但它的权重应很小，并且从训练中期才逐渐增加。更重要的是 anti-duplication：如果两个 active slots 的 masks 高度重叠或 slot embedding 高度相似，需要惩罚：

$$
L_{\text{dup-mask}} = \frac{1}{K^2}\sum_{k \neq l} m_t^k m_t^l \cdot \text{IoU}(M_t^k, M_t^l)
$$

$$
L_{\text{dup-emb}} = \frac{1}{K^2}\sum_{k \neq l} m_t^k m_t^l \cdot \max(0, \cos(s_t^k, s_t^l) - \rho)^2
$$

这比单纯减少 slot 数更符合目标：不要让同一个对象被多个 slots 破碎表示。

---

## 7. Global token 与 slots 的组合

v2.1 不把 global token 和 slots 分成两个互不影响的分支。global token 仍然存在，但它要和 slots 交互。具体做法是：

$$
g_t^{\text{cls}} = W_g h_t^{\text{cls}}
$$

$$
\bar{s}_t = \text{MaskedSetPool}(S_t, m_t)
$$

$$
g_t = \text{GlobalSlotFusion}(g_t^{\text{cls}}, \bar{s}_t, S_t, m_t)
$$

`GlobalSlotFusion` 可以是一个小型 Set Transformer 或 attention pooling。global token 既保留 CLS 的全局压缩能力，也从 active slots 中读取对象级状态。这样 $g_t$ 不会完全脱离 slots，planning gradient 也可以通过 $g_t$ 回到 slots。

最终每一帧的 world state 是：

$$
Y_t = [g_t, S_t^{\text{cand}}, m_t]
$$

为了实现方便，tensor 仍然可以保留 $K_{\max}$ 个候选 slots，并用 $m_t$ mask inactive slots：

$$
Y_t = [g_t, S_t^1, \dots, S_t^{K_{\max}}, R_t^1, \dots, R_t^{K_r}]
$$

但 loss、decoder、SIGReg 和 planning cost 都必须使用 active mask。

---

## 8. Joint Predictor：同时预测 global token 和 slots

LeWM 的 predictor 预测下一帧 global token：

$$
\hat{g}_{t+1} = P_g(g_{\leq t}, a_{\leq t})
$$

v2.1 的 predictor 必须预测下一帧完整 world-token state：

$$
(\hat{g}_{t+1}, \hat{S}_{t+1}, \hat{m}_{t+1}) = P_\psi(Y_{\leq t}, a_{\leq t})
$$

其中 $Y_t$ 包含 global token、candidate slots、register slots 和 active gates。

### 8.1 Predictor 架构

v2.1 不应使用 v1 那种把时间和 token 维度直接 flatten 的 causal transformer，因为那会给同一帧内不同 token 引入任意顺序偏置。更稳的结构是 factorized predictor：

1. 每一帧内部做 set-level token mixing，让 global token、active object slots、register slots 互相交换信息；
2. 时间维度上做 causal transformer；
3. action 通过 AdaLN 或 cross-attention 条件化 predictor。

形式上：

$$
\tilde{Y}_t = \text{FrameSetMixer}(Y_t, m_t)
$$

$$
\hat{Y}_{t+1} = \text{TemporalCausalPredictor}(\tilde{Y}_{\leq t}, a_{\leq t})
$$

FrameSetMixer 可以显式建模 slot-slot relation：

$$
r_t^{ij} = R_\xi(s_t^i, s_t^j)
$$

这样 action 对 pusher slot 的影响、pusher 对 T-block slot 的接触影响、背景 slot 的静止性，都可以在同一套 dynamics 中被学习。

### 8.2 Predictor 输出

predictor 输出三类结果：

$$
\hat{g}_{t+1}
$$

$$
\hat{s}_{t+1}^k, \quad k=1, \dots, K_{\max}
$$

$$
\hat{m}_{t+1}^k
$$

其中 active gate 预测可以用 BCE 或 KL 对齐编码器在下一帧得到的 stop-gradient gate：

$$
L_{\text{gate-next}} = \text{BCE}(\hat{m}_{t+1}, \text{sg}(m_{t+1}))
$$

这项不能太强，因为 early stage gate 本身可能不稳定。它更适合作为中后期的辅助 loss。

---

## 9. Slot-conditioned Patch-Map Decoder

### 9.1 decoder 的目的

decoder 不是为了生成好看的 RGB 图像，也不是为了模仿 frozen LeWM patch features。它的作用是：**把当前和预测的 global+slot tokens 解码成 dense patch feature map，让 world-token state 对每个 patch 的语义和变化负责。**

因此 decoder 同时处理 encoded current state 和 predicted next state：

$$
D_\phi(g_t, S_t, m_t) \rightarrow \tilde{P}_t
$$

$$
D_\phi(\hat{g}_{t+1}, \hat{S}_{t+1}, \hat{m}_{t+1}) \rightarrow \hat{P}_{t+1}, \widehat{\Delta P}_{t+1}
$$

### 9.2 decoder 输入

对每个 patch 位置 $i$、每个 slot $k$，构造：

$$
u_{t,i,k} = \text{LN}(s_t^k + p_i + b(g_t))
$$

其中 $p_i$ 是 patch position embedding，$b(g_t)$ 是 global token 经过小 MLP 得到的轻量 bias。global token 只能提供弱条件，不能直接生成全图，否则 decoder 会绕过 slots。

### 9.3 decoder 输出

decoder 对每个 slot-patch pair 输出：

$$
(F_{t,i,k}, \Delta F_{t,i,k}, \ell_{t,i,k}) = D_\phi(u_{t,i,k})
$$

其中 $F_{t,i,k}$ 是 absolute feature proposal，$\Delta F_{t,i,k}$ 是 delta feature proposal，$\ell_{t,i,k}$ 是 mask logit。

active gate 进入 mask logits：

$$
\bar{\ell}_{t,i,k} = \ell_{t,i,k} + \log(m_t^k + \epsilon)
$$

slot masks 是：

$$
M_{t,i,k} = \text{softmax}_k(\bar{\ell}_{t,i,k})
$$

合成 patch map：

$$
\hat{P}_{t,i} = \sum_k M_{t,i,k} F_{t,i,k}
$$

合成 delta map：

$$
\widehat{\Delta P}_{t,i} = \sum_k M_{t,i,k} \Delta F_{t,i,k}
$$

由 delta 得到下一帧 patch map：

$$
\hat{P}^{\Delta}_{t+1,i} = P_{t,i} + \widehat{\Delta P}_{t+1,i}
$$

### 9.4 decoder 不能太强

decoder 需要足够弱，不能靠 position embedding 和 global token shortcut 复原 patch map。建议：

1. 使用共享 MLP，而不是大 Transformer decoder；
2. 对 position embedding 使用 dropout 或小幅权重衰减；
3. global token 只作为 bias，不直接输出 patch map；
4. 强制做 pos-only test 和 slot-shuffle test；
5. decoder masks 和 tokenizer assignment 同时可视化。

---

## 10. Focal-style Patch Feature Loss

### 10.1 为什么不能只用普通 MSE

dense patch feature map 大部分区域相似，普通 MSE 会被背景和静态区域主导。为了让模型关注小区域差异，v2.1 使用 focal-style patch regression。

对每个 patch 定义误差：

$$
e_i = \|\hat{P}_{t+1,i} - \text{sg}(P_{t+1,i})\|_2^2
$$

普通 MSE 是：

$$
L_{\text{mse}} = \frac{1}{N}\sum_i e_i
$$

v2.1 改为：

$$
L_{\text{patch-focal}} = \frac{\sum_i w_i \rho(e_i)}{\sum_i w_i + \epsilon}
$$

其中 $\rho$ 可以是 Huber 或 SmoothL1，$w_i$ 是 patch weight。

### 10.2 change-aware 权重

变化区域应被放大：

$$
d_i^{\text{chg}} = \|P_{t+1,i} - P_{t,i}\|_2^2
$$

$$
\tilde{d}_i^{\text{chg}} = \frac{d_i^{\text{chg}}}{\frac{1}{N}\sum_j d_j^{\text{chg}} + \epsilon}
$$

$$
w_i^{\text{chg}} = 1 + \alpha_{\text{chg}} \cdot \text{sg}(\tilde{d}_i^{\text{chg}})^{\gamma_{\text{chg}}}
$$

### 10.3 hard-patch 权重

当前预测错的区域也应被放大：

$$
\tilde{e}_i = \frac{\text{sg}(e_i)}{\frac{1}{N}\sum_j \text{sg}(e_j) + \epsilon}
$$

$$
w_i^{\text{hard}} = 1 + \alpha_{\text{hard}} \cdot \tilde{e}_i^{\gamma_{\text{hard}}}
$$

这里必须对 $e_i$ stop-gradient，避免模型通过制造误差改变权重。

### 10.4 rarity / foreground 权重

静止但重要的小区域，如 goal marker 或小障碍物，不一定有强 temporal change。因此再加 rarity 权重：

$$
\bar{P}_{t+1} = \frac{1}{N}\sum_i P_{t+1,i}
$$

$$
d_i^{\text{rarity}} = \|P_{t+1,i} - \bar{P}_{t+1}\|_2^2
$$

$$
\tilde{d}_i^{\text{rarity}} = \frac{d_i^{\text{rarity}}}{\frac{1}{N}\sum_j d_j^{\text{rarity}} + \epsilon}
$$

$$
w_i^{\text{rarity}} = 1 + \alpha_{\text{rarity}} \cdot \text{sg}(\tilde{d}_i^{\text{rarity}})^{\gamma_{\text{rarity}}}
$$

### 10.5 总权重

最终：

$$
w_i = \text{clip}(w_i^{\text{chg}} \cdot w_i^{\text{hard}} \cdot w_i^{\text{rarity}}, 1, w_{\max})
$$

建议初始参数：

| 参数 | 初始值 |
|---|---:|
| $\alpha_{\text{chg}}$ | 2.0 |
| $\alpha_{\text{hard}}$ | 1.0 |
| $\alpha_{\text{rarity}}$ | 1.0 |
| $\gamma_{\text{chg}}$ | 1.0 |
| $\gamma_{\text{hard}}$ | 1.0 |
| $\gamma_{\text{rarity}}$ | 1.0 |
| $w_{\max}$ | 5 或 10 |

训练早期不要太激进，先用 $w_{\max}=5$，如果小区域仍然被忽略，再提高到 $10$。

---

## 11. v2.1 的完整训练目标

v2.1 的训练目标不是单一 loss，而是多个互相约束的 loss。核心是：当前状态要可解释图像，下一帧预测状态要可解释下一帧 patch map，global 和 slots 都要可预测，并且最终 latent distribution 要健康。

完整 loss：

$$
L = L_{\text{global-next}} + \lambda_s L_{\text{slot-next}} + \lambda_p L_{\text{patch-next}} + \lambda_c L_{\text{patch-current}} + \lambda_\Delta L_{\Delta\text{-patch}} + \lambda_{\text{plan}} L_{\text{planning-geometry}} + \lambda_{\text{sig}} L_{\text{SIGReg}} + \lambda_a L_{\text{adaptive-slot}}
$$

### 11.1 Global next-token prediction

$$
L_{\text{global-next}} = \|\hat{g}_{t+1} - \text{sg}(g_{t+1})\|_2^2
$$

这保留 LeWM 的核心 next-global-token prediction。

### 11.2 Slot next-token prediction

对 active slots 使用 masked same-slot loss：

$$
L_{\text{slot-next}} = \frac{\sum_k m_{t+1}^k \|\hat{s}_{t+1}^k - \text{sg}(s_{t+1}^k)\|_2^2}{\sum_k m_{t+1}^k + \epsilon}
$$

如果 slot identity 早期不稳定，可以混入 Chamfer set loss：

$$
L_{\text{slot-next-mix}} = (1 - \beta) L_{\text{same-slot}} + \beta L_{\text{chamfer}}
$$

其中 $\beta$ 从 1 逐渐 anneal 到 0，让训练从 permutation-tolerant 逐渐转向 identity-preserving。

### 11.3 当前 patch reconstruction

$$
L_{\text{patch-current}} = L_{\text{patch-focal}}(D(g_t, S_t), \text{sg}(P_t))
$$

这让 encoded current slots 能解释当前 patch map。

### 11.4 下一帧 patch prediction

$$
L_{\text{patch-next}} = L_{\text{patch-focal}}(D(\hat{g}_{t+1}, \hat{S}_{t+1}), \text{sg}(P_{t+1}))
$$

这是最重要的 decoder loss，因为它要求预测出来的 world-token state 能解释下一帧的 dense patch feature map。

### 11.5 Delta patch prediction

$$
\Delta P_{t+1} = P_{t+1} - P_t
$$

$$
L_{\Delta\text{-patch}} = L_{\text{patch-focal}}(D_\Delta(S_t, \hat{S}_{t+1}), \text{sg}(\Delta P_{t+1}))
$$

这项强制模型关注小变化区域，尤其是 pusher、T-block、接触点和遮挡边界。

### 11.6 Planning geometry loss

为了让 latent distance 更适合 CEM，可以加入 goal-ranking loss。给定真实未来为正样本，batch 中其他未来状态为负样本。定义：

$$
C(\hat{Y}_{t+H}, Y) = \alpha_g \|\hat{g}_{t+H} - g\|_2^2 + \alpha_s d(\hat{S}_{t+H}, S)
$$

则：

$$
L_{\text{planning-geometry}} = -\log \frac{\exp(-C(\hat{Y}_{t+H}, Y_{t+H}^{+})/\tau)}{\exp(-C(\hat{Y}_{t+H}, Y_{t+H}^{+})/\tau) + \sum_j \exp(-C(\hat{Y}_{t+H}, Y_j^{-})/\tau)}
$$

这项可以晚一点打开，避免 early training 时 slots 尚未稳定就强行优化 planning geometry。

### 11.7 Adaptive slot losses

自适应 slot 部分包括：

$$
L_{\text{adaptive-slot}} = \lambda_{\text{count}} L_{\text{count}} + \lambda_{\text{dup}} L_{\text{dup}} + \lambda_{\text{gate}} L_{\text{gate-next}}
$$

其中 $L_{\text{count}}$ 弱约束 active slot 数，$L_{\text{dup}}$ 防止多个 slots 表示同一个对象，$L_{\text{gate-next}}$ 训练 active gate 的时间预测。

---

## 12. SIGReg 设计

v2.1 必须对 global token、active slots 和 joint planning state 都考虑 SIGReg。

### 12.1 Global SIGReg

$$
L_{\text{sig-global}} = \text{SIGReg}(g_{1:T})
$$

原始 SIGReg 输入形状可以保持为：

$$
(T, B, D)
$$

### 12.2 Slot SIGReg

如果没有 adaptive mask，可以先对所有 slots reshape 后做：

$$
L_{\text{sig-slot}} = \text{SIGReg}(\text{reshape}(S, T, B K, D))
$$

但 v2.1 有 active mask，因此正式版本应使用 masked SIGReg：

$$
L_{\text{sig-slot}} = \text{MaskedSIGReg}(S_{1:T}, m_{1:T})
$$

masked 版本把普通 batch 平均改成 active-weighted 平均：

$$
\mathbb{E}[f(z)] = \frac{\sum_n m_n f(z_n)}{\sum_n m_n + \epsilon}
$$

### 12.3 Joint SIGReg

最终 planning state 是：

$$
Y_t = [g_t, S_t^{\text{active}}]
$$

因此可以加一个小权重 joint SIGReg：

$$
L_{\text{sig-joint}} = \text{MaskedSIGReg}([g_t, S_t^{\text{active}}])
$$

总 SIGReg：

$$
L_{\text{SIGReg}} = \lambda_g L_{\text{sig-global}} + \lambda_s L_{\text{sig-slot}} + \lambda_j L_{\text{sig-joint}}
$$

初始建议：

| 项 | 建议权重 |
|---|---:|
| $L_{\text{sig-global}}$ | 0.09 |
| $L_{\text{sig-slot}}$ | 0.01 到 0.03 |
| $L_{\text{sig-joint}}$ | 0.001 到 0.005 |

如果 slot SIGReg 太大，可能会让 slots 为了高斯分布牺牲 object binding；因此先从小权重开始。

---

## 13. Planning cost 设计

v2.1 的 CEM / MPC planning 输入是 $[g_t, S_t^{\text{active}}]$。给定 start image、goal image 和 action candidates，模型从 start state rollout：

$$
Y_0, a_{0:H} \rightarrow \hat{Y}_H = [\hat{g}_H, \hat{S}_H, \hat{m}_H]
$$

goal image 编码为：

$$
Y_{\text{goal}} = [g_{\text{goal}}, S_{\text{goal}}, m_{\text{goal}}]
$$

候选动作 cost：

$$
C = \alpha_g C_g + \alpha_s C_s + \alpha_p C_p
$$

其中：

$$
C_g = \|\hat{g}_H - g_{\text{goal}}\|_2^2
$$

slot cost 使用 active mask：

$$
C_s = d_{\text{active-slot}}(\hat{S}_H, S_{\text{goal}}, \hat{m}_H, m_{\text{goal}})
$$

早期可以使用 mask-aware Chamfer：

$$
C_s = \text{MaskedChamfer}(\hat{S}_H, S_{\text{goal}}, \hat{m}_H, m_{\text{goal}})
$$

slot identity 稳定后，逐渐切换到 same-slot MSE：

$$
C_s = \frac{\sum_k m_{\text{goal}}^k \|\hat{s}_H^k - s_{\text{goal}}^k\|_2^2}{\sum_k m_{\text{goal}}^k + \epsilon}
$$

可选 patch-map cost 是：

$$
C_p = L_{\text{patch-focal}}(D(\hat{g}_H, \hat{S}_H), P_{\text{goal}})
$$

但 $C_p$ 会增加 CEM 计算成本，应该先用于 diagnostics 和 small-budget sweep，只有当它和真实 task distance 正相关时才进入 full planning。

规划时需要做 cost calibration。不能默认把 $C_s$ 或 $C_p$ 高权重加入 CEM。建议 sweep：

$$
\alpha_s \in \{0, 0.003, 0.01, 0.03, 0.1\}
$$

$$
\alpha_p \in \{0, 0.001, 0.003, 0.01\}
$$

最终选择的 cost 必须满足：

$$
\rho(C_g + \alpha_s C_s + \alpha_p C_p, d_{\text{task}}) > \rho(C_g, d_{\text{task}})
$$

其中 $\rho$ 是 Spearman rank correlation。

---

## 14. 训练流程

v2.1 不应该把 object-centric learning 和 world-model learning完全分开，但可以使用 loss weight schedule。也就是说，所有关键路径从一开始就连着，只是不同阶段权重不同。

### 14.1 Warmup：联合但温和

训练初期，encoder、slot tokenizer、predictor、decoder 都参与训练，但 slot dynamics 和 planning geometry 权重较小。目标是避免 slots 一开始乱掉，同时保证 world-model gradient 已经进入 slots。

建议初始权重：

| loss | 权重 |
|---|---:|
| $L_{\text{global-next}}$ | 1.0 |
| $L_{\text{slot-next}}$ | 0.03 到 0.05 |
| $L_{\text{patch-current}}$ | 0.5 |
| $L_{\text{patch-next}}$ | 0.5 |
| $L_{\Delta\text{-patch}}$ | 0.2 |
| $L_{\text{planning-geometry}}$ | 0 或 0.01 |
| $L_{\text{SIGReg}}$ | 按第 12 节 |
| $L_{\text{adaptive-slot}}$ | 小权重 |

这个阶段不是纯 reconstruction pretraining，因为 $L_{\text{slot-next}}$ 和 $L_{\text{patch-next}}$ 已经让 predictor 和 slots 联合学习。

### 14.2 Dynamics strengthening

当 assignment pmax、active count、slot masks 开始稳定后，逐渐提高 dynamics 和 next-map prediction 权重：

| loss | 调整 |
|---|---|
| $L_{\text{slot-next}}$ | 从 0.05 增至 0.2 或 0.5 |
| $L_{\text{patch-next}}$ | 保持或增至 1.0 |
| $L_{\Delta\text{-patch}}$ | 增至 0.5 或 1.0 |
| $L_{\text{patch-current}}$ | 降到 0.1 到 0.3 |
| $L_{\text{planning-geometry}}$ | 从 0.01 增至 0.05 |

这个阶段的目标是让 slots 不只是解释当前图像，而是成为下一帧预测和局部变化预测所必需的状态变量。

### 14.3 Planning geometry tuning

当 multi-step rollout error 不再快速爆炸后，加入更强的 goal-ranking / planning geometry loss，并做 CEM cost calibration。这个阶段不应该只看 training loss，而要持续记录 cost 与真实 task distance 的相关性。

### 14.4 Fine-tuning

最后阶段减小 reconstruction 权重，保持 global-next、slot-next、next-patch、delta-patch、planning-geometry 和 SIGReg。目标是让 representation 更适合 planning，而不是过度优化 feature map reconstruction。

---

## 15. 实验计划总目标

实验不是只回答“v2.1 成功率是否更高”。完整实验要回答以下问题：

1. 自适应 slots 是否解决了固定 slot 少/多都不稳定的问题；
2. global+slots 是否形成了稳定、可预测、可规划的 joint state；
3. decoder next-map loss 是否让模型关注小区域变化；
4. SIGReg 是否稳定 global、slot、joint state 的 latent distribution；
5. planning cost 中的 slot / patch-map components 是否真的和任务进展相关；
6. v2.1 是否在 PushT default eval、stress eval、多物体/遮挡/干扰场景中优于 LeWM 或至少不弱于 LeWM。

下面的实验计划按“诊断、预测、planning、stress、ablation”展开。每个实验都明确记录什么指标、可视化什么，以及什么情况才能判断假设成立。

---

## 16. 实验 0：实现与 smoke test

第一步不是跑大训练，而是验证实现正确。用 batch size 2 到 8、少量 step 做 smoke test。需要确认所有 tensor shape、mask、active slots、decoder 输出、predictor rollout 都正确。

必须记录以下 shape：

| 名称 | 期望 shape |
|---|---|
| patch features $P_t$ | $(B, T, N, D_p)$ |
| global token $g_t$ | $(B, T, D)$ |
| candidate slots $S_t$ | $(B, T, K_{\max}, D)$ |
| active mask $m_t$ | $(B, T, K_{\max})$ |
| assignment $A_t$ | $(B, T, N, K_{\max})$ |
| decoder masks $M_t$ | $(B, T, N, K_{\max})$ |
| current recon $\tilde{P}_t$ | $(B, T, N, D_p)$ |
| predicted global $\hat{g}_{t+1}$ | $(B, T', D)$ |
| predicted slots $\hat{S}_{t+1}$ | $(B, T', K_{\max}, D)$ |
| next recon $\hat{P}_{t+1}$ | $(B, T', N, D_p)$ |

还要检查梯度流：encoder、slot tokenizer、predictor、decoder、adaptive gate 都必须有梯度。若使用 public LeWM 初始化，不能意外冻结 encoder。若使用 EMA target encoder，target encoder 不应有梯度。

smoke test 的通过标准是：forward/backward 不报错；所有主要 loss 非 NaN；active slots 不全部为 0 或全部为 1；SIGReg 可计算；CEM cost 可以返回 $(B,S)$ shape。

---

## 17. 实验 1：slot objectness 与 adaptive slot 行为诊断

这个实验验证自适应 slot 机制是否有效。PushT 任务中至少应看到 pusher、T-block、goal marker、background/register 的分工。如果没有 ground-truth segmentation，可以用 PushT state 生成粗 mask，例如根据 pusher 坐标画圆，根据 T-block pose 画粗 bounding box 或 polygon，根据 goal marker 画小圆。

### 17.1 需要记录的指标

记录以下指标，并按 train/validation 分开：

| 指标 | 含义 |
|---|---|
| `active_slot_count_mean` | 平均 active object slots 数 |
| `active_slot_count_std` | active slot 数波动 |
| `active_slot_histogram` | active slot count 分布 |
| `slot_gate_entropy` | gate 是否过于不确定 |
| `assignment_entropy` | tokenizer assignment sharpness |
| `assignment_pmax_mean` | 每个 patch 最大 slot probability |
| `decoder_mask_entropy` | decoder mask sharpness |
| `decoder_pmax_mean` | decoder mask 最大概率 |
| `slot_occupancy_k` | 每个 slot 的平均 occupancy |
| `register_occupancy` | register/background slot 是否吸收背景 |
| `slot_dup_mask_iou` | active slots 之间 mask 重叠 |
| `slot_dup_emb_cos` | active slots embedding 相似度 |
| `slot_temporal_iou` | 同一 slot 跨帧 mask IoU |
| `slot_center_smoothness` | slot center-of-mass trajectory 是否平滑 |
| `rough_pusher_coverage` | 是否覆盖 pusher 粗 mask |
| `rough_tblock_coverage` | 是否覆盖 T-block 粗 mask |
| `rough_goal_coverage` | 是否覆盖 goal marker 粗 mask |
| `rough_object_purity` | slot 是否被背景污染 |

### 17.2 必须可视化的内容

每个 epoch 至少保存固定 validation clips 的可视化。每个 clip 应包含：

1. 原始 RGB 帧；
2. tokenizer assignment argmax；
3. tokenizer per-slot heatmaps；
4. decoder mask argmax；
5. decoder per-slot masks；
6. active slot gate $m_t^k$ 随时间变化；
7. active slot count 随时间变化；
8. 每个 slot 的 center-of-mass 轨迹；
9. register slot mask；
10. pusher/T-block/goal 粗 mask overlay；
11. slot 与粗 object masks 的 coverage/purity 表格。

### 17.3 判断标准

如果 active slot count 长期等于 $K_{\max}$，说明 adaptive mechanism 没有效果，模型只是退化成 fixed-slot model。如果 active slot count 长期等于 1 或 0，说明 gate collapse。如果 pusher 或 T-block 没有被任何 slot 稳定覆盖，说明 object-centric learning 失败。如果 active slots 之间 mask IoU 很高，说明 slots 争夺同一对象，物体表示破碎。

阶段性通过标准是：active slot count 分布有变化但不塌缩；至少一个 slot 稳定跟踪 T-block，一个 slot 稳定跟踪 pusher，register slot 主要覆盖背景；assignment pmax 明显高于 WT-LeWM-Lite；active slots 之间 overlap 低；slot center trajectories 平滑。

---

## 18. 实验 2：dense patch prediction 与小区域误差

这个实验验证 focal-style decoder loss 是否真的解决“小区域被平均掉”的问题。

### 18.1 需要记录的 loss

记录：

| 指标 | 含义 |
|---|---|
| `patch_current_mse` | 当前 patch map 普通 MSE |
| `patch_current_focal` | 当前 patch map focal loss |
| `patch_next_mse` | 下一帧 patch map 普通 MSE |
| `patch_next_focal` | 下一帧 patch map focal loss |
| `delta_patch_mse` | delta map 普通误差 |
| `delta_patch_focal` | delta map focal loss |
| `hard_patch_error_top10` | top 10% hard patches error |
| `hard_patch_error_top20` | top 20% hard patches error |
| `change_region_error` | 变化区域误差 |
| `static_region_error` | 静态区域误差 |
| `rarity_region_error` | rare/foreground-like patch 误差 |
| `pusher_region_error` | pusher 粗 mask 内误差 |
| `tblock_region_error` | T-block 粗 mask 内误差 |
| `contact_region_error` | pusher 与 T-block 附近区域误差 |

### 18.2 可视化

每个固定 validation clip 可视化：

1. target patch feature map 的 PCA 前三维；
2. predicted next patch feature map 的 PCA 前三维；
3. target delta map；
4. predicted delta map；
5. patch error heatmap；
6. focal weight map $w_i$；
7. change weight、hard weight、rarity weight 三个分量；
8. top-k hard patch mask；
9. pusher/T-block/contact 区域上的 error heatmap。

### 18.3 判断标准

如果普通 MSE 下降但 change-region error、pusher-region error、contact-region error 不下降，说明 decoder loss 仍然被背景主导。如果 focal weights 只集中在噪声或背景边缘，说明 weighting 设计需要修正。如果 delta map 的预测长期接近 0，说明模型仍在利用“下一帧约等于当前帧”的 shortcut。

阶段性通过标准是：focal loss 版本相比普通 MSE 版本，在 pusher、T-block、contact、goal marker 等小区域误差上显著更低；同时整体 patch MSE 不崩。delta prediction 应该在运动区域有明显非零响应，并与真实 delta map 对齐。

---

## 19. 实验 3：global+slot dynamics prediction

这个实验验证 predictor 是否真正学会从 $[g_t,S_t]$ 和 action 预测下一帧 world state。

### 19.1 记录指标

需要记录 one-step 和 multi-step 指标。对 horizon $h \in \{1,2,3,5,10\}$：

| 指标 | 含义 |
|---|---|
| `global_rollout_mse_h` | $\|\hat{g}_{t+h}-g_{t+h}\|^2$ |
| `slot_rollout_mse_h` | same-slot masked slot error |
| `slot_rollout_chamfer_h` | mask-aware Chamfer slot error |
| `gate_pred_bce_h` | active gate prediction error |
| `patch_next_focal_h` | predicted slots 解码到 patch map 的误差 |
| `delta_patch_focal_h` | multi-step delta error |
| `rollout_cost_to_true_future_h` | 预测 state 到真实 future state 的 planning cost |
| `slot_identity_switch_rate` | slot identity 是否跨帧漂移 |

### 19.2 可视化

固定 clips 上展示：

1. rollout 预测的 slot masks；
2. encoded target slot masks；
3. predicted vs target active slot count；
4. predicted patch maps 与 target patch maps；
5. rollout error 随时间的热力图；
6. per-slot error 随时间曲线；
7. action-to-slot influence heatmap。

### 19.3 判断标准

如果 one-step dynamics 好但 horizon 5 误差爆炸，说明模型不适合 CEM rollout。如果 global error 稳定但 slot error 爆炸，说明 slots 仍不适合作为 planning state。如果 slot identity switch rate 高，same-slot planning cost 不可靠，应继续使用 Chamfer 或改善 temporal slot binding。

阶段性通过标准是：multi-step global error 和 slot error 都随 horizon 平滑增长，而不是迅速爆炸；predicted active slots 数和 target active slots 数基本一致；action influence 应集中在 pusher 和 interaction-relevant slots，而不是均匀作用在所有 slots。

---

## 20. 实验 4：SIGReg 诊断

这个实验验证 global、slots 和 joint state 的 latent distribution 是否健康。

### 20.1 记录指标

| 指标 | 含义 |
|---|---|
| `sigreg_global_loss` | global token SIGReg |
| `sigreg_slot_loss` | active slots SIGReg |
| `sigreg_joint_loss` | joint state SIGReg |
| `global_norm_mean/std` | global token norm 分布 |
| `slot_norm_mean/std` | slot token norm 分布 |
| `active_slot_norm_mean/std` | active slots norm 分布 |
| `inactive_slot_norm_mean/std` | inactive slots norm 分布 |
| `global_cov_eig_ratio` | global covariance 最大/最小特征值比 |
| `slot_cov_eig_ratio` | slot covariance 最大/最小特征值比 |
| `slot_pairwise_cos_mean` | slot 间相似度 |
| `collapse_score` | 低方差维度比例 |
| `cost_scale_global` | CEM global cost 数值尺度 |
| `cost_scale_slot` | CEM slot cost 数值尺度 |
| `cost_scale_patch` | CEM patch cost 数值尺度 |

### 20.2 判断标准

如果没有 slot SIGReg 时 slot variance collapse，而加入 slot SIGReg 后 slot objectness 和 dynamics 都更稳定，说明 slot SIGReg 有必要。如果 slot SIGReg 权重太大导致 masks 变差、active count 异常、planning 下降，说明 SIGReg 需要降权或使用 masked 版本。如果 joint SIGReg 导致 global 和 slots 互相干扰，应只保留 global 和 slot 两项。

---

## 21. 实验 5：planning cost 相关性分析

在进入正式 CEM evaluation 前，必须验证 latent cost 与真实 task distance 的相关性。否则 CEM 可能会更努力地优化错误 cost，重演 WT-LeWM-Lite default eval 的问题。

### 21.1 方法

对固定 validation episodes，采样一批 action candidates。对每个 candidate，记录模型 rollout 后的：

$$
C_g, C_s, C_p, C_{\text{total}}
$$

然后用环境执行或用 dataset future state 近似，得到真实 task distance：

$$
d_{\text{task}}
$$

计算 Spearman correlation：

$$
\rho(C_g, d_{\text{task}})
$$

$$
\rho(C_s, d_{\text{task}})
$$

$$
\rho(C_p, d_{\text{task}})
$$

$$
\rho(C_{\text{total}}, d_{\text{task}})
$$

### 21.2 记录指标

| 指标 | 含义 |
|---|---|
| `spearman_global` | global cost 与 task distance 相关性 |
| `spearman_slot` | slot cost 与 task distance 相关性 |
| `spearman_patch` | decoded patch cost 与 task distance 相关性 |
| `spearman_total` | total cost 与 task distance 相关性 |
| `selected_candidate_rank` | CEM 选中 candidate 在真实 task distance 中的排名 |
| `global_slot_agreement` | global cost 与 slot cost 排名一致性 |
| `cost_component_scale` | 各 cost 数值范围 |
| `topk_true_success_rate` | 模型 cost top-k candidate 的真实成功率 |

### 21.3 判断标准

只有当 $C_s$ 或 $C_p$ 与 task distance 有正相关，并且 $C_g + \alpha_s C_s + \alpha_p C_p$ 的相关性高于 $C_g$，slot/patch cost 才能进入正式 CEM。否则即使训练 loss 很好，也不能说明 planning 表征有效。

---

## 22. 实验 6：正式 PushT planning evaluation

正式评估要和 public LeWM baseline 做 paired comparison。至少使用默认 PushT evaluation 设置，并且要多 seed 或更多 episodes。

### 22.1 基础设置

记录至少两种 budget：

1. light budget，用于快速诊断；
2. default budget，用于正式比较。

default budget 应包含：

| 配置 | 值 |
|---|---:|
| `eval.num_eval` | 50 或 200 |
| `eval.goal_offset_steps` | 25 |
| `eval.eval_budget` | 50 |
| `plan_config.horizon` | 5 |
| `plan_config.receding_horizon` | 5 |
| `solver.num_samples` | 300 |
| `solver.n_steps` | 30 |
| `solver.topk` | 30 |

### 22.2 比较对象

至少比较：

1. public LeWM；
2. WT-LeWM-Lite best cost ablation；
3. current ProtectedWTJEPA diagnostic v2；
4. v2.1 global-only，即只用 $C_g$；
5. v2.1 global+slot；
6. v2.1 global+slot+patch；
7. v2.1 slot-only；
8. v2.1 patch-only diagnostic。

### 22.3 记录指标

| 指标 | 含义 |
|---|---|
| `success_rate` | 任务成功率 |
| `paired_both_success` | 与 LeWM 都成功 |
| `paired_both_fail` | 与 LeWM 都失败 |
| `v2_only_success` | v2.1 成功但 LeWM 失败 |
| `lewm_only_success` | LeWM 成功但 v2.1 失败 |
| `net_delta` | paired gain - paired loss |
| `cem_solve_time` | CEM 时间 |
| `selected_cost_global` | 选中 candidate 的 global cost |
| `selected_cost_slot` | 选中 candidate 的 slot cost |
| `selected_cost_patch` | 选中 candidate 的 patch cost |
| `selected_active_count` | 选中 rollout 中 active slot 数 |
| `rollout_slot_error` | 选中轨迹 slot rollout error |
| `rollout_patch_error` | 选中轨迹 patch map error |

### 22.4 可视化

对以下 episode 保存视频和图：

1. v2.1 成功、LeWM 失败；
2. LeWM 成功、v2.1 失败；
3. 两者都失败；
4. slot cost 改变 action selection 的 episodes；
5. patch cost 改变 action selection 的 episodes。

每个 episode 可视化：

- RGB rollout；
- CEM selected actions；
- candidate cost distribution；
- predicted slot masks；
- goal slot masks；
- predicted patch map error；
- active slot count；
- pusher/T-block/goal 粗 mask overlay；
- selected candidate 的 global/slot/patch cost 曲线。

### 22.5 判断标准

v2.1 在标准 PushT 上至少不应明显低于 public LeWM。若 public LeWM 已接近 ceiling，v2.1 更重要的成功证据是：在 paired comparison 中减少 LeWM-only failures，且不显著增加 v2.1-only failures。若 v2.1 只在 light budget 超过 LeWM，而 default budget 下降，说明 cost 仍可被 CEM exploit，不能视为成功。

---

## 23. 实验 7：stress tests 与多物体任务

PushT 单任务可能不能充分体现 object-centric world state 的优势。v2.1 应该增加 stress tests。

### 23.1 建议 stress 场景

1. PushT with distractors：加入不相关小物体或颜色干扰；
2. Multi-object PushT：多个可推动物体，goal 只指定其中一个；
3. Occlusion PushT：部分遮挡 T-block 或 pusher；
4. Small goal marker：让目标区域更小，测试 focal loss 是否有帮助；
5. Contact-chain task：pusher 推动物体 A，A 再影响物体 B；
6. Color/texture shift：改变背景或物体颜色，测试 slots 是否依赖颜色 shortcut；
7. Object count variation：场景中对象数量变化，测试 adaptive slot 数。

### 23.2 记录指标

除了 success rate，还要记录：

| 指标 | 含义 |
|---|---|
| `target_object_success` | 指定目标物体是否到达 goal |
| `distractor_interference` | 是否错误移动 distractor |
| `active_count_vs_object_count` | active slots 是否随对象数变化 |
| `object_fragmentation_score` | 单个对象被几个 slots 表示 |
| `object_merge_score` | 多个对象被同一 slot 表示 |
| `contact_prediction_error` | 接触区域预测误差 |
| `occlusion_recovery_score` | 遮挡后 slot identity 是否恢复 |

### 23.3 判断标准

如果 v2.1 只在原始 PushT 接近 LeWM，但在 distractor、多物体、遮挡、小目标条件下显著优于 LeWM，那么这更能证明 object-centric world tokens 的价值。如果 adaptive slot count 在 object count variation 中不随复杂度变化，则说明自适应机制没有学到。

---

## 24. 实验 8：核心 ablations

必须系统消融，否则很难知道提升来自哪里。

### 24.1 Slot count ablation

比较：

1. fixed $K=2$；
2. fixed $K=3$；
3. fixed $K=6$；
4. fixed $K=8$；
5. adaptive $K_{\max}=6$；
6. adaptive $K_{\max}=8$。

记录 success rate、active count、fragmentation、merge score、cost correlation。判断 adaptive 是否真的解决“少了不行、多了也不行”。

### 24.2 Decoder loss ablation

比较：

1. 普通 MSE；
2. MSE + hard top-k；
3. focal without change weight；
4. focal with change weight；
5. focal with change + rarity + hard；
6. no delta head；
7. with delta head。

判断 focal-style loss 是否降低小区域误差，并是否提升 planning correlation。

### 24.3 SIGReg ablation

比较：

1. no SIGReg；
2. global-only SIGReg；
3. slot-only SIGReg；
4. global + slot SIGReg；
5. global + slot + joint SIGReg；
6. masked vs unmasked slot SIGReg。

判断 SIGReg 是否稳定 latent distribution，并是否改善 planning。

### 24.4 Cost ablation

比较：

1. global-only；
2. slot-only；
3. patch-only；
4. global + slot；
5. global + patch；
6. global + slot + patch；
7. Chamfer slot cost；
8. same-slot cost；
9. learned cost calibration。

重点不是某个设置单次成功率，而是 paired gain/loss 和 cost-task correlation。

### 24.5 Teacher / target ablation

比较：

1. frozen LeWM patch teacher；
2. DINO/DINOv2 teacher；
3. EMA self-target；
4. no patch target, only dynamics；
5. mixed EMA + dynamics。

预期主路线应是 EMA self-target + dynamics，而 frozen LeWM patch teacher 应只是 diagnostic baseline。

---

## 25. 日志与可视化规范

### 25.1 每 step / epoch 记录的 scalar metrics

训练必须记录：

```text
global_next_loss
slot_next_loss_same
slot_next_loss_chamfer
patch_current_mse
patch_current_focal
patch_next_mse
patch_next_focal
delta_patch_mse
delta_patch_focal
planning_geometry_loss
sigreg_global_loss
sigreg_slot_loss
sigreg_joint_loss
active_slot_count_mean
active_slot_count_std
assignment_entropy
assignment_pmax
decoder_mask_entropy
decoder_mask_pmax
slot_dup_mask_iou
slot_dup_emb_cos
slot_temporal_iou
slot_center_smoothness
global_norm_mean
global_norm_std
slot_norm_mean
slot_norm_std
cost_scale_global
cost_scale_slot
cost_scale_patch
```

### 25.2 每 epoch 保存的 visual artifacts

每个 epoch 固定保存同一批 validation samples：

1. token assignment video；
2. decoder mask video；
3. active gate timeline；
4. active slot count histogram；
5. slot center trajectory；
6. predicted vs target patch PCA maps；
7. predicted vs target delta maps；
8. patch error heatmaps；
9. focal weight maps；
10. CEM selected rollout video；
11. failure videos grouped by paired comparison category。

### 25.3 必须保存的 tables

每次 evaluation 后保存：

1. episode row ids；
2. success/failure per model；
3. paired deltas；
4. selected action costs；
5. cost component correlations；
6. active slot count per episode；
7. failure reason tags；
8. corresponding visualization paths。

---

## 26. 成功标准

v2.1 的成功不能只看单一 success rate。应分层判断。

### 26.1 表征层成功

要求：

1. active slot 数不塌缩到 0/1 或 $K_{\max}$；
2. pusher、T-block、goal marker 至少能被某些 active slots 稳定覆盖；
3. register slots 主要吸收背景；
4. active slots 之间 overlap 低；
5. assignment 和 decoder masks 比 WT-LeWM-Lite 更 sharp；
6. slot identity 跨帧稳定。

### 26.2 prediction 层成功

要求：

1. global next prediction 稳定；
2. slot next prediction multi-step 不爆炸；
3. predicted slots 解码出的 next patch map 在小区域误差上低于 MSE baseline；
4. delta map 能捕捉 pusher/T-block/contact 区域变化。

### 26.3 planning-cost 层成功

要求：

1. $C_s$ 或 $C_p$ 与真实 task distance 正相关；
2. $C_g + \alpha_s C_s + \alpha_p C_p$ 的 Spearman correlation 高于 $C_g$；
3. slot/patch cost 加入后 paired losses 不明显增加。

### 26.4 task 层成功

要求：

1. 在 default PushT eval 中不低于 public LeWM；
2. 在 stress tests 中优于 LeWM；
3. 多 seed paired comparison 中 net delta 为正；
4. CEM solve time 可接受；
5. failure videos 中没有明显 cost exploitation。

如果 v2.1 在原始 PushT 上略低于 LeWM，但在多物体、遮挡、小目标、distractor 任务上明显更强，也可以视为 object-centric world model 假设得到支持。

---

## 27. 建议实现模块

需要新增或重写以下模块：

### 27.1 `JointWTJEPA`

替代 `ProtectedWTJEPA`。不再使用 frozen LeWM patch teacher。核心接口：

```python
encode(info) -> {
    global_emb,
    patch_features,
    slots,
    active_mask,
    assignment,
    decoder_masks,
    emb = concat(global, slots)
}

predict(global_emb, slots, active_mask, act_emb) -> {
    pred_global,
    pred_slots,
    pred_active_mask
}

rollout(info, action_sequence) -> predicted global + slots

criterion(info) -> planning cost
```

### 27.2 `AdaptiveTemporalSlotTokenizer`

输入 trainable patch features，输出 candidate slots、active gate、assignment。需要支持 active refinement 和 register slots。

### 27.3 `SlotPatchMapDecoder`

从 global+slots 解码 patch feature map、delta map 和 masks。需要支持 active mask。

### 27.4 `JointGlobalSlotPredictor`

同时预测 global token、slots 和 active gate。使用 frame-level set mixer + temporal causal transformer。

### 27.5 `FocalPatchFeatureLoss`

实现 change-aware、hard-patch、rarity-aware 权重，并支持 top-k hard patch logging。

### 27.6 `MaskedSIGReg`

支持 active-slot weighted SIGReg。至少要能计算 global、slot、joint 三种 SIGReg。

---

## 28. 推荐初始配置

一个合理的初始 PushT 配置如下：

```yaml
wm:
  type: joint_wt_lewm_v2_1
  embed_dim: 192
  patch_dim: 192
  K_max_object_slots: 6
  num_register_slots: 1
  slot_attention_iters: 3
  active_gate: hard_concrete
  use_global_slot_fusion: true
  decoder_delta_head: true
  predictor: factorized_global_slot

loss:
  global_next:
    weight: 1.0
  slot_next:
    weight: 0.05
    chamfer_mix_beta: 0.5
  patch_current:
    weight: 0.3
  patch_next:
    weight: 0.7
  delta_patch:
    weight: 0.3
  planning_geometry:
    weight: 0.0
  adaptive_slot:
    count_weight: 0.001
    duplicate_weight: 0.01
    gate_next_weight: 0.01
  sigreg:
    global_weight: 0.09
    slot_weight: 0.01
    joint_weight: 0.001
  focal_patch:
    alpha_change: 2.0
    alpha_hard: 1.0
    alpha_rarity: 1.0
    gamma_change: 1.0
    gamma_hard: 1.0
    gamma_rarity: 1.0
    w_max: 5.0
```

这个配置的原则是：global next prediction 保持强约束，slot dynamics 从小权重开始，patch-next 和 delta-patch 已经参与训练，SIGReg 对 global 强、对 slots 弱，adaptive count penalty 很弱。

---

## 29. 最终总结

WT-LeWM v2.1 应该从根本上区别于当前 v2。当前 v2 是 frozen LeWM patch teacher + slot branch，它保护了 baseline，但没有让 object-centric learning 和 world-model learning 互相收益。v2.1 的核心是：**同一套 global+active slots 同时服务于 object-centric decomposition、next-token prediction、dense next-patch prediction、SIGReg regularization 和 planning cost。**

模型必须预测下一帧 global token 和下一帧 slots，并用预测出来的 slots 解码下一帧 patch feature map。decoder loss 不能是普通平均 MSE，而要用 focal-style regression 关注小变化、小对象、接触边界和目标点。slot 数量不能固定，而要通过 active gate 自适应选择。SIGReg 不能只作用在 global token，也要作用在 active slots 和 joint planning state。

最终要证明的不只是“token 可视化好看”，而是：自适应 object slots 能让 world model 的 rollout 更稳定、让 dense next-map prediction 更关注局部因果变化、让 CEM cost 与真实任务进展更相关，并最终在 PushT stress tests、多物体、遮挡、小目标、distractor 场景中体现出比单一 global LeWM 更强的 planning 能力。

---

## 30. 参考研究方向

本文档的 adaptive slot 部分参考了 AdaSlot 的动态 slot number 与 masked decoder 思想；同时吸收了后续 K-adaptive slot 研究中关于 slot selection quality、fixed slot fragmentation、duplicate slot removal 的经验。v2.1 不直接照搬这些方法，而是把它们改造成 planning-aware object-centric world model 的组件。

