# WT-LeWM v2 研究与实验计划：Baseline-Preserving Temporal Object-Token LeWM

日期：2026-05-02

本文档将当前 WT-LeWM-Lite 的实验结果、代码暴露的问题，以及近期 self-supervised object-centric learning / Slot Attention 研究中的关键经验，整合成一个 WT-LeWM v2 的详细研究与实验计划。这里的目标不是简单把 v1 的 token 数量加大，也不是把 entity cost 调一个更好的权重，而是重新定义 v2 的研究目标：**在不破坏 LeWM 强 global latent planning 能力的前提下，学习时间稳定、对象化、可预测、可校准地参与规划的 world tokens。**

v2 的核心定位可以概括为：

> **WT-LeWM v2 不是要用 object tokens 立刻替换 LeWM 的 global latent，而是要先保住 global path，再把 object/world tokens 作为一个 temporally grounded auxiliary branch 学出来；只有当 token cost 被证明和任务进展相关后，才让它以小权重进入 CEM。**

换句话说，v2 的目标不是“tokenized LeWM 越复杂越好”，而是一个更稳妥的系统：

$$
\text{image}
\rightarrow
\begin{cases}
 g_t & \text{protected global LeWM branch} \\
 S_t = \{s_t^1, \dots, s_t^{K_o}, r_t^1, \dots, r_t^{K_r}\} & \text{temporal object-token branch}
\end{cases}
$$

其中 $g_t$ 保留 LeWM 原本擅长的全局目标距离和规划能力，$S_t$ 负责表达对象、背景、关系和局部动态。v2 的首要成功标准不是“第一次训练就超过 98% PushT public baseline”，而是证明 object-token branch 真正学到了对象性、时间身份和任务相关性，并且在接入 planning 时不会破坏 global branch。

---

## 1. 当前 v1 实验结果给出的判断

WT-LeWM-Lite 已经完成了一个很有价值的第一轮实验。它证明 tokenized LeWM 的工程路径是可以跑通的：模型能训练，CEM 接口能跑，token visualization 能生成，planning cost 可以 ablate。但是实验结果也清楚说明，v1 学到的 entity tokens 还不能被称为 world tokens。

在 codebase 默认 PushT eval 设置下，public LeWM baseline 的 success rate 是 $98\%$，而 WT-LeWM-Lite 默认使用 $C_{global} + 1.0 C_{entity}$ 时只有 $62\%$。同样的 50 个默认 eval episodes 中，public LeWM 成功 49 个，WT-LeWM-Lite 成功 31 个；paired comparison 里有 19 个 episode 是 public LeWM 成功但 WT 失败。这说明当前 tokenized planning cost 明显不如原始 CLS-only LeWM 稳定。

进一步的 eval-time cost ablation 更有解释力。把 WT 的 planning cost 改成 global-only 后，success rate 从 $62\%$ 提升到 $74\%$，说明默认 entity Chamfer cost 的权重 $1.0$ 明显伤害了 CEM。把 entity cost 降到小权重后，效果变好：

$$
C = C_{global} + 0.03 C_{entity}
$$

时 WT 达到 $82\%$，是目前 WT 的最佳结果。但是 entity-only 只有 $14\%$，说明当前 entity tokens 不能独立承担 goal cost。单 token planning 也支持这个结论：最好的 standalone entity token 只有 $20\%$，而 token 3 和 token 5 作为小权重辅助项加入 global cost 后可以达到 $82\%$。这说明当前 tokens 不是完全无用，它们包含一些弱任务信号；但它们只能作为 weak auxiliary features，不能作为 reliable world-state tokens。

训练日志也说明 v1 的 token 使用并没有发生粗糙 collapse。几个 token visualization clips 中 effective token 数接近 $5.8 / 6$，empty rate 是 0，occupancy 看起来比较均匀。但 assignment entropy 大约是 $1.61$ 到 $1.63$。对于 $K=6$，最大熵是：

$$
\log 6 \approx 1.79
$$

这意味着 normalized entropy 接近 $0.9$。也就是说，assignment 虽然没有全坍缩到一个 token，但非常软。结合可视化截图可以看到，每个 token panel 都像是在全图上铺了一层淡色 mask，而不是某个 token 清楚绑定 T-block、pusher 或 goal dot。当前 tokens 更像是 soft spatial basis / global mixture tokens，而不是 object slots。

代码也解释了为什么会这样。当前 `WorldTokenizerLite` 使用 normalized patch keys 和 normalized learned queries 做 cosine similarity，然后在 token 维度上 softmax：

$$
A_{i,k}
=
\text{softmax}_k
\left(
\frac{\cos(W_k h_i, q_k)}{\tau}
\right)
$$

在当前实现中 $\tau=1.0$，且 cosine logit 的范围被限制在 $[-1,1]$。如果 $K=6$，即使某个 patch 对一个 token 的 logit 是 $1$，对其他 token 的 logit 是 $-1$，最大 softmax probability 也只有：

$$
p_{max}
=
\frac{e^1}{e^1 + 5e^{-1}}
\approx 0.596
$$

也就是说，当前参数化本身就不容易产生 sharp assignment。再叠加 balance loss 鼓励所有 token 均匀使用，模型很自然会学成“均匀软分区”，而不是对象分解。

另一个关键代码问题是 `TokenARPredictor`。当前 predictor 把 $(B,T,M,D)$ 展平成 $(B,T \times M,D)$ 后送入普通 causal transformer。这会在同一帧内部引入任意的 token 顺序偏置。假设同一帧 token 排列为 `[global, token0, token1, ..., token5]`，普通 causal mask 会导致 token5 可以看见同帧前面的 token，而 token0 看不到后面的 token。object tokens 本来应该是同一时刻同时存在的 set，不应该因为 index 不同而拥有不同上下文访问权限。

因此，v1 的失败机制可以总结为：tokenizer 结构和 regularization 目标推着模型学成高熵、均匀占用、空间偏置的 soft tokens；这些 tokens 预测起来不难，也能提供一点弱的 planning correction，但它们没有 temporal identity、objectness 和可靠的 task-distance geometry。更糟的是，v1 把 global branch 和 entity branch 完全耦合训练，导致 WT global-only 只有 $74\%$，远低于 public LeWM 的 $98\%$，说明 entity branch 还扰动了原本强的 global latent。

这就是 WT-LeWM v2 需要解决的核心问题。

---

## 2. v2 的研究假设

WT-LeWM v2 应围绕一组明确假设展开，而不是简单追求一个更高 eval 分数。v2 的研究目标可以分成五个假设。

### 2.1 假设一：global branch 必须被保护

原始 LeWM 的 global latent 已经是 PushT 上非常强的 planning representation。v1 的 global-only WT 只有 $74\%$，说明联合训练破坏了原本的 latent geometry。v2 的第一个假设是：**object-token branch 不应该以破坏 global branch 为代价学习。**

形式上，v2 应该先保证：

$$
\text{WT-v2 global-only performance}
\approx
\text{public LeWM performance}
$$

如果这个条件不成立，后续所有 object-token 增益都很难解释。因为一个低分的 tokenized model 可能不是 token branch 有问题，而是 global path 已经退化。

### 2.2 假设二：每帧独立 soft pooling 不会自然产生 world tokens

v1 的 tokenizer 是 per-frame soft patch pooling。实验显示它产生的是高熵软分区，而不是 object slots。v2 的第二个假设是：**world token 必须通过时间绑定来学习，而不能每帧重新聚类。**

因此 v2 中 token extraction 应该从：

$$
S_t = q_\phi(H_t)
$$

变成：

$$
S_t, A_t = q_\phi(H_t, \tilde{S}_t)
$$

其中 $H_t$ 是当前帧 patch features，$\tilde{S}_t$ 是来自上一帧 slots 或 dynamics prior 的当前帧 slot initialization。也就是说，tokenizer 的任务不再是“这帧该怎么聚类”，而是“上一帧世界里已有这些实体，它们现在在哪里”。

### 2.3 假设三：slots 需要 dense SSL feature reconstruction 才能获得 objectness

v1 只靠 entity prediction / Chamfer 和 balance regularization 学 token，这个训练信号太弱。近年的 self-supervised object-centric learning 研究反复说明，真实图像/视频中的 object slots 更容易从 DINO / DINOv2 / MAE / foundation feature reconstruction 中涌现，而不是从 RGB reconstruction 或简单聚类中涌现。

v2 的第三个假设是：**object-token branch 应该通过重建 frozen/self-supervised teacher patch features 获得 objectness，而不是只靠 planning loss。**

形式上，slot decoder 应该重建 teacher feature：

$$
L_{feat}
=
\frac{1}{BTN}
\sum_{b,t,i}
\left\|
D(S_t^b, p_i)
-
\text{sg}(h_{t,teacher}^{b,i})
\right\|_2^2
$$

这里 $D$ 是 slot-to-feature decoder，$p_i$ 是 patch position，$h_{t,teacher}^{b,i}$ 是 frozen teacher patch feature，`sg` 表示 stop-gradient。

### 2.4 假设四：object tokens 只有在 cost 与任务距离相关后才应该进入 CEM

v1 中 entity-only 只有 $14\%$，高权重 entity cost 会严重伤害 CEM，但小权重 entity cost 有弱增益。这说明 token cost 不能默认被当成 goal distance。v2 的第四个假设是：**slot cost 必须先通过 task-distance correlation 和 paired CEM ablation 被校准，才能进入 planning。**

需要显式测试：

$$
\rho(C_{slot}, d_{task})
$$

以及：

$$
\rho(C_{global} + \lambda C_{slot}, d_{task})
>
\rho(C_{global}, d_{task})
$$

其中 $\rho$ 是 Spearman rank correlation，$d_{task}$ 是环境状态中的真实任务距离或 success proxy。只有当 slot cost 和真实任务进展正相关，并且和 global cost 组合后提升相关性，slot cost 才有资格参与 CEM。

### 2.5 假设五：object tokens 的价值不一定在 vanilla PushT 上完全体现

PushT 是一个单主要物体 pushing 任务，public LeWM 已经接近 ceiling。v2 在 PushT 上的首要目标应是“不破坏 global baseline，并在难例或 stress setting 上提供增益”。真正证明 object tokens 价值的环境，应该包含多物体、遮挡、distractors、接触链式传播和局部目标。v2 应先在 PushT 上建立 token 质量和 cost calibration，再迁移到更适合 object-centric world model 的 stress tests。

---

## 3. WT-LeWM v2 的总体方法

WT-LeWM v2 的方法应从 v1 的“global token + entity tokens 混合成一个统一 token state”改成双分支结构。v1 的结构是：

$$
\text{image}
\rightarrow
[g_t, e_t^1, \dots, e_t^K]
\rightarrow
\text{shared token predictor}
$$

v2 应该是：

$$
\text{image}
\rightarrow
\begin{cases}
 g_t = f_g(x_t) & \text{protected global branch} \\
 S_t = f_s(H_t, \tilde{S}_t) & \text{temporal object-token branch}
\end{cases}
$$

其中 global branch 尽量复用原 LeWM 的 encoder、projector 和 predictor。object-token branch 使用 patch features $H_t$，通过 temporal Slot Attention 得到 object slots 和 register slots：

$$
S_t
=
\{s_t^1, \dots, s_t^{K_o}, r_t^1, \dots, r_t^{K_r}\}
$$

$K_o$ 是 object slots 数量，$K_r$ 是 register/background slots 数量。对于 PushT，建议 v2 最小版本使用：

$$
K_o = 3, \quad K_r = 1
$$

三个 object slots 对应 T-block、pusher、goal/foreground relevant object 的可能分解，一个 register/background slot 用于吸收桌面、背景、边界和 residual features。register slot 参与 feature reconstruction，但默认不参与 planning cost。

---

## 4. Protected Global Branch

v2 的第一原则是保护原始 LeWM global branch。当前 public LeWM checkpoint 在 default PushT eval 上达到 $98\%$，而 WT-v1 global-only 只有 $74\%$。这说明 v1 的联合训练破坏了 global latent。因此 v2 不能继续把 global token 和 entity tokens 完全耦合。

v2 的 global branch 应保留原始 LeWM 形式：

$$
g_t = f_{cls}(x_t)
$$

$$
\hat{g}_{t+1} = P_g(g_{\leq t}, a_{\leq t})
$$

其训练目标保持 LeWM 风格：

$$
L_{global}
=
\|\hat{g}_{t+1} - \text{sg}(g_{t+1})\|_2^2
+
\lambda_{sig} L_{SIGReg}(g)
$$

v2 的推荐实现策略是先加载 public LeWM，然后采用以下两种方案之一。

第一种是保守方案：冻结 global encoder、global projector 和 global predictor，只训练 slot branch。这个方案最适合 v2 第一阶段，因为它保证 global-only planning 不退化，方便观察 slot branch 是否真的学到对象性。

第二种是半保守方案：global branch 用很小学习率微调，同时引入 distillation 约束，把 WT-v2 的 global latent 拉回 public LeWM 的 latent geometry：

$$
L_{distill}
=
\|g_t - \text{sg}(g_t^{public})\|_2^2
+
\|\hat{g}_{t+1} - \text{sg}(\hat{g}_{t+1}^{public})\|_2^2
$$

v2 初期应优先使用第一种保守方案。只有当 slot branch 学到稳定对象后，再考虑半保守 joint finetuning。

---

## 5. Temporal Object-Token Branch

v2 的 object-token branch 要替换掉 `WorldTokenizerLite`。当前 tokenizer 的问题不是单纯 temperature 太高，而是它缺少 iterative binding、时间先验和对象级训练信号。v2 应使用 Temporal Slot Attention。

### 5.1 Temporal Slot Attention 的状态更新

每一帧的 slots 不应该从固定 learned queries 重新开始，而应该由上一帧 slots 或 dynamics prior 初始化：

$$
\tilde{S}_t
=
\begin{cases}
S_{init} & t = 0 \\
\text{GRU}(S_{t-1}, a_{t-1}) & t > 0
\end{cases}
$$

然后通过 Slot Attention 在当前 patch features 上迭代 refinement：

$$
S_t, A_t = \text{SlotAttention}(H_t, \tilde{S}_t)
$$

其中 $A_t \in \mathbb{R}^{N \times (K_o+K_r)}$ 是 patch-to-slot assignment。这个结构会把 tokenizer 的归纳偏置从“当前帧静态聚类”改成“跨帧对象追踪”。

### 5.2 object slots 和 register slots 的分工

v1 中所有 entity tokens 都被等权当作 planning entities，这是危险的。v2 应显式区分 object slots 和 register slots：

$$
S_t = O_t \cup R_t
$$

其中：

$$
O_t = \{s_t^1, \dots, s_t^{K_o}\}
$$

$$
R_t = \{r_t^1, \dots, r_t^{K_r}\}
$$

object slots 参与 temporal consistency、slot dynamics、action gating 和 planning diagnostics。register slots 主要参与 feature reconstruction，用来吸收背景、静态区域、纹理、边缘和无法干净对象化的 residual information。默认情况下，register slots 不进入 CEM goal cost，或者以极小权重进入。

这个设计的动机是避免 v1 中的高熵均匀占用问题。真实对象面积本来就不均匀，T-block、pusher 和 goal dot 都很小，背景占据绝大多数图像面积。强制所有 slots 接近均匀 occupancy 会惩罚小物体 slot。v2 应改用 batch-level alive regularization，只防止 slot 长期死亡，而不是要求每张图均匀使用所有 slots：

$$
L_{alive}
=
\sum_k
\max(0, \epsilon - \bar{o}_k)^2
$$

其中：

$$
\bar{o}_k
=
\frac{1}{BTN}
\sum_{b,t,i} A_{b,t,i,k}
$$

这个 loss 的含义是：如果某个 slot 在一个 batch 或一段视频里完全不用，才惩罚；但不要求小物体 slot 占大面积。

### 5.3 assignment sharpness 的处理

v1 的 normalized cosine logits 在 $\tau=1.0$ 下天然很软。v2 可以使用 learnable logit scale 或较低 temperature：

$$
A_{i,k}
=
\text{softmax}_k(\alpha \cdot \text{sim}(h_i, q_k))
$$

其中 $\alpha$ 是可学习的 positive scale，或者等价地使用较低 temperature $\tau = 1/\alpha$。但这只是必要条件，不是充分条件。更 sharp 的 assignment 不代表 objectness；它必须和 temporal initialization、feature reconstruction 和 temporal consistency 一起使用。

---

## 6. Slot Feature Reconstruction：让 slots 具有对象语义

v2 不应该重建 RGB。RGB reconstruction 很容易把模型带向颜色、纹理和背景细节。v2 应该借鉴 DINOSAUR / FT-DINOSAUR 风格，让 slots 重建 frozen self-supervised patch features。

给定 teacher patch features：

$$
H_{t,teacher} = \{h_{t,teacher}^1, \dots, h_{t,teacher}^N\}
$$

slot decoder 预测每个 patch 的 feature：

$$
\hat{h}_t^i = D(S_t, p_i)
$$

feature reconstruction loss 是：

$$
L_{feat}
=
\frac{1}{BTN}
\sum_{b,t,i}
\left\|
\hat{h}_{b,t}^i
-
\text{sg}(h_{b,t,teacher}^i)
\right\|_2^2
$$

teacher feature 可以有三种选择。第一种是 frozen DINOv2 patch features，它更接近通用 object-centric feature；第二种是 frozen public LeWM encoder 的 patch features，它和当前 domain 更一致；第三种是 EMA teacher encoder，但这个选择更复杂，初期不建议。v2 第一版应优先比较 frozen DINOv2 teacher 和 frozen LeWM patch teacher。

feature decoder 的作用不是为了生成好看的图，而是为了给 slots 一个 dense explanatory pressure。如果没有这个 loss，slots 可以继续变成几个预测友好的全局平均向量；有了 dense feature reconstruction，slots 必须解释 patch-level content，才更可能学到对象边界和 foreground/background 分离。

---

## 7. Temporal Consistency 与 Slot Contrast

Temporal Slot Attention 提供了时间归纳偏置，但还需要训练信号让 slot identity 稳定。v2 应加入轻量 temporal consistency / contrastive loss。

第一个 loss 是 same-slot temporal contrast。对于相邻帧，同一个 slot index 应该代表同一个对象，因此 $s_t^{b,k}$ 和 $s_{t+1}^{b,k}$ 应该接近，而与其他 batch 或其他 slot 的表示应保持区分：

$$
L_{contrast}
=
-
\sum_{b,t,k}
\log
\frac{
\exp(\text{sim}(s_t^{b,k}, s_{t+1}^{b,k}) / \tau_c)
}{
\sum_{b',k'}
\exp(\text{sim}(s_t^{b,k}, s_{t+1}^{b',k'}) / \tau_c)
}
$$

这个 loss 要谨慎使用。它只有在 Temporal Slot Attention 已经通过上一帧 slot 初始化提供了初步 identity 后才合理。如果每帧 slot 完全独立，强行固定 slot index 可能会把模型推坏。因此 v2 的训练顺序应该是先做 temporal tokenizer，再小权重加入 slot contrast。

第二个 loss 是 temporal feature similarity。它借鉴 VideoSAUR 的思想：相邻帧中 patch 的 feature similarity 可以作为一种弱 correspondence signal。定义 teacher feature affinity：

$$
S_{t,t+1}^{ij}
=
\text{sim}(h_t^i, h_{t+1}^j)
$$

slot assignment 诱导出的 affinity 是：

$$
\hat{S}_{t,t+1}^{ij}
=
\sum_k A_t^{i,k} A_{t+1}^{j,k}
$$

loss 是：

$$
L_{temp-sim}
=
\|\hat{S}_{t,t+1} - \text{sg}(S_{t,t+1})\|_2^2
$$

它的直觉是：如果两个 patch 跨帧属于同一个持续对象，它们应该能够被同一个 slot assignment 解释。这个 loss 对 PushT 这样的动作任务尤其重要，因为 pusher 和 T-block 的运动是任务核心。

---

## 8. Slot Dynamics 与 Block-Causal Predictor

v1 中 `TokenARPredictor` 把 time 和 token 两个维度 flatten 后使用普通 causal mask。这会让同一帧内部的 token 因为 index 顺序获得不同信息访问权限。v2 应修成 block-causal predictor。

理想的 attention mask 是：

$$
\mathcal{M}((t_q,m_q),(t_k,m_k))
=
\mathbf{1}[t_k \leq t_q]
$$

也就是说，query token 可以看所有过去帧 token，也可以看同一帧所有 token，但不能看未来帧 token。同一帧内 tokens 是 set，不应该有顺序偏置。

更简单且更清晰的实现是 factorized predictor：先在每一帧内部做 set-level token mixing，再在时间维度上做 causal dynamics：

$$
\bar{S}_t = \text{SetMixer}(S_t)
$$

$$
\hat{S}_{t+1} = \text{TemporalDynamics}(\bar{S}_{\leq t}, a_{\leq t})
$$

slot dynamics loss 不应该只做 one-step。v1 的验证 loss 很好，但 CEM rollout 失败，说明 one-step prediction 和 multi-step planning 之间有 gap。v2 应记录并优化 multi-step rollout：

$$
L_{slot-dyn}
=
\sum_{h=1}^{H}
\alpha_h
 d(\hat{S}_{t+h}, \text{sg}(S_{t+h}))
$$

初始 $H=1$，稳定后增加到 $H=3$ 或 $H=5$。距离 $d$ 初期可以使用 same-slot MSE，因为 Temporal Slot Attention 目标就是保持 slot identity。如果 identity 仍然不稳定，可以辅助使用 small-weight Chamfer，但 Chamfer 不应成为长期主目标，因为它会掩盖 slot identity 问题。

---

## 9. Action-to-Slot Gating 与 Relation Dynamics

PushT 是 action-conditioned world modeling。v1 中 action conditioning 通过 predictor 作用于整个 token sequence，但它没有显式学“动作影响哪个对象”。v2 应加入 action-to-slot gating，使 action influence 更稀疏、更对象化。

定义每个 slot 的 action relevance：

$$
w_t^k
=
\text{softmax}_k
\left(
\text{MLP}(s_t^k, a_t)
\right)
$$

slot update 可以写成：

$$
\hat{s}_{t+1}^k
=
s_t^k
+
w_t^k \Delta_\theta(s_t^k, a_t, R_t)
$$

其中 $R_t$ 是 relation features：

$$
r_t^{ij}=R_\theta(s_t^i, s_t^j)
$$

这个设计的直觉是：action 直接影响 pusher slot，然后通过 contact relation 影响 T-block slot；background/register slots 不应该被 action 大幅改变。v2 不必一开始做复杂物理图网络，但至少应该记录 action gate 的分布，检查它是否集中在 pusher / interaction-relevant slots，而不是平均作用到所有 slots。

---

## 10. Planning Cost：从 all-entity Chamfer 改成 calibrated object-slot cost

v1 默认 cost 是：

$$
C_{v1}
=
C_{global} + 1.0 C_{entity-chamfer}
$$

实验已经证明这个 cost 不可靠。v2 的 planning cost 应该改成：

$$
C
=
C_g
+
\lambda
\sum_{k \in \mathcal{O}}
\alpha_k C_k
$$

其中 $C_g$ 是 global LeWM cost，$\mathcal{O}$ 是 object slots，不包含 register/background slots，$\alpha_k$ 是 slot relevance weight，$\lambda$ 是小权重。

如果 Temporal Slot Attention 已经提供稳定 identity，slot cost 应优先使用 same-slot distance：

$$
C_k
=
\|\hat{s}_T^k - s_{goal}^k\|_2^2
$$

如果 slot identity 还不稳定，可临时使用 object-only Chamfer：

$$
C_{object-set}
=
\text{Chamfer}(\hat{O}_T, O_{goal})
$$

但这是过渡方案，不是最终目标。

规划时应先固定 global-only，然后 sweep 小权重：

$$
\lambda \in \{0, 0.003, 0.01, 0.03, 0.1\}
$$

只有当 $C_{slot}$ 与真实任务距离正相关，并且 $C_g + \lambda C_{slot}$ 比 $C_g$ 的 rank correlation 更好，才允许把 slot cost 纳入正式 CEM。

---

## 11. 训练流程：分阶段而不是一次性 joint train

v2 不应该从第一天就端到端 joint train 所有模块。v1 已经证明，直接 joint training 会破坏 global branch，并且难以判断 token branch 的真实价值。v2 应分三个主要阶段。

### 11.1 Stage 1：Global-preserving slot pretraining

第一阶段的目标不是提升 PushT success rate，而是让 object-token branch 学到清晰、时间稳定的 slot。此阶段应加载 public LeWM 并冻结 global branch。slot branch 使用 frozen teacher patch features 训练，不让 slot loss 反向破坏 CLS global latent。

训练目标是：

$$
L_{stage1}
=
\beta L_{feat}
+
\gamma L_{contrast}
+
\eta L_{temp-sim}
+
\mu L_{alive}
$$

初期可以先只用 $L_{feat}$ 和 $L_{alive}$，等 reconstruction 稳定后加入 $L_{contrast}$ 和 $L_{temp-sim}$。这个阶段应训练到 token visualization 显示 object slots 不再是全图淡色软混合，而是能稳定覆盖 T-block、pusher、goal marker 或 foreground-relevant regions。

Stage 1 的成功不是看 CEM 分数，而是看 token diagnostics。若 object slots 仍然主要是固定空间模板，或者 assignment 仍然接近最大熵，就不应该进入 Stage 2。

### 11.2 Stage 2：Slot dynamics training

第二阶段的目标是让 object slots 不只是解释图像内容，还能预测未来对象状态。此阶段加入 slot dynamics predictor 和 action-to-slot gating。

训练目标变成：

$$
L_{stage2}
=
L_{stage1}
+
\delta L_{slot-dyn}
+
\kappa L_{gate-reg}
$$

$L_{gate-reg}$ 可以是 action gate sparsity 或 entropy regularization，目标是避免 action 均匀作用到所有 slots：

$$
L_{gate-reg}
=
\frac{1}{BT}\sum_{b,t} H(w_t^b)
$$

这里可以根据需要最小化或约束 gate entropy，使 action influence 更稀疏。Stage 2 需要记录 teacher-forced one-step error 和 autoregressive multi-step error。不能只看 one-step validation loss，因为 v1 的 one-step loss 已经很好，但 CEM rollout 仍然失败。

### 11.3 Stage 3：Calibrated slot planning

第三阶段不应立刻再训练模型，而是先做 eval-time cost calibration。使用同一个 checkpoint，在固定 eval episodes 上 sweep：

$$
C = C_g + \lambda C_{slot}
$$

记录 success rate、paired gains/losses、cost-task correlation、CEM selected candidates 的 cost decomposition，以及 failure videos。只有在多个 seeds 下 small slot cost 带来净增益，并且没有明显 cost exploitation，才把该 cost 作为正式 v2 planning objective。

---

## 12. 实验计划：围绕假设设计，而不是只报最终分数

v2 的实验计划要回答五个问题：global branch 是否被保住；slot 是否真正 objectized；slot dynamics 是否稳定；slot cost 是否和任务相关；slot cost 是否能改善 planning。

### 12.1 实验 A：Global preservation

实验 A 的目标是验证 v2 没有破坏原始 LeWM 的强 global latent。这个实验必须在所有 slot branch 改动后都运行。具体做法是在 v2 checkpoint 上关闭 slot planning cost，只使用 global-only：

$$
C = C_g
$$

评估使用 codebase default PushT eval settings，并至少跑 seed 42 的 50 episodes。更稳妥的版本是跑 3 个 seeds，每个 50 episodes。记录 public LeWM、v1 WT global-only、v2 WT global-only 的 success rate 和 paired comparison。

需要记录的指标包括：default eval success rate、episode-level success/failure、both success、both fail、v2-only、public-only、CEM solve time、global prediction loss、global rollout error、global cost 与 task distance 的 Spearman correlation。

判断假设成立的标准是：v2 global-only 在默认 PushT 上接近 public LeWM。单 seed 50 episodes 下，v2 global-only 应至少达到 $95\%$，或者和 public LeWM 的 paired net delta 不超过 2 个 episode。多 seed 下，v2 global-only 平均分不应比 public LeWM 低超过 3 个百分点。如果做不到，说明 v2 仍然破坏了 global branch，不能进入正式 slot planning comparison。

可视化方面，应保存 global-only 失败 cases 的 videos，并和 public LeWM 的同 episode videos 对比。这里的重点不是 token overlay，而是确认 global branch 本身是否退化。如果 global-only 已经失败很多，优先修保护策略，而不是继续调 slot cost。

### 12.2 实验 B：Token objectness 与 assignment 质量

实验 B 的目标是确认 object slots 不再是 v1 那种高熵全图软分区。这个实验应在 Stage 1 后运行，不依赖 planning。

需要记录 assignment entropy，但不能只看 entropy。v1 的问题就是 occupancy 看起来健康，但 objectness 不健康。因此 v2 必须额外记录每个 patch 的最大 assignment probability：

$$
p_{max}(i)=\max_k A^{i,k}
$$

并统计 mean、median、p90、p95。还要记录 object slots 和 register slots 的 occupancy、effective tokens、dead slot rate、slot center-of-mass、slot spatial-template correlation。

spatial-template correlation 用于判断 token 是否只是固定位置模板。对每个 slot，计算全数据平均 assignment map：

$$
\bar{A}^k(x,y)=\mathbb{E}_{frames}[A_t^k(x,y)]
$$

再计算每帧 assignment 和平均模板的相关性：

$$
\rho_t^k = \text{corr}(A_t^k, \bar{A}^k)
$$

如果 $\rho_t^k$ 很高，说明 token 基本和图像内容无关，只是固定空间分区。v2 希望 object slots 的 spatial-template correlation 比 v1 明显下降；register/background slot 可以有较高模板相关性，因为它就是用来吸收背景的。

PushT 有 state，因此可以构造粗 object masks。即使没有像素级真值 mask，也可以根据 T-block、pusher 和 goal 的位置生成粗略 bounding box 或 disk mask。对每个 slot 和 object mask $M_o$，记录 coverage 和 purity：

$$
\text{coverage}(k,o)
=
\frac{\sum_i A^{i,k} M_o^i}{\sum_i M_o^i}
$$

$$
\text{purity}(k,o)
=
\frac{\sum_i A^{i,k} M_o^i}{\sum_i A^{i,k}}
$$

coverage 表示 object 是否被某个 slot 覆盖，purity 表示该 slot 是否主要集中在该 object 上。对于小物体，purity 不一定很高，因为 mask 粗糙且 object 面积小，但至少应出现稳定的 object-slot correspondence。

可视化必须包括：原图、argmax assignment、每个 slot 的 soft mask、$p_{max}$ heatmap、object/register slot 分组显示、slot center trajectory、coverage/purity matrix、时间序列 overlay video。v1 的截图说明 argmax alone 会误导，因为 assignment 很软；因此 v2 的 visualization 必须同时显示 soft mask 和 $p_{max}$。

判断假设成立的标准是：object slots 的 normalized entropy 比 v1 明显下降，mean $p_{max}$ 明显高于 v1；至少有一个 slot 稳定覆盖 T-block，另一个 slot 稳定覆盖 pusher 或 interaction-relevant region；register slot 吸收大部分背景；object slots 的 spatial-template correlation 低于 register slot；连续帧中同一 slot 的 center trajectory 平滑，identity switch 频率低。

### 12.3 实验 C：Temporal identity 与 slot consistency

实验 C 的目标是确认 temporal Slot Attention 真正解决了每帧独立聚类导致的 identity 不稳定问题。这个实验应在视频 clips 上运行，最好覆盖成功 episodes、失败 episodes 和随机训练 clips。

需要记录 same-slot cosine similarity：

$$
\text{sim}_{same}(t,k)=\text{cos}(s_t^k,s_{t+1}^k)
$$

也要记录 cross-slot similarity matrix：

$$
M_t^{k,l}=\text{cos}(s_t^k,s_{t+1}^l)
$$

如果 slot identity 稳定，$M_t$ 的对角线应该显著强于非对角线。可以定义 identity margin：

$$
\Delta_{id}
=
\frac{1}{TK}
\sum_{t,k}
\left(
M_t^{k,k} - \max_{l \neq k} M_t^{k,l}
\right)
$$

还应记录 mask-level temporal consistency。没有 optical flow 时，可以先用相邻帧 nearest-neighbor feature matching 作为弱 correspondence，或者直接记录相邻帧同 slot mask 的 IoU / cosine similarity。若有条件，可以使用 PushT state 做粗 alignment。

判断标准是：object slots 的 identity margin 为正且稳定；slot center-of-mass 轨迹随对象运动而变化，不是固定位置；同一 object 在遮挡或接触前后不频繁切换 slot；slot contrast loss 降低后，不同 slots 之间的 redundancy 下降。

可视化应包括连续 32 或 64 帧的 slot overlay video、slot center trajectory plot、cross-slot similarity heatmap over time、identity switch annotations。对于 v1 失败的 19 个 public-LeWM-only episodes，应优先生成这些可视化，因为它们最能暴露 token 是否在难例中失效。

### 12.4 实验 D：Dense feature reconstruction 是否提升 objectness

实验 D 的目标是检验 $L_{feat}$ 是否真的让 slots 更对象化。需要做 ablation：

$$
\text{Temporal Slot only}
$$

$$
\text{Temporal Slot} + L_{feat}
$$

$$
\text{Temporal Slot} + L_{feat} + L_{contrast}
$$

$$
\text{Temporal Slot} + L_{feat} + L_{contrast} + L_{temp-sim}
$$

每个版本都不急着跑 CEM，而是先比较 token objectness metrics。记录 feature reconstruction loss、object coverage/purity、assignment entropy、mean $p_{max}$、spatial-template correlation、slot redundancy、register occupancy。

还要可视化 reconstruction residual map。如果 residual 长期集中在 T-block 或 pusher 上，说明 slots 没有解释关键 objects；如果 residual 主要在背景边缘或不重要纹理上，说明 object slots 已经捕捉到关键 foreground。

判断标准是：加入 $L_{feat}$ 后，object coverage/purity 提升，spatial-template correlation 下降，register slot 更集中吸收背景，object slots 不再均匀铺满全图。加入 $L_{contrast}$ 后，同一 slot 跨帧相似度提高，不同 slot redundancy 降低。加入 $L_{temp-sim}$ 后，运动一致区域更稳定地被同一 slot 解释。

### 12.5 实验 E：Slot dynamics 与 multi-step rollout

实验 E 的目标是避免 v1 的 one-step validation loss 好看但 CEM rollout 失败的问题。需要在 expert action trajectories 上做 teacher-forced 和 autoregressive rollout diagnostics。

对于 horizon $h \in \{1,2,3,5,10\}$，记录 global 和 slot 的 rollout error：

$$
E_h^g = \|\hat{g}_{t+h} - g_{t+h}\|_2^2
$$

$$
E_h^s = d(\hat{S}_{t+h}, S_{t+h})
$$

其中 $d$ 优先使用 same-slot MSE，如果 identity 不稳定则同时报告 Chamfer。需要分别记录 teacher-forced one-step error 和 autoregressive multi-step error。还要记录 action-to-slot gate：每个 action step 中 $w_t^k$ 的分布、gate entropy、被 action 影响最大的 slot、gate 与 pusher/T-block slot 的对应关系。

判断标准是：slot one-step error 下降不够，multi-step error 也必须不快速爆炸。理想情况下，object slots 的 multi-step error 增长应比 v1 entity tokens 更慢；action gate 应主要集中在 pusher / contact-relevant slot，而不是平均分布在所有 slots；register/background slot 的 dynamics 应相对稳定。

可视化包括：horizon-error curve、global vs slot rollout error curve、predicted slot overlay rollout、action gate heatmap over time、slot influence graph。如果模型在 h=1 表现好但 h=5 明显爆炸，说明 predictor 仍然不适合 CEM，需要先修 dynamics 而不是接入 planning。

### 12.6 实验 F：Planning cost correlation

实验 F 是 v2 最关键的 planning 前置实验。它不直接问“success rate 多高”，而是问 slot cost 是否是一个合理的 goal distance。

对每个 eval episode，采样 CEM candidate trajectories 或固定一组 action candidates，记录每条 candidate 的：

- $C_g$：global cost；
- $C_{slot}$：object-slot cost；
- $C_g + \lambda C_{slot}$：mixed cost；
- true final task distance；
- final success label；
- CEM selected rank；
- selected trajectory video。

计算：

$$
\rho(C_g, d_{task})
$$

$$
\rho(C_{slot}, d_{task})
$$

$$
\rho(C_g + \lambda C_{slot}, d_{task})
$$

如果 $C_{slot}$ 与 $d_{task}$ 不相关甚至负相关，slot cost 不应进入 CEM。即使 slot visualization 看起来不错，也不能说明它适合规划。

判断标准是：$C_{slot}$ 至少应与 task distance 有正相关；$C_g + \lambda C_{slot}$ 的相关性应高于 $C_g$；selected candidate 不应出现明显“latent cost 很低但真实任务失败”的 exploit 行为。若这些条件不满足，应继续训练 slot dynamics 或修改 slot cost，而不是提高 $\lambda$。

可视化包括 cost-task scatter plot、Spearman correlation table、success/failure candidate rank plot、top-k candidate trajectories 的 cost decomposition、failure episodes 的 overlay videos。

### 12.7 实验 G：Default PushT CEM eval 与 paired ablation

只有当前面实验表明 global branch 被保住、slot objectness 可靠、slot cost 与 task distance 相关后，才进入正式 default PushT CEM eval。

评估使用固定 episodes 和默认 CEM budget。需要比较：

$$
\text{Public LeWM}
$$

$$
\text{WT-v2 global-only}
$$

$$
\text{WT-v2 global} + 0.003\text{ slot}
$$

$$
\text{WT-v2 global} + 0.01\text{ slot}
$$

$$
\text{WT-v2 global} + 0.03\text{ slot}
$$

$$
\text{WT-v2 slot-only}
$$

slot-only 不要求很高，但它不能完全随机。v1 的 entity-only 只有 $14\%$，v2 应该明显高于这个水平，至少能证明 object slots 本身更接近 world state。

主要记录 success rate，但必须同时记录 paired gains/losses。PushT public LeWM 已经接近 ceiling，因此 v2 的重点不是平均分多 1 个百分点，而是不能带来大量 paired losses。若 global + slot 在一些 hard cases 上带来 gains，同时没有明显损失，才说明 slot cost 真的有帮助。

判断标准是：WT-v2 global-only 接近 public LeWM；small slot weight 在多个 seeds 下带来净 gain 或至少不损伤；paired losses 很少；failure videos 中没有明显 cost exploitation。如果 global + slot 低于 global-only，说明 slot cost 仍未校准，不应作为正式结果。

### 12.8 实验 H：Object-token stress tests

PushT 不一定能充分体现 object tokens 的优势。因此 v2 应设计 stress tests。可以从现有 PushT 环境派生几类任务：

第一类是 distractor PushT。在场景中加入无关形状或无关颜色标记，测试 global latent 是否被 distractor 干扰，以及 object slots 是否能聚焦任务对象。

第二类是 multi-object PushT。场景中有多个可推动物体，目标只要求某一个对象到达目标位置。这个任务更适合 object-specific goal cost。

第三类是 occlusion / partial observation。让目标对象短暂被遮挡，测试 temporal slots 是否保持 object permanence。

第四类是 contact-chain pushing。动作先影响 pusher，再影响中间物体，再影响目标物体，测试 relation dynamics。

stress tests 的成功标准是：WT-v2 在这些 object-centric settings 中相对 global-only 有更明显优势。例如 global + slot 比 global-only 平均提升至少 5 个百分点，或者在 paired comparison 中明显减少 object-confusion failures。若 v2 只在 vanilla PushT 上打平，但在 stress tests 上显著提升，就能更好支持 world-token 研究假设。

---

## 13. 必须记录的指标清单

v2 的日志必须比 v1 更丰富。只记录 loss、occupancy 和 entropy 不够。每次训练和评估至少要记录以下指标。

训练阶段记录 global prediction loss、slot feature reconstruction loss、slot dynamics loss、slot contrast loss、temporal similarity loss、alive loss、SIGReg loss。对于 global branch，还要记录 global latent norm、predicted global norm、global rollout error。对于 slot branch，要记录 slot norm、predicted slot norm、object/register slot occupancy、dead slot rate、assignment entropy、normalized entropy、mean/median/p90/p95 $p_{max}$。

objectness 诊断需要记录 rough object coverage/purity、slot spatial-template correlation、slot center-of-mass、slot center velocity、same-slot temporal similarity、cross-slot similarity margin、identity switch count、slot redundancy score、register/background coverage。

planning 诊断需要记录 $C_g$、$C_{slot}$、mixed cost、cost scale ratio、Spearman correlation with task distance、CEM selected candidate rank、success label、paired gains/losses、CEM solve time、failure rows、success rows。

action dynamics 需要记录 action-to-slot gate entropy、top affected slot、gate-object alignment、slot influence matrix、relation attention weights。如果 action gate 长期平均分布或主要落在 background/register slot，说明 slot dynamics 还没有对象化。

---

## 14. 必须生成的可视化

v2 每个 checkpoint 都应该生成一组标准可视化，以避免再次被“看似健康的 entropy/occupancy”误导。

第一类是 token overlay。每个 episode 保存原图、argmax assignment、每个 slot soft assignment、$p_{max}$ heatmap、object/register slot 分组 overlay。argmax 不能单独展示，因为 soft assignment 很容易让 argmax 看起来像分割，但实际 winner probability 很低。

第二类是 temporal visualization。保存连续 32 或 64 帧的 token video，同时画出每个 slot 的 center-of-mass trajectory。对于 pusher 和 T-block，需要对比粗 object mask 或 state projection。

第三类是 matrix visualization。包括 coverage/purity matrix、cross-slot temporal similarity matrix、slot redundancy matrix、action-to-slot gate heatmap、cost correlation scatter plot。

第四类是 planning visualization。对每个 failure episode，保存 public LeWM、v2 global-only、v2 global+slot 的 rollout videos；同时保存 selected action sequence 的 cost decomposition。对于 v1 中 public-LeWM-only 成功的 hard rows，应优先作为 v2 debug set。

---

## 15. 实现改动建议

v2 的代码改动应遵循“先保护 baseline，再逐步加入 slot branch”的顺序。

第一步是把 `WTJEPA` 改成 `ProtectedWTJEPA`。它不再把 global token 和 entity tokens 拼在一起统一 encode/predict，而是拆成两个路径：

$$
\text{global path}: x_t \rightarrow g_t \rightarrow \hat{g}_{t+1}
$$

$$
\text{slot path}: H_t, \tilde{S}_t \rightarrow S_t \rightarrow \hat{S}_{t+1}
$$

第二步是把 `WorldTokenizerLite` 替换成 `TemporalSlotTokenizer`。输入应从 $(B T, N, D)$ 改成 $(B,T,N,D)$，输出 object slots、register slots 和 assignment。它需要支持 previous-slot initialization、learned initialization、Slot Attention iterations、learnable logit scale 和 object/register slot 分组。

第三步是把 `TokenARPredictor` 替换成 `BlockCausalTokenPredictor` 或 factorized predictor，避免同帧 token 顺序偏置。实现时可以先做每帧内部 set mixer，再做时间 causal predictor。

第四步是新增 `SlotFeatureDecoder`，用于重建 frozen teacher patch features。训练脚本需要支持 teacher encoder，teacher encoder 默认 frozen，并且 teacher feature 必须 stop-gradient。

第五步是扩展 eval 的 cost override。v2 需要支持 global-only、slot-only、global+slot、object-only slot、register-excluded slot、single-slot、lambda sweep，并在 eval 输出中记录 cost decomposition。

第六步是扩展 visualization scripts。v1 的 token visualization 已经很有价值，v2 要把它升级成标准诊断工具，自动输出 soft masks、pmax、coverage/purity、temporal center trajectories 和 cost correlation plots。

---

## 16. v2 的最小可行版本

如果资源有限，v2 最小可行版本应该包含以下内容，而不是一次性实现所有高级机制。

架构上，加载 public LeWM 并冻结 global branch。slot branch 使用 $K_o=3$ object slots 和 $K_r=1$ register slot。tokenizer 使用 previous-slot initialization 的 Slot Attention。teacher feature 使用 frozen LeWM patch features 或 DINOv2 patch features。slot predictor 使用 block-causal 或 factorized predictor。planning 默认 global-only，只在 eval-time 做 small slot weight sweep。

训练 loss 初始为：

$$
L
=
\beta L_{feat}
+
\mu L_{alive}
$$

当 feature reconstruction 和 token visualization 稳定后，再加入：

$$
L
=
\beta L_{feat}
+
\gamma L_{contrast}
+
\eta L_{temp-sim}
+
\delta L_{slot-dyn}
+
\mu L_{alive}
$$

planning cost 初始为：

$$
C = C_g
$$

然后 sweep：

$$
C = C_g + \lambda C_{object-slot}
$$

其中：

$$
\lambda \in \{0.003, 0.01, 0.03, 0.1\}
$$

这个最小版本的关键不是立刻刷分，而是证明三个中间结论：global-only 不退化；slots 真的对象化；object-slot cost 和任务距离正相关。

---

## 17. v2 的成功标准

v2 的成功应分层判断。

第一层是 global preservation。WT-v2 global-only 在 default PushT eval 上应接近 public LeWM。若 public LeWM 是 $98\%$，v2 global-only 应至少达到 $95\%$，或在多 seed 平均上不低于 public baseline 超过 3 个百分点。

第二层是 token objectness。object slots 不应继续表现为高熵全图软分区。mean $p_{max}$ 应显著高于 v1，object slots 应稳定覆盖 T-block、pusher 或 goal-relevant regions，register slot 应主要吸收背景。object slots 的 spatial-template correlation 应低于 v1，temporal identity margin 应为正且稳定。

第三层是 slot dynamics。slot rollout error 不应在 h=3 或 h=5 时快速爆炸。action gate 应主要集中在 pusher或 interaction-relevant slots，register slot dynamics 应相对稳定。

第四层是 cost calibration。$C_{slot}$ 应和真实 task distance 正相关，且 $C_g + \lambda C_{slot}$ 的相关性高于 $C_g$。如果 slot cost 和任务距离不相关，即使 visualization 好看，也不能进入 CEM。

第五层是 planning improvement。small slot cost 在多个 seeds 下应带来净 gain 或至少不损伤 global-only。paired losses 必须少，failure videos 不能出现明显 latent-cost exploitation。

第六层是 stress-test advantage。在多物体、distractor、occlusion 或 contact-chain settings 中，WT-v2 应相对 global-only 展示更明显提升。这一层才是真正支持 world-token 研究命题的结果。

---

## 18. 当前不建议继续做的事情

v2 不应继续使用 v1 的 all-entity Chamfer 作为默认 planning cost。v1 已经证明高权重 entity Chamfer 会伤害 CEM，entity-only 表现也很差。

v2 不应继续使用每帧独立的 learned query soft pooling 作为 tokenizer。这个结构没有 temporal identity，也不是真正的 Slot Attention。它很容易学成 spatial basis。

v2 不应继续把 uniform occupancy 当成健康指标。真实对象面积不均匀，小物体 slot 不应该被迫占大面积。balance loss 应从 uniform usage 改成 alive regularization，并引入 register/background slot。

v2 不应一开始使用 $K=6$ object tokens。PushT 的最小对象结构不需要那么多 object slots。过多 slots 更容易 over-fragmentation 或冗余全图混合。

v2 不应只看 final success rate。必须同时看 token objectness、temporal identity、multi-step rollout、cost-task correlation 和 failure visualization。否则很容易再次出现“训练 loss 很好、token usage 很健康、planning 仍然差”的情况。

---

## 19. 最终总结

WT-LeWM v1 最重要的发现是：soft token branch 确实含有一些弱任务信号，小权重时能帮助 global planning；但它没有学成 object/world tokens，高权重进入 CEM 会严重误导规划。v2 的任务不是把 v1 调参调好，而是让 token branch 从 soft patch pooling 变成 temporally grounded object-token representation。

因此，WT-LeWM v2 应该是：

> **Baseline-preserving Temporal Object-Token LeWM：先保护 LeWM global planning 能力，再用 Temporal Slot Attention、SSL feature reconstruction、slot contrast、block-causal dynamics 和 calibrated object-slot cost，逐步学习可对象化、可预测、可规划的 world tokens。**

v2 的最小可行目标不是马上超过 public LeWM 的 PushT ceiling，而是建立一条可靠证据链：global path 不退化；tokens 不是高熵全图软分区；slots 跨帧身份稳定；slot dynamics 可多步 rollout；slot cost 与真实任务距离正相关；small calibrated slot cost 不损伤 CEM，并在 hard cases 或 object-centric stress tests 中提供增益。

只有这条证据链成立，WT-LeWM 的核心研究命题才真正站得住：

$$
\text{Pixels are observations; temporally persistent object tokens are closer to world states.}
$$
