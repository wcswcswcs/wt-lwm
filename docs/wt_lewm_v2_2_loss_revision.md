# WT-LeWM v2.2 损失函数修订版：更接近 LeWM 简约性的结构化预测目标

## 0. 这次修订要解决什么

当前 v2.2 计划里保留了太多 loss：global next、slot next、gate next、slot Chamfer、patch current、patch next、delta patch、active count、duplicate、global SIGReg、slot SIGReg、joint SIGReg 等。这样做虽然把很多合理的约束都写进去了，但会带来两个问题。

第一，训练目标不够清楚。原始 LeWM 的优点是极简：

$$
L_{\text{LeWM}} = L_{\text{pred}} + \lambda L_{\text{SIGReg}}
$$

也就是 latent prediction 加一个防坍塌的 SIGReg。WT-LeWM v2.2 不可能完全只有两个标量项，因为状态已经从单个 global token 变成了 global token + concept slots + dense patch-map decoder，但它仍然应该保持同样的精神：**一个结构化预测目标 + 一个分布正则目标 + 一个很小的 slot 数量约束**。

第二，多个辅助 loss 之间会互相打架。比如，slot Chamfer 默认把 slots 当作无序集合，而 v2.2 的核心假设是同一 slot index 对应同一概念；gate next loss 只有在 slot identity 稳定时才合理；patch current reconstruction 会把模型拉向当前帧重建，而不是未来世界状态预测；delta patch loss 和 patch next focal loss 目标重复；joint SIGReg 把 global token 和 slot token 混在一起，可能干扰两类 token 各自的分布。

因此，本修订版的原则是：**删掉非核心 loss，把训练目标压缩成结构化预测 + SIGReg + optional slot budget，同时为 patch feature map 加入防坍塌约束。**

---

## 1. 最终建议的 v2.2 总 loss

推荐把总目标写成：

$$
L = L_{\text{structured-pred}} + \lambda_{\text{sig}} L_{\text{SIGReg}} + \lambda_{\text{budget}} L_{\text{slot-budget}}
$$

其中：

$$
L_{\text{structured-pred}}
=
L_{\text{global-next}}
+
\alpha_s L_{\text{slot-next}}
+
\alpha_p L_{\text{patch-next-focal}}
$$

而 SIGReg 部分为：

$$
L_{\text{SIGReg}}
=
\lambda_g L_{\text{sig-global}}
+
\lambda_s L_{\text{sig-slot}}
+
\lambda_p L_{\text{sig-patch}}
$$

这样写之后，v2.2 仍然接近 LeWM 的形式：

```text
LeWM:
  prediction loss + SIGReg

WT-LeWM v2.2:
  structured prediction loss + SIGReg + tiny slot budget
```

其中 structured prediction 不只是预测下一帧 global token，还包括：

1. 预测下一帧 global token；
2. 预测下一帧 concept-consistent slots；
3. 用预测出的 global + slots 解码下一帧 dense patch feature map。

---

## 2. 保留的核心 loss

### 2.1 Global next loss

这个 loss 对应原始 LeWM 的核心预测目标：

$$
L_{\text{global-next}}
=
\|\hat{g}_{t+1} - \text{sg}(g_{t+1})\|_2^2
$$

它保证 global token 仍然是一个可预测、可 planning 的 latent state。和当前 v2.1 不同的是，v2.2 中的 $g_t$ 不应该是完全独立的 CLS 分支，而应该融合 slots：

$$
g_t = g_t^{\text{cls}} + F(g_t^{\text{cls}}, \text{Pool}(S_t, m_t), \text{Pool}(R_t))
$$

这样 global next loss 的梯度会反向影响 object-centric representation。

---

### 2.2 Slot next loss

v2.2 的核心假设是 concept-consistent slots，因此 slot prediction 应该使用 same-index loss，而不是 Chamfer：

$$
L_{\text{slot-next}}
=
\frac{
\sum_k m_{t+1}^k \|\hat{s}_{t+1}^k - \text{sg}(s_{t+1}^k)\|_2^2
}{
\sum_k m_{t+1}^k + \epsilon
}
$$

这里 $m_{t+1}^k$ 建议使用 soft gate probability，而不是 hard gate。hard gate 可用于 decoder mask，但 slot next loss 用 soft gate 更稳定。

如果 slot identity 不稳定，这项 loss 会变成噪声；所以它必须配合 concept identity embedding、deterministic init、same-index planning cost，以及 same-index/Hungarian ratio 诊断一起使用。

---

### 2.3 Patch next focal loss

这是 v2.2 与原始 LeWM 最大的不同。LeWM 只要求下一帧 global token 对齐；v2.2 还要求预测出的 global + slots 能解释下一帧 dense patch feature map：

$$
D(\hat{g}_{t+1}, \hat{S}_{t+1}, \hat{m}_{t+1}) \rightarrow \hat{P}_{t+1}
$$

$$
L_{\text{patch-next-focal}}
=
L_{\text{focal-patch}}(\hat{P}_{t+1}, \text{sg}(P_{t+1}))
$$

这项 loss 不能是普通 MSE，因为 patch feature map 大部分区域相似。普通平均误差会让模型优先拟合背景、桌面、静态区域，忽略 pusher、T-block、目标点、接触边界这些小区域。

每个 patch 的基础误差为：

$$
e_i = \|\hat{P}_{t+1,i} - \text{sg}(P_{t+1,i})\|_2^2
$$

或使用 SmoothL1：

$$
\rho_i = \text{SmoothL1}(\hat{P}_{t+1,i}, \text{sg}(P_{t+1,i}))
$$

权重由三部分组成。

#### change-aware weight

强调发生变化的区域：

$$
d_i^{\text{chg}} = \|P_{t+1,i} - P_{t,i}\|_2^2
$$

$$
w_i^{\text{chg}} = 1 + \alpha_{\text{chg}} \left(\frac{d_i^{\text{chg}}}{\frac{1}{N}\sum_j d_j^{\text{chg}} + \epsilon}\right)^{\gamma_{\text{chg}}}
$$

#### hard-patch weight

强调当前预测错的区域：

$$
w_i^{\text{hard}} = 1 + \alpha_{\text{hard}} \left(\frac{\text{sg}(e_i)}{\frac{1}{N}\sum_j \text{sg}(e_j) + \epsilon}\right)^{\gamma_{\text{hard}}}
$$

这里 $e_i$ 必须 stop-gradient，否则模型可能通过改变误差来操纵权重。

#### rarity weight

强调小但特殊的区域：

$$
d_i^{\text{rarity}} = \|P_{t+1,i} - \bar{P}_{t+1}\|_2^2
$$

$$
\bar{P}_{t+1} = \frac{1}{N}\sum_i P_{t+1,i}
$$

$$
w_i^{\text{rarity}} = 1 + \alpha_{\text{rarity}} \left(\frac{d_i^{\text{rarity}}}{\frac{1}{N}\sum_j d_j^{\text{rarity}} + \epsilon}\right)^{\gamma_{\text{rarity}}}
$$

最终：

$$
w_i = \text{clip}(w_i^{\text{chg}} w_i^{\text{hard}} w_i^{\text{rarity}}, 1, w_{\max})
$$

$$
L_{\text{patch-next-focal}} = \frac{\sum_i w_i \rho_i}{\sum_i w_i + \epsilon}
$$

这一个 loss 里已经包含了 delta/change 的思想，因此不建议默认再单独加 $L_\Delta$。

---

## 3. Patch feature map 需要防止坍塌

你提出的“重建 patch 特征也需要防止崩塌”是对的，而且这是 v2.2 必须补上的点。

因为 v2.2 中 patch feature map $P_t$ 来自 trainable encoder：

$$
P_t = E_\theta^{\text{patch}}(x_t)
$$

decoder 又要预测：

$$
\hat{P}_{t+1} = D(\hat{g}_{t+1}, \hat{S}_{t+1})
$$

如果没有 dense feature 的 anti-collapse，模型存在一个坏解：encoder 把所有 patch feature 压成近似常量，decoder 也输出近似常量，patch reconstruction/prediction loss 仍然可能很低，但 object-centric representation 完全失败。

因此，v2.2 不只需要对 global token 和 slots 做 SIGReg，也需要对 patch feature map 做 dense anti-collapse regularization。

---

## 4. Patch features 应该怎么做 SIGReg

### 4.1 对 target patch features 做 Patch SIGReg

最重要的是对 encoder 产生的 patch features 做 SIGReg：

$$
L_{\text{sig-patch-target}}
=
\text{SIGReg}(P_{1:T})
$$

实现时，$P$ 的 shape 是：

```text
P: (B, T, N, D_p)
```

可以 reshape 成 SIGReg 需要的形式：

```python
patch_for_sig = rearrange(patches, "b t n d -> t (b n) d")
```

也就是：

$$
P \rightarrow (T, B \cdot N, D_p)
$$

然后调用原来的 SIGReg。

但是直接对所有 patches 做 SIGReg 可能显存较高，也可能被大量背景 patch 主导。推荐随机采样或重要性采样一部分 patches：

```text
N_sig = 32 或 64 patches per image
```

采样策略可以是：

```text
50% uniform random patches
50% high change / high rarity / high focal-weight patches
```

这样 patch SIGReg 不会只正则背景，也能覆盖小物体和变化区域。

注意：这里不能对 `patches.detach()` 做 SIGReg。Patch SIGReg 的目的就是给 encoder patch features 提供梯度，防止 dense feature collapse。因此应该用在线 encoder 输出的 `patches`。

---

### 4.2 是否要对 reconstructed patch features 做 SIGReg

答案是：**可以，但不应该强。**

重建输出为：

$$
\hat{P}_{t+1} = D(\hat{g}_{t+1}, \hat{S}_{t+1})
$$

如果 target patch features $P_{t+1}$ 已经通过 $L_{\text{sig-patch-target}}$ 保持健康，并且 $L_{\text{patch-next-focal}}$ 要求 $\hat{P}_{t+1}$ 匹配 $P_{t+1}$，那么 reconstructed features 通常不会独立坍塌。

因此默认更推荐：

$$
L_{\text{sig-patch}}
=
L_{\text{sig-patch-target}}
$$

如果发现 decoder 输出非常低方差、patch error 虽然下降但输出 feature map 近似常量，再加一个很小权重的 output SIGReg：

$$
L_{\text{sig-patch-recon}}
=
\text{SIGReg}(\hat{P}_{t+1})
$$

最终：

$$
L_{\text{sig-patch}}
=
L_{\text{sig-patch-target}} + \beta_{\text{recon}} L_{\text{sig-patch-recon}}
$$

其中建议：

$$
\beta_{\text{recon}} \in \{0, 0.05, 0.1\}
$$

也就是说，recon SIGReg 只作为弱辅助，不作为主约束。

原因是：decoder 输出本来就要匹配 target patch features。如果强行让 $\hat{P}$ 自己也服从 isotropic Gaussian，可能和 patch target 的真实分布冲突，导致 decoder 为了满足 SIGReg 而牺牲预测精度。

---

### 4.3 更安全的替代：patch feature statistics matching

如果担心对 recon 做 SIGReg 太硬，可以用 statistics matching 替代：

$$
L_{\text{patch-stat}}
=
\|\mu(\hat{P}) - \text{sg}(\mu(P))\|_2^2
+
\|\sigma(\hat{P}) - \text{sg}(\sigma(P))\|_2^2
$$

其中：

$$
\mu(P)=\frac{1}{BN}\sum_{b,i}P_{b,i}
$$

$$
\sigma(P)=\sqrt{\frac{1}{BN}\sum_{b,i}(P_{b,i}-\mu(P))^2 + \epsilon}
$$

这比直接对 $\hat{P}$ 做 SIGReg 更温和。它只要求 decoder 输出的均值和方差不要坍塌到错误分布，而不强制每个随机投影都近似高斯。

实践建议是：

```text
优先：target patch SIGReg
其次：recon statistics matching
最后：小权重 recon SIGReg
```

---

## 5. State SIGReg 设计

最终 planning state 是：

$$
Y_t = [g_t, S_t^{\text{active}}]
$$

因此至少要做 global SIGReg 和 slot SIGReg。

### 5.1 Global SIGReg

$$
L_{\text{sig-global}} = \text{SIGReg}(g_{1:T})
$$

实现：

```python
sig_global = sigreg(global_emb.transpose(0, 1))
```

这保留原始 LeWM 的稳定机制。

---

### 5.2 Slot SIGReg

如果暂时没有 masked SIGReg：

```python
sig_slot = sigreg(rearrange(object_slots, "b t k d -> t (b k) d"))
```

也就是：

$$
L_{\text{sig-slot}} = \text{SIGReg}(\text{reshape}(S, T, B K, D))
$$

如果已经有 active gate，正式版本应该做 MaskedSIGReg：

$$
L_{\text{sig-slot}} = \text{MaskedSIGReg}(S, m)
$$

这样 inactive slots 不会污染分布，也不会和 gate 机制打架。

---

### 5.3 Joint SIGReg 默认关闭

不建议默认使用：

$$
L_{\text{sig-joint}} = \text{SIGReg}([g_t, S_t])
$$

因为 global token 和 slot token 的语义角色不同，强行混在一起做 SIGReg 可能互相干扰。joint SIGReg 可以保留为 ablation，但默认权重设为 0。

---

## 6. Slot budget 替代 active count loss

当前 active count loss 如果写成：

$$
L_{\text{count}} = \mathbb{E}\sum_k m_t^k
$$

它会一直鼓励少开 slot，可能把小但重要的 object slot 关掉。

更推荐使用 budget range loss：

$$
K_t = \sum_k m_t^k
$$

$$
L_{\text{slot-budget}}
=
\max(0, K_{\min}-K_t)^2
+
\max(0, K_t-K_{\max})^2
$$

这个 loss 的意思是：active slot 数在合理范围内就不惩罚，而不是越少越好。

PushT 起步建议：

```text
K_min = 2
K_max = 4
```

如果 $K_{\max}$ 设成 6 或 8，budget loss 可以防止模型无脑全开 slots；如果场景简单，模型也可以只开 2 到 3 个 slots。

---

## 7. 默认关闭或只作为 metric 的 loss

### 7.1 关闭 slot Chamfer loss

因为 v2.2 使用 concept-consistent slots，slot index 必须有意义。Chamfer 的假设是 slots 无序，这与 fixed-index slot prediction 冲突。

建议：

```yaml
slot_chamfer.weight: 0.0
```

但保留为 metric：

```text
slot_chamfer_loss_metric
same_index_loss_metric
same_index_over_hungarian_metric
```

---

### 7.2 关闭 patch current loss，最多 warmup 用

当前帧重建：

$$
D(g_t,S_t) \rightarrow P_t
$$

可以帮助 decoder warmup，但主训练不应该依赖它，因为我们真正关心的是 predicted next state 能不能解释未来 patch map。

建议：

```yaml
patch_current.weight: 0.0
```

如果训练初期 decoder 完全不稳定，可以只在前 0.5 到 1 个 epoch 设为：

```yaml
patch_current.weight: 0.05 或 0.1
```

之后关掉。

---

### 7.3 关闭单独 delta patch loss

delta 的思想是对的，但建议先合并进 patch next focal loss 的 change-aware weight。也就是让：

$$
L_{\text{patch-next-focal}}
$$

内部通过 $w_i^{\text{chg}}$ 关注变化区域，而不是额外增加一个独立 $L_\Delta$。

建议：

```yaml
delta_patch.weight: 0.0
```

只有当 patch next loss 下降但模型仍忽略小变化区域时，再作为 ablation 打开。

---

### 7.4 关闭 gate next loss

gate next loss 只有在 slot identity 很稳定时才可靠。早期 gate target 本身是模型自生成的，如果 slot 仍在换位，gate BCE 会变成噪声。

建议默认：

```yaml
gate_next.weight: 0.0
```

保留为 metric：

```text
gate_next_bce_metric
```

当 same-index/Hungarian ratio 接近 1 且 per-slot mask 很稳定后，再考虑小权重打开：

```yaml
gate_next.weight: 0.005 或 0.01
```

---

### 7.5 关闭 duplicate loss，先作为 metric

duplicate loss 可以防止多个 slots 表示同一对象，但它也可能错误惩罚 part-level 分解。早期建议只记录不反传。

建议：

```yaml
slot_dup.weight: 0.0
```

保留 metric：

```text
active_slot_cosine_offdiag_mean
active_slot_cosine_offdiag_max
slot_duplicate_metric
```

如果发现多个 active slots 长期覆盖同一对象，再小权重打开。

---

## 8. 推荐的默认权重配置

```yaml
loss:
  global_next:
    weight: 1.0

  slot_next:
    weight: 0.1

  patch_next:
    weight: 0.1
    focal:
      alpha_chg: 2.0
      gamma_chg: 1.0
      alpha_hard: 1.0
      gamma_hard: 1.0
      alpha_rarity: 1.0
      gamma_rarity: 1.0
      w_max: 5.0

  patch_current:
    weight: 0.0      # decoder warmup 可临时设 0.05 或 0.1

  delta_patch:
    weight: 0.0      # 默认并入 patch_next 的 change-aware focal weight

  slot_chamfer:
    weight: 0.0      # 只做 metric

  gate_next:
    weight: 0.0      # identity 稳定后再考虑 0.005 或 0.01

  slot_dup:
    weight: 0.0      # 先 metric，必要时再开

  slot_budget:
    weight: 0.001
    k_min: 2
    k_max: 4

  sigreg:
    global_weight: 0.09
    slot_weight: 0.005
    patch_target_weight: 0.01
    patch_recon_weight: 0.0   # 若 recon collapse，再试 0.001 或 0.005
    joint_weight: 0.0
    kwargs:
      knots: 17
      num_proj: 1024
```

更简洁地看，真正参与主优化的只有：

```text
global_next_loss
slot_next_loss
patch_next_focal_loss
sig_global_loss
sig_slot_loss
sig_patch_target_loss
slot_budget_loss
```

其它 loss 默认作为 metric 或 ablation。

---

## 9. 实现修改建议

### 9.1 训练 forward 中的 loss 组织

推荐把当前一长串 loss 改成下面的结构：

```python
structured_pred_loss = (
    w_global * global_next_loss
    + w_slot * slot_next_loss
    + w_patch * patch_next_focal_loss
)

sigreg_loss = (
    w_sig_global * sig_global_loss
    + w_sig_slot * sig_slot_loss
    + w_sig_patch * sig_patch_target_loss
    + w_sig_recon * sig_patch_recon_loss
)

loss = structured_pred_loss + sigreg_loss + w_budget * slot_budget_loss
```

其它 loss 继续计算，但只 log：

```python
metric_only = {
    "slot_chamfer_loss_metric": slot_chamfer_loss.detach(),
    "patch_current_loss_metric": patch_current_loss.detach(),
    "delta_patch_loss_metric": delta_patch_loss.detach(),
    "gate_next_loss_metric": gate_next_loss.detach(),
    "slot_dup_loss_metric": slot_dup_loss.detach(),
    "sig_joint_loss_metric": sig_joint_loss.detach(),
}
```

---

### 9.2 Patch SIGReg 的实现

假设：

```python
patches: (B, T, N, D)
pred_next_recon: (B, T_pred, N, D)
```

target patch SIGReg：

```python
patch_sig_input = rearrange(patches, "b t n d -> t (b n) d")
sig_patch_target_loss = sigreg(patch_sig_input)
```

如果显存大，可以采样 patches：

```python
idx = sample_patch_indices(...)
patch_sig_input = patches[:, :, idx]
patch_sig_input = rearrange(patch_sig_input, "b t n d -> t (b n) d")
```

注意：不要 detach `patches`。Patch SIGReg 需要给 encoder patch features 提供 anti-collapse 梯度。

recon patch SIGReg 默认关闭。如果打开：

```python
recon_sig_input = rearrange(pred_next_recon, "b t n d -> t (b n) d")
sig_patch_recon_loss = sigreg(recon_sig_input)
```

权重要小。

---

### 9.3 Patch statistics matching 的实现

如果不想对 recon 做 SIGReg，可以用更温和的 statistics matching：

```python
def patch_stat_loss(pred, target, eps=1e-6):
    pred = pred.float()
    target = target.detach().float()
    pred_mu = pred.mean(dim=(0, 1, 2))
    tgt_mu = target.mean(dim=(0, 1, 2))
    pred_std = pred.std(dim=(0, 1, 2))
    tgt_std = target.std(dim=(0, 1, 2))
    return (pred_mu - tgt_mu).pow(2).mean() + (pred_std - tgt_std).pow(2).mean()
```

如果使用这个，就把它放进 `sigreg_loss` 或单独作为 `patch_stat_weight`，默认很小。

---

## 10. 必须新增的防坍塌指标

因为 patch feature map 也可能坍塌，所以需要记录这些指标。

### Patch target health

```text
patch_target_norm_mean
patch_target_norm_std
patch_target_variance_per_dim_mean
patch_target_variance_per_dim_min
patch_target_cosine_offdiag_mean
patch_target_absmax
sig_patch_target_loss
```

### Patch recon health

```text
patch_recon_norm_mean
patch_recon_norm_std
patch_recon_variance_per_dim_mean
patch_recon_variance_per_dim_min
patch_recon_cosine_offdiag_mean
sig_patch_recon_loss_metric
patch_stat_loss_metric
```

### Collapse alarms

```text
patch_target_var_min_below_threshold
patch_recon_var_min_below_threshold
patch_target_near_constant_metric
patch_recon_near_constant_metric
```

一个简单的 near-constant 诊断：

$$
\text{near-constant}(P)=\mathbf{1}[\text{Var}(P)<\tau]
$$

其中 Var 可以是所有 batch、time、patch 上的平均维度方差。

---

## 11. 损失函数 ablation 计划

为了验证简化后的 loss 是否足够，建议做以下 ablation。

### 11.1 Core loss ablation

```text
A: global_next + SIGReg(global)
B: global_next + slot_next + SIGReg(global+slot)
C: B + patch_next_focal
D: C + patch_target_SIGReg
E: D + slot_budget
```

目标是判断每个新增组件是否真的必要。

预期：

- A 是接近 LeWM 的最小 baseline；
- B 检查 concept slots 是否能参与 world prediction；
- C 检查 decoder dense prediction 是否改善 object-centric features；
- D 检查 patch feature collapse 是否被抑制；
- E 检查 adaptive slot 数是否更稳定。

### 11.2 Patch anti-collapse ablation

```text
no patch SIGReg
patch target SIGReg only
patch recon SIGReg only
patch target SIGReg + weak recon stat matching
patch target SIGReg + weak recon SIGReg
```

重点记录：

```text
patch_target_variance_per_dim_min
patch_recon_variance_per_dim_min
patch_next_error_top10_weight
slot mask quality
planning success
```

如果 no patch SIGReg 也不坍塌，可以保持权重很小；如果 patch variance 很快掉低，patch SIGReg 就必须保留。

### 11.3 Patch loss ablation

```text
plain MSE
focal hard only
focal change only
focal rarity only
change + hard + rarity
change + hard + rarity + top-k hard patch metric
```

重点看小区域变化误差，而不是全图平均误差。

### 11.4 Removed loss ablation

这些 loss 默认关闭，但可单独测试：

```text
+ patch_current warmup
+ delta_patch_loss
+ gate_next_loss
+ slot_dup_loss
+ sig_joint_loss
+ slot_chamfer_loss
```

判断原则：如果某个 loss 不能改善 identity、decoder anti-collapse、planning correlation 或 success rate，就不要放进默认配置。

---

## 12. 更新后的成功标准

v2.2 损失函数修订后，成功标准也要更新。

### 第一层：loss 简约且稳定

```text
主优化 loss 不超过 7 个非零子项
loss finite，无 NaN
global_next、slot_next、patch_next 都下降
SIGReg 不爆炸
slot_budget 不主导总 loss
```

### 第二层：patch features 不坍塌

```text
patch_target_variance_per_dim_min 不接近 0
patch_recon_variance_per_dim_min 不接近 0
patch_target_cosine_offdiag_mean 不接近 1
patch_recon_cosine_offdiag_mean 不接近 1
patch SIGReg 有效降低 collapse 指标
```

### 第三层：decoder 不是位置 shortcut

```text
pos_only_recon_delta 显著为正
slot_shuffle_recon_delta 显著为正
patch_next focal weight 聚焦小物体/变化/接触区域
```

### 第四层：concept slots 仍然稳定

```text
same-index/Hungarian ratio 接近 1
slot switch rate 下降
per-slot masks/gates/centers 稳定
```

### 第五层：planning 受益

```text
slot cost 与真实 task distance 正相关
global + small same-index slot cost 不低于 global_only
global + same-index slot cost 优于 global + Chamfer slot cost
paired gains 多于 paired losses
```

---

## 13. 最终修订总结

v2.2 不应该继续使用十几个 loss 的大杂烩。它应该回到 LeWM 的精神：**预测目标 + SIGReg**。

区别在于，WT-LeWM v2.2 的预测目标是结构化的：

$$
[g_t, S_t] \rightarrow [g_{t+1}, S_{t+1}] \rightarrow P_{t+1}
$$

因此最终默认 loss 应该是：

$$
L =
L_{\text{global-next}}
+\alpha_s L_{\text{slot-next}}
+\alpha_p L_{\text{patch-next-focal}}
+\lambda_g L_{\text{sig-global}}
+\lambda_s L_{\text{sig-slot}}
+\lambda_p L_{\text{sig-patch-target}}
+\lambda_b L_{\text{slot-budget}}
$$

其中 patch feature map 也必须防坍塌。最重要的是对 encoder patch features $P_t$ 做 Patch SIGReg；对 reconstructed patch features $\hat{P}_{t+1}$ 可以使用弱 recon SIGReg 或更温和的 statistics matching，但不应强行把 decoder 输出作为主要 SIGReg 对象。

默认关闭：

```text
slot_chamfer_loss
patch_current_loss
delta_patch_loss
gate_next_loss
slot_dup_loss
sig_joint_loss
```

这些只作为 metrics 或 ablations。这样 v2.2 的训练会更清楚、更接近 LeWM 的简约性，同时又保留 global+slot+dense patch-map prediction 的核心优势。
