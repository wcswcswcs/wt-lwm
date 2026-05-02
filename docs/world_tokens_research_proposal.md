# 从视频像素中学习可预测的 World Tokens

**研究方案版本：v0.1**  
**主题方向：Video Representation Learning / World Models / Spatial Intelligence / Object-Centric Learning**  
**说明：本版本重点阐述研究目标、motivation 和高层方法思路，暂不展开具体模型结构、损失函数实现、训练细节与实验协议。**

---

## 0. 暂定题目

### 中文题目

**从像素到世界状态：基于视频的动态充分 World Token 表征学习**

也可以更短一些：

**World Tokens from Pixels：从视频中发现可预测的世界状态单位**

### 英文题目

**World Tokens from Pixels: Learning Dynamically Sufficient World Representations from Video**

或：

**World-Tokenized Joint-Embedding World Models**

---

## 1. 核心摘要

当前 3D 视觉、视频理解、机器人学习和 embodied AI 领域都在寻找一种能够支撑空间智能的可扩展表征范式。现有视觉模型通常以 pixels、patches、video tubelets、slots 或全局 embeddings 作为基本表征单位，但这些单位并不一定对应真实世界中稳定存在、可交互、可预测的对象、关系和事件。

本研究的核心主张是：

> **像素是观测，不是世界状态。真正适合空间智能的状态，应该是一组跨时间稳定、动态充分、对干预敏感的 world tokens。**

本研究希望从视频中学习一种新的 **world tokenizer**。它不是为了生成漂亮的分割 mask，也不是简单地按照颜色、纹理或运动相似性做 pixel clustering，而是希望通过视频中的时间连续性、未来预测、遮挡重现、对象交互和潜在干预，发现一组能够解释世界动态的 latent tokens。

该研究受到 LeWorldModel、V-JEPA、object-centric learning 和 C-JEPA 的启发。LeWorldModel 说明，从原始像素端到端训练 joint-embedding world model 是可行的，而且可以避免像素重建，把训练目标集中在 latent prediction 和 latent regularization 上。V-JEPA 说明，视频中的 masked latent prediction 可以成为强大的自监督学习信号。Slot Attention 代表的 object-centric learning 表明，视觉输入可以被组织为一组 object-like slots。C-JEPA 进一步说明，object-level masking / latent intervention 能够迫使模型学习对象间交互和因果相关的动态。

然而，这些工作仍然留下一个关键问题：

> **如果世界模型不应该直接以像素、patch 或单一全局 embedding 为状态，那么它应该以什么为 token？**

本研究试图回答这个问题：  
**让模型从视频像素中端到端发现 entity / relation / event-level world tokens，并通过 JEPA-style latent prediction 使这些 tokens 成为可预测、可组合、可规划、可解释的世界状态表征。**

---

## 2. 研究背景与动机

### 2.1 空间智能缺少合适的 tokenization 范式

语言模型的成功很大程度上依赖于相对清晰的 tokenization 和可扩展的预测任务。虽然文本 token 并不完美，但它们提供了一种稳定、可训练、可扩展的离散单位。

相比之下，视觉世界中的基本 token 并不明确。常见选择包括：

- pixels；
- image patches；
- video tubelets；
- point cloud points；
- voxels；
- object proposals；
- object-centric slots；
- global image / video embeddings。

这些单位各有优势，但也各有缺陷。

Pixels 和 patches 太低层，容易承载纹理、颜色、光照和局部外观。全局 embedding 太压缩，容易把对象、关系、接触、遮挡和局部因果结构混在一起。Object proposals 或 slots 更抽象，但它们未必天然具有物理意义，也未必一定适合作为 world model 的状态变量。

因此，空间智能的核心问题之一不是简单地问：

> 模型怎样看懂视频？

而是应该问：

> **真实世界应该被 tokenized 成什么样的 latent units，才能支持预测、推理、规划和物理理解？**

本研究正是围绕这个问题展开。

---

### 2.2 视频比单帧图像更接近世界状态

单帧图像只能提供静态外观，而视频包含时间连续性、运动、遮挡、重现、接触、碰撞、支撑、推动、抓取和其他交互过程。

视频中自然包含许多用于学习 world tokens 的信号：

- 同一个实体会跨帧保持身份；
- 物体会被遮挡，也会重新出现；
- 物体运动会暴露边界和状态；
- 相机运动会暴露几何结构；
- 手和物体的接触会暴露交互关系；
- 物体之间的碰撞、支撑和阻挡会暴露物理关系；
- 异常事件会暴露模型对世界动态的预期。

因此，视频不仅是视觉表征学习的数据源，更是发现世界状态变量的监督来源。

本研究的一个重要前提是：

> **视频中的时间结构和交互结构，能够反向约束模型发现更接近真实世界状态的 latent tokens。**

---

### 2.3 直接 pixel clustering 不够

最初的想法可以表述为：

> 让模型看视频，通过 pixel clustering 学习通用表征。

这个方向有价值，但还不够锋利。因为普通 pixel clustering 很容易退化为：

- 颜色聚类；
- 纹理聚类；
- 光照聚类；
- 运动聚类；
- 背景聚类；
- 低层视觉相似性聚类。

这些 cluster 不一定对应真实世界中的实体、部件、关系或事件。

例如，一辆车的车身、车窗、轮胎在视觉外观上差异很大，但它们通常共享同一个刚体状态，因此在更高层级上应被绑定为同一个 entity。相反，两个颜色相似的杯子虽然外观接近，但它们的位置、速度、接触关系和未来轨迹可能完全不同，因此不应该因为视觉相似而被合并。

所以，本研究中的 clustering 不应被定义为：

> 哪些 pixels 看起来相似？

而应被定义为：

> **哪些 pixels / patches 应该由同一个 latent world state 解释？**

更进一步：

> **哪些视觉区域共享同一套动态规律、时间身份和物理角色？**

因此，本研究不是做普通意义上的 pixel clustering，而是做：

> **world tokenization：从像素观测中发现可作为世界状态变量的 latent tokens。**

---

## 3. 研究目标

本研究的总体目标是：

> **从视频像素中学习一种可用于 world modeling 的 world tokenizer，使模型能够将连续视觉观测组织为跨时间稳定、动态充分、干预敏感的 entity / relation / event tokens。**

这个目标可以拆成四个层次。

---

### 3.1 目标一：学习跨时间稳定的 entity tokens

第一个目标是让模型从视频中发现稳定存在的实体单位。

这些实体不一定严格等于人类语义标注中的“物体”。它们可以是：

- 物体；
- 物体部件；
- 可移动区域；
- 手；
- 工具；
- 容器；
- 可抓取区域；
- 可推动区域；
- 动态上不可分的区域。

关键不是它们是否与人工 segmentation mask 完全一致，而是它们是否具备世界状态意义：

- 是否能跨帧保持身份；
- 是否能处理遮挡和重现；
- 是否能在视角、位置、尺度和外观变化下保持稳定；
- 是否拥有相对独立的动态状态；
- 是否能支持未来预测和交互推理。

因此，本研究中的 entity token 是一种 **world-state abstraction**，而不是单纯的 segmentation unit。

---

### 3.2 目标二：学习 relation / event tokens

第二个目标是让模型不仅表示实体，还表示实体之间的关系和事件。

很多关键的空间智能并不位于单个物体内部，而位于物体之间：

- 杯子被桌子支撑；
- 手推动方块；
- 球撞击另一个球；
- 物体遮挡另一个物体；
- 工具接触目标物；
- 容器包含物体；
- 障碍物阻挡路径；
- 物体短暂消失并重新出现；
- 某个动作触发了另一个物体的运动。

这些关系和事件本身应该成为 world model 的状态组成部分。

因此，本研究不应只学习 object tokens，而应进一步学习 relation tokens 和 event tokens，用来表达接触、支撑、遮挡、碰撞、推动、抓取、释放、消失、重现等动态结构。

世界状态可以被概念化为：

$$
S_t = \{G_t, E_t, R_t, V_t\}
$$

其中：

- $G_t$ 表示 global scene token；
- $E_t$ 表示 entity tokens；
- $R_t$ 表示 relation tokens；
- $V_t$ 表示 event tokens。

这里的公式只是概念表达，不代表具体实现形式。

---

### 3.3 目标三：让 tokens 成为动态充分的世界状态变量

第三个目标是让学到的 tokens 具备动态充分性。

所谓动态充分性，是指这些 tokens 应该包含足够的信息来预测未来，而不仅仅编码当前画面的外观。

一个好的 world token 不应该只表达：

> 这里有一块红色区域。

它更应该表达：

- 这个区域对应什么稳定实体；
- 它在空间中处于什么状态；
- 它是否可移动；
- 它是否被其他实体支撑或遮挡；
- 它是否和其他实体发生接触；
- 它未来可能如何变化；
- 它被干预时会影响哪些其他实体。

因此，本研究希望通过 latent future prediction 来塑造 token 学习。  
如果一种 tokenization 能让未来预测更简单、更稳定、更局部化，那么它就更接近真实世界状态。

可以把核心原则表达为：

> **好的 world tokens 是让未来动态变简单的最小充分状态变量。**

概念上，可以写成：

$$
\text{Good Tokens} \approx \arg\min_{\text{tokenization}} \; \text{Complexity}(\text{Dynamics} \mid \text{Tokens})
$$

这不是具体优化目标，而是研究思想：  
**tokenizer 的任务不是复制观测，而是寻找让世界演化规律更容易表达的状态分解。**

---

### 3.4 目标四：支持物理异常检测、因果影响估计和规划

第四个目标是让 world tokens 不只是表征，而是服务于更高层的空间智能能力。

理想情况下，学到的 tokens 应该支持：

1. **物理 surprise**  
   当物体瞬移、穿透、消失、违反支撑关系或违反碰撞连续性时，模型应该产生异常信号。

2. **局部异常定位**  
   模型不仅知道“场景异常”，还应该知道“哪个 entity / relation / event 异常”。

3. **因果影响估计**  
   当某个 token 被遮蔽、扰动或干预时，模型能够判断哪些其他 tokens 的未来预测会受影响。

4. **目标导向规划**  
   模型可以在 token space 中衡量当前状态和目标状态之间的距离，从而支持控制、规划和机器人操作。

换句话说，world tokens 不只是 representation learning 的产物，而应该成为预测、推理和行动的状态基础。

---

## 4. 核心研究问题

本研究围绕一个主问题展开：

> **什么样的视觉 token 才是适合 world modeling 的 token？**

围绕这个主问题，可以提出以下研究问题。

### 4.1 世界状态的基本单位是什么？

视觉世界的基本状态单位应该是：

- pixels？
- patches？
- objects？
- object parts？
- relations？
- events？
- affordance regions？
- dynamically coupled regions？

本研究倾向于认为，单一粒度不够。更合理的状态结构应该是层级化的：

$$
\text{patches} \rightarrow \text{entities} \rightarrow \text{relations} \rightarrow \text{events}
$$

也就是说，空间智能需要从低层视觉观测逐步形成高层世界状态。

---

### 4.2 Token 应该由外观相似性定义，还是由动态预测能力定义？

传统聚类通常强调视觉相似性。  
本研究强调动态充分性。

因此，本研究关心的问题不是：

> 这些区域看起来是否相似？

而是：

> **这些区域是否共享同一个可预测的 latent state？**

这意味着，同一个实体内部可以有不同外观；不同实体即使外观相似，也不应被合并。

---

### 4.3 如何避免模型只学到低层 shortcut？

如果只是让模型看视频并做聚类，它可能学到很多 shortcut：

- 靠颜色分组；
- 靠纹理分组；
- 靠运动分组；
- 把整个背景当成一个大实体；
- 忽略静止但重要的物体；
- 把阴影、反光、光照变化当成实体；
- 把相机运动误认为物体运动。

因此，本研究需要将 token 学习绑定到更高层的动态预测、时间持久性和交互理解上，而不是只优化低层聚类一致性。

---

### 4.4 如何让模型表示关系和事件？

Object token 本身不足以表示物理世界。  
许多关键结构是 relational / event-based 的。

例如：

- “杯子在桌子上”不是杯子的单独属性，也不是桌子的单独属性，而是杯子和桌子的关系；
- “手推动杯子”不是手或杯子的单独属性，而是一个 interaction event；
- “物体被遮挡后重现”是跨时间事件；
- “球撞到墙后反弹”是由实体状态和关系共同决定的动态变化。

因此，本研究需要把 relation / event 作为世界状态的重要组成部分。

---

### 4.5 如何判断一个 tokenization 是否真正有利于空间智能？

仅仅展示 segmentation mask 不够。  
一个 tokenization 是否有意义，应看它是否支持：

- 更稳定的未来预测；
- 更好的长时程动态建模；
- 更局部化的物理 surprise；
- 更准确的因果影响估计；
- 更高效的目标导向规划；
- 更强的组合泛化；
- 更好的跨场景迁移。

换句话说，评价标准应从：

> mask 是否好看？

转向：

> **tokens 是否真的像世界状态变量？**

---

## 5. 核心假设

本研究的核心假设是：

> **好的 world tokens 是一组最小充分状态变量：它们能够跨时间保持身份，使未来预测变得简单，局部化物理 surprise，并支持组合式规划。**

这句话包含六个关键性质。

---

### 5.1 最小性

World tokens 不应该无意义地复制所有像素细节。  
纹理、光照、颜色和传感噪声并不一定是世界状态的核心部分。

最小性意味着：

> 表征应该尽量保留对动态和交互有用的信息，同时丢弃不必要的观测细节。

---

### 5.2 充分性

World tokens 又不能过度压缩。  
它们必须保留预测未来所需的信息，例如：

- 空间位置；
- 姿态；
- 动态状态；
- 可移动性；
- 接触关系；
- 支撑关系；
- 遮挡关系；
- 与 action 的关系；
- 与其他实体的相互影响。

因此，好的 tokens 应该是 minimal but sufficient。

---

### 5.3 时间持久性

World tokens 应该能够跨时间保持身份。

一个物体移动、旋转、变形、被遮挡、重新出现时，模型仍然应该尽量维持它的实体身份。

时间持久性是从“视觉片段”走向“世界对象”的关键。

---

### 5.4 动态简单性

好的 tokenization 会让 dynamics 更容易表达。

如果 tokenizer 把一个刚体切成很多碎片，模型需要学习这些碎片之间高度耦合的运动。  
如果 tokenizer 把两个独立物体错误合并，模型会难以表达它们未来的独立变化。  
如果 tokenizer 忽略接触和支撑关系，模型会难以解释为什么物体运动、静止、掉落或反弹。

因此，动态简单性可以成为 world token 学习的核心原则。

---

### 5.5 局部 surprise

当世界违反物理预期时，模型应该产生 surprise。

但更重要的是，surprise 应该能够局部化：

- 哪个 entity 异常？
- 哪个 relation 异常？
- 哪个 event 异常？
- 是瞬移、穿透、消失、遮挡失败，还是支撑关系破坏？

这要求 world state 不是一个不可解释的全局向量，而是一组可局部定位的 tokens。

---

### 5.6 组合式规划

现实任务往往只涉及部分实体和部分关系。

例如：

- 把红色方块推到目标位置；
- 避开障碍物到达房间另一侧；
- 抓住杯柄而不是杯身；
- 把物体放到容器里；
- 保持某个物体不动，同时移动另一个物体。

如果 world state 是结构化 tokens，那么模型更容易支持 object-level goals、relation-level goals 和 event-level goals。

---

## 6. 方法思路：World-Tokenized JEPA World Model

这一部分只讲高层方法思路，不展开具体架构、loss、训练流程或实验细节。

本研究可以概括为：

> **用视频学习 world tokenizer，用 world tokenizer 产生 entity / relation / event tokens，再用 JEPA-style latent prediction 训练这些 tokens 成为可预测的世界状态。**

---

### 6.1 从 observation 到 world state

首先需要区分两个概念：

- **Observation**：模型直接看到的视频帧或图像序列；
- **World State**：对真实世界结构和动态的抽象。

像素属于 observation。  
World tokens 属于 latent world state。

本研究的基本观点是：

> 模型不应该停留在像素层，也不应该只形成一个全局 embedding，而应该把观测组织成结构化的 world state。

概念上，可以写成：

$$
x_{1:T} \rightarrow S_{1:T}
$$

其中：

- $x_{1:T}$ 是视频观测；
- $S_{1:T}$ 是模型从视频中推断出的 latent world states。

每个 $S_t$ 可以被概念化为：

$$
S_t = \{G_t, E_t, R_t, V_t\}
$$

其中：

- $G_t$ 是全局场景状态；
- $E_t$ 是实体状态集合；
- $R_t$ 是关系状态集合；
- $V_t$ 是事件状态集合。

---

### 6.2 从 pixel clustering 到 world tokenization

本研究保留“pixel clustering”的直觉，但重新定义它的目标。

传统 pixel clustering 的目标可能是：

- 同一 cluster 内颜色相似；
- 同一 cluster 内纹理相似；
- 同一 cluster 内运动相似；
- cluster 边界接近物体边界。

本研究的目标则是：

> **同一个 token 所绑定的视觉区域应共享某种 latent dynamics、时间身份、物理角色或交互关系。**

所以，pixel clustering 在这里只是机制，不是目的。真正的目标是：

> **把视觉观测组织成可预测、可组合、可交互的 world tokens。**

这一区别非常重要。它避免本研究被误解为“又一个无监督视频分割方法”。

---

### 6.3 用 latent prediction 约束 token 学习

本研究沿用 JEPA-style 的核心思想：  
不要直接预测像素，而是在 latent space 中预测未来。

模型不问：

> 下一帧 RGB 长什么样？

而问：

> 当前这些 entities、relations 和 events 在未来会怎样演化？

这可以让模型避免把能力浪费在纹理、颜色和光照细节上，而更专注于世界结构和动态规律。

概念上，模型希望学习：

$$
S_t \rightarrow S_{t+1}
$$

如果有 action，则世界动态可以概念化为：

$$
(S_t, a_t) \rightarrow S_{t+1}
$$

如果没有 action，模型可以把视频中的变化视为 latent dynamics：

$$
S_t \rightarrow S_{t+1}
$$

或在概念上引入 latent action / latent event：

$$
(S_t, u_t) \rightarrow S_{t+1}
$$

其中 $u_t$ 表示模型从视频中推断出的潜在变化因素。  
这里同样只是概念表达，不涉及具体实现。

---

### 6.4 用干预思想推动关系理解

仅仅有 entity tokens 还不够。模型可能学到了对象，但仍然不懂对象之间的相互影响。

本研究希望引入一种高层思想：

> 如果遮蔽、扰动或移除某个 token 会显著影响另一个 token 的未来预测，那么这两个 tokens 之间可能存在物理或因果联系。

这可以帮助模型从被动观测中形成 relation / event-level understanding。

概念上，因果影响可以表达为：

$$
\Delta_{i \rightarrow j}
=
\text{PredictionError}(j \mid \text{without } i)
-
\text{PredictionError}(j \mid \text{with } i)
$$

其中：

- $i$ 是被遮蔽或扰动的 token；
- $j$ 是被观察影响的 token；
- $\Delta_{i \rightarrow j}$ 越大，说明 $i$ 对 $j$ 的未来预测越重要。

这不是具体评价公式，而是表达一种研究方向：  
**通过 token-level intervention 思想，推动模型学习对象之间的影响关系。**

---

### 6.5 用动态简单性定义好的 tokenization

本研究最重要的方法原则是：

> **tokenizer 不是为了分割物体而训练的，而是为了让世界动力学变简单而训练的。**

如果一个 tokenization 能让未来状态更容易预测，它就更接近好的世界状态分解。

可以从几个例子理解：

- 把一个刚体切得太碎，会让模型学习许多不必要的内部耦合；
- 把两个独立物体合并，会让模型难以预测它们独立运动；
- 忽略手和物体的接触，会让模型难以解释物体为什么开始移动；
- 忽略桌子和杯子的支撑关系，会让模型难以解释杯子为什么保持静止；
- 忽略遮挡关系，会让模型难以理解物体为什么消失又出现。

因此，tokenizer 应该被 future prediction、temporal persistence 和 interaction reasoning 共同塑造。

---

## 7. 与已有工作的关系和区别

### 7.1 与 LeWorldModel 的关系

LeWorldModel 的启发在于：  
它强调端到端 JEPA world model 可以从原始像素学习 latent dynamics，并通过 next-embedding prediction 与 Gaussian latent regularization 稳定训练，而不需要以像素重建作为核心目标。

本研究继承这个思想：

> 不预测 RGB，而预测 latent state。

但本研究进一步追问：

> 如果 latent state 不是一个全局 embedding，而是一组结构化 world tokens，会不会更适合空间智能？

因此，本研究可以被理解为对 LeWorldModel 的结构化拓展：

- LeWorldModel 关注稳定训练 latent world model；
- 本研究关注 world model 的 latent state 应该如何 tokenized。

---

### 7.2 与 V-JEPA 的关系

V-JEPA 的核心思想是通过视频中的 masked latent prediction 学习表征，而不是直接重建像素。

本研究同样认同 latent prediction 的方向，但进一步强调：

> 不仅要预测 latent feature，还要学习 latent feature 应该如何组织成 world tokens。

因此，本研究不是只追求强视频表征，而是追求可作为世界状态变量的视频表征组织方式。

---

### 7.3 与 Slot Attention / object-centric learning 的关系

Slot Attention 代表的 object-centric learning 说明，视觉输入可以被组织为一组 object-like slots，并且这种结构有利于组合泛化。

本研究继承 object-centric learning 的直觉，但不把 object discovery 作为最终目标。

本研究更关心：

- 学到的 tokens 是否能预测未来；
- 是否能表示关系和事件；
- 是否能支持物理 surprise；
- 是否能用于规划；
- 是否是动态充分的世界状态变量。

因此，object-centric representation 在本研究中只是中间形态，最终目标是 world-state representation。

---

### 7.4 与 C-JEPA 的关系

C-JEPA 提出 object-centric JEPA，并通过 object-level masking / latent intervention 使模型必须从其他对象推断被遮蔽对象的状态，从而强化 interaction-dependent dynamics。

本研究与 C-JEPA 的关系是：

- C-JEPA 更关注在 object-centric representations 上如何通过 object-level intervention 诱导因果推理；
- 本研究更关注这些 object / relation / event tokens 本身如何从原始视频像素中被发现；
- C-JEPA 强调 object-level masking 的 causal inductive bias；
- 本研究强调 tokenizer 的边界应由动态充分性、时间持久性和干预敏感性共同决定。

换句话说，C-JEPA 更像是在已有 object-centric abstraction 上做 causal world modeling；本研究更强调 world abstraction 本身的发现。

---

## 8. 预期贡献

### 8.1 提出 world tokenization 作为空间智能的核心问题

本研究把问题从：

> 如何做 pixel clustering？

提升为：

> **世界模型应该以什么作为 token？**

这是一个比无监督分割或视频聚类更根本的问题。它直接关系到 3D 视觉、视频理解、机器人学习和 embodied AI 中的表征范式。

---

### 8.2 提出动态充分的 token 学习原则

本研究提出：

> **token 的好坏不应主要由视觉边界决定，而应由其是否能让世界动态更容易预测来决定。**

这为 object-centric learning 和 video representation learning 提供了新的评价标准：

- 不是 mask 是否漂亮；
- 不是 cluster 是否视觉一致；
- 而是 token 是否可预测、可组合、可干预、可规划。

---

### 8.3 提出 entity / relation / event-level latent world state

本研究希望从全局 latent world model 推进到结构化 latent world model。

世界状态不再只是一个压缩向量，而是一组包含实体、关系和事件的 tokens。  
这种结构更符合真实物理世界，也更适合表达多物体交互、遮挡、支撑、碰撞和目标导向行为。

---

### 8.4 提出可解释的物理 surprise 和因果影响分析

如果 world tokens 是局部化的，那么模型的预测误差也可以局部化。

这意味着模型不仅能判断：

> 未来不符合预期。

还可以判断：

- 哪个实体异常；
- 哪个关系异常；
- 哪个事件异常；
- 哪个对象的缺失会影响另一个对象的预测；
- 哪些实体之间存在潜在因果影响。

这会让 world model 从黑盒预测器变成更可解释的空间推理系统。

---

### 8.5 连接视频表征、世界模型和机器人规划

本研究的长期价值在于，它可能把三个方向连接起来：

1. **视频自监督学习**  
   从大规模视频中学习时间结构和动态表征。

2. **结构化 world model**  
   把世界状态表示为 entity / relation / event tokens。

3. **机器人与 embodied planning**  
   在 token space 中进行预测、目标匹配和行动规划。

这使得该研究不只是一个视觉表征方法，而可能成为通向 scalable spatial intelligence 的一个中间范式。

---

## 9. 研究边界

当前阶段，本研究不以以下目标为主。

### 9.1 不以高质量视频生成为目标

本研究不追求生成逼真的未来 RGB 视频。  
生成漂亮视频不是核心，学习可预测的世界状态才是核心。

---

### 9.2 不以无监督分割 benchmark 的最高分为目标

Mask 可以作为副产品进行分析，但不是研究中心。  
如果模型学到的 tokens 不完全符合人类 segmentation mask，但能更好地预测、规划和解释物理关系，它们仍然可能是更好的 world tokens。

---

### 9.3 不假设语义物体是唯一正确 token

某些情况下，完整物体是合适 token。  
但在另一些情况下，部件、工具、手、接触区域、可行动区域、关系或事件可能更适合作为 token。

因此，本研究不把“语义物体”作为唯一正确答案，而把“动态充分的世界状态变量”作为更根本的目标。

---

### 9.4 不依赖语言监督作为必要条件

语言可以在后续阶段帮助抽象、命名和任务对齐，但本研究的核心是从视频动态中发现世界状态。

因此，语言监督不是本研究的必要前提。

---

### 9.5 暂不展开具体实现

本方案当前版本只确立研究问题、目标、motivation 和高层方法思路。  
暂不展开以下内容：

- 具体网络结构；
- 具体 tokenizer 设计；
- 具体 loss 形式；
- 具体训练策略；
- 具体数据集；
- 具体实验协议；
- 具体 ablation；
- 具体工程实现。

这些可以在下一版方案中继续细化。

---

## 10. 预期成功标准

如果该研究成功，它应该证明：

> **从视频中学到的 world tokens，比像素、patch 或单一全局 embedding 更适合作为空间智能的基本状态单位。**

更具体地说，成功的 world tokens 应该表现出以下性质：

- 跨时间稳定；
- 能区分独立实体；
- 能表达实体之间的关系；
- 能表达重要事件；
- 能让未来预测更简单；
- 能局部化物理异常；
- 能支持对象级目标和规划；
- 能在新组合、新场景、新交互中泛化；
- 能减少模型对颜色、纹理和背景 shortcut 的依赖。

---

## 11. 研究风险与概念性应对

### 11.1 风险一：tokens 退化为低层视觉聚类

如果模型主要依赖颜色、纹理或局部运动，tokens 可能不具备世界状态意义。

概念性应对：

> 让 token 的学习目标更多受到未来预测、时间持久性和交互关系约束，而不是单纯受到视觉相似性约束。

---

### 11.2 风险二：tokens 只学到 motion，不学到实体

视频中的运动线索很强，但静止物体同样重要。  
桌子、墙壁、障碍物、容器等即使不动，也会影响其他实体的未来。

概念性应对：

> 将 token 的价值定义为其对未来世界状态的解释能力，而不是其自身是否运动。

---

### 11.3 风险三：全局背景干扰实体发现

相机运动和背景变化可能让模型错误地把大面积背景当成动态实体。

概念性应对：

> 区分 scene-level context、camera-induced change 和 object-level dynamics，使 global token 与 entity tokens 承担不同角色。

---

### 11.4 风险四：object token 不足以表达因果

即使学到对象，模型也未必理解对象间关系。

概念性应对：

> 将 relation / event tokens 纳入世界状态，使接触、支撑、遮挡、碰撞、推动等交互结构成为表征对象。

---

### 11.5 风险五：研究容易被误解为无监督分割

如果只展示 masks，这个方向容易被归类为 video object segmentation 或 object discovery。

概念性应对：

> 始终强调 world-state discovery，而不是 mask discovery。评价重点应放在预测、异常定位、因果影响和规划能力上。

---

## 12. 一句话研究主张

最凝练的研究主张是：

> **本研究旨在从视频像素中学习一种 world tokenizer，将连续视觉观测组织成跨时间稳定、动态充分、干预敏感的 entity / relation / event tokens，并通过 JEPA-style latent prediction 使这些 tokens 成为可用于预测、物理理解和规划的世界状态表征。**

更锋利的表达是：

> **Pixel clustering is only the mechanism; world-state discovery is the goal.**

中文表达：

> **像素聚类只是机制，世界状态发现才是目标。**

---

## 13. 可用于开题或组会的简短版本

如果需要在组会上快速介绍，可以这样说：

> 我想研究的问题不是简单的视频像素聚类，而是世界模型的 tokenization 问题。现在很多视觉模型用 patch 或全局 embedding 表示视频，但这些单位不一定对应真实世界中的实体、关系和事件。我的核心假设是：好的空间智能表征应该是一组跨时间稳定、动态充分、对干预敏感的 world tokens。它们不是通过语义 mask 监督得到，也不是通过重建 RGB 得到，而是通过 latent future prediction、时间持久性和对象交互被视频动态反向塑造。这个方向受到 LeWorldModel 的启发，但目标是把 LeWorldModel 的全局 latent state 推进到 entity / relation / event-level structured world state。最终希望证明，这种 world tokens 比 pixels、patches 或单一 global embedding 更适合预测、物理 surprise、因果影响分析和规划。

---

## 14. 参考文献与相关工作

1. **LeWorldModel: Stable End-to-End Joint-Embedding World Models From Pixels**  
   arXiv: 2603.19312  
   https://arxiv.org/abs/2603.19312

2. **Causal-JEPA: Learning World Models through Object-Level Latent Interventions**  
   arXiv: 2602.11389  
   https://arxiv.org/abs/2602.11389

3. **V-JEPA: Latent Video Prediction for Visual Representation Learning**  
   OpenReview  
   https://openreview.net/forum?id=WFYbBOEOtv

4. **Object-Centric Learning with Slot Attention**  
   NeurIPS 2020  
   https://proceedings.neurips.cc/paper/2020/hash/8511df98c02ab60aea1b2356c013bc0f-Abstract.html

---

## 15. 下一版可以继续展开的内容

本版本先不写具体怎么做。下一版可以继续补充：

- 具体模型结构；
- world tokenizer 的候选设计；
- entity / relation / event token 的表示方式；
- latent prediction 目标；
- anti-collapse 机制；
- token-level intervention 训练思路；
- passive video 和 action-conditioned video 的训练路线；
- 实验数据集；
- evaluation metrics；
- baseline 设计；
- ablation 设计；
- paper introduction 草稿；
- related work 草稿；
- method section 草稿。
