# Survey: VGGT 系列与 Token Reduction 方法

## 目录
1. [前馈式 3D 重建基础模型](#1-前馈式-3d-重建基础模型)
2. [VGGT 核心架构与机制](#2-vggt-核心架构与机制)
3. [VGGT 系列后续工作](#3-vggt-系列后续工作)
4. [VGGT 加速与 Token Reduction 方法](#4-vggt-加速与-token-reduction-方法)
5. [通用 Vision Transformer Token Reduction 方法](#5-通用-vision-transformer-token-reduction-方法)
6. [VGGT 内部几何理解机制](#6-vggt-内部几何理解机制)
7. [总结与研究机会](#7-总结与研究机会)

---

## 1. 前馈式 3D 重建基础模型

### 1.1 DUSt3R (CVPR 2024)
- **论文**: Geometric 3D Vision Made Easy
- **链接**: https://arxiv.org/abs/2312.14132 | https://github.com/naver/dust3r
- **核心思想**: 从两张 RGB 图像直接回归视图一致的 3D 点图（pointmap），无需相机标定
- **局限**: 只能处理图像对（pairwise），多视图需要迭代对齐

### 1.2 MASt3R (ECCV 2024)
- **论文**: Grounding Image Matching in 3D with MASt3R
- **链接**: https://arxiv.org/abs/2406.09756
- **核心思想**: 在 DUSt3R 基础上引入 confidence-weighted loss 来近似度量尺度
- **改进**: 匹配精度大幅提升，在 Map-free localization 上超越 SOTA 30%

### 1.3 Fast3R (CVPR 2025)
- **论文**: Towards 3D Reconstruction of 1000+ Images in One Forward Pass
- **链接**: https://arxiv.org/abs/2501.13928 | https://github.com/facebookresearch/fast3r
- **核心思想**: DUSt3R 的多视图泛化，N 张图像单次前馈处理，绕过迭代对齐
- **特点**: Transformer 架构并行处理多视图，但长序列下重建质量下降

### 1.4 CUT3R (CVPR 2025)
- **论文**: Continuous 3D Perception Model with Persistent State
- **链接**: https://cut3r.github.io/
- **核心思想**: 在线 3D 推理框架，仅需 RGB 输入，维护持久状态
- **特点**: 处理长序列效率高，但重建精度不如 VGGT

---

## 2. VGGT 核心架构与机制

### 2.1 VGGT (CVPR 2025 Best Paper)
- **论文**: Visual Geometry Grounded Transformer
- **作者**: Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea Vedaldi, Christian Rupprecht, David Novotny (Meta / Oxford)
- **链接**: https://arxiv.org/abs/2503.11651 | https://github.com/facebookresearch/vggt

**架构要点**:
- **输入**: 通过 DINO 将图像 patchify 为 token
- **Token 组成**: 每张图 ~1041 个 token = 1 camera token + 4 register tokens + 1036 patch tokens (28×37 grid)
- **注意力机制**: 交替使用 Frame Attention（帧内）和 Global Attention（跨帧全局），共 24 层
- **输出**: 直接前馈推理相机参数、点云图、深度图、3D 点轨迹
- **模型规模**: 1.2B 参数

**关键特性**:
- 单次前馈，不到 1 秒完成重建
- 可处理 1 到数百张视图
- 多任务 SOTA：相机估计、多视图深度、稠密点云、3D 点追踪
- 作为 feature backbone 可增强下游任务（非刚性追踪、前馈新视图合成）

**瓶颈**:
- Global Attention 的时间复杂度为 O(n²d)，随序列长度急剧增长
- ~300 帧时 OOM
- 长序列下误差累积导致预测漂移

### 2.2 π³ (ICLR 2026)
- **论文**: Permutation-Equivariant Visual Geometry Learning
- **作者**: Yifan Wang et al. (Shanghai AI Lab / PKU / NJU)
- **链接**: https://arxiv.org/abs/2507.13347 | https://github.com/yyfz/Pi3

**核心创新**:
- **完全置换等变架构**: 消除对固定参考视图的依赖
- **仿射不变相机位姿 + 尺度不变局部点图**: 无需参考帧
- **架构**: 类似 VGGT 的交替 view-wise 和 global self-attention，但去除了帧索引位置编码等顺序依赖组件
- **优势**: 对输入顺序天然鲁棒，精度更高

**与 VGGT 的对比**:
| | VGGT | π³ |
|---|---|---|
| 参考帧 | 第一帧为世界坐标系 | 无固定参考帧 |
| 置换等变 | 否 | 是 |
| 位姿表示 | 绝对位姿 | 仿射不变位姿 |
| 输入顺序敏感 | 是 | 否 |

### 2.3 VGGT-Ω (CVPR 2026 Oral)
- **论文**: VGGT-Ω
- **作者**: Meta (VGGT 原班人马)
- **链接**: https://github.com/facebookresearch/vggt-omega | https://cvpr.thecvf.com/virtual/2026/oral/40381

**核心改进**:
- **架构简化**:
  - 用 loss-driven multitask learning 替代多个 dense prediction heads
  - 移除不稳定的 DPT blocks
  - 引入 **scene tokens** 实现更高效的 global attention
- **数据规模**: 20× 更多有监督数据 + 100× 更多无监督数据
- **效率**: 仅需 VGGT 30% 的显存，推理速度 1.6× 更快
- **能力扩展**: 支持静态和动态场景
- **性能**: Sintel 数据集相机估计精度提升 77%

**关键设计 — Scene Tokens**:
- 用 scene tokens 替代全量 patch token 间的 global attention
- 大幅降低跨视图交互的计算量
- 这与 token reduction 的思路高度相关

---

## 3. VGGT 系列后续工作

### 3.1 流式/在线推理

#### StreamVGGT (2025)
- **论文**: Streaming 4D Visual Geometry Transformer
- **链接**: https://arxiv.org/abs/2507.11539
- **方法**: 时间因果注意力 + KV cache 作为隐式记忆
- **训练**: 从双向 VGGT 蒸馏到因果模型
- **推理**: 支持 FlashAttention 等高效注意力算子

#### XStreamVGGT (2026)
- **论文**: Extremely Memory-Efficient Streaming Vision Geometry Grounded Transformer with KV Cache Compression
- **链接**: https://arxiv.org/html/2602.21780v1
- **方法**: 联合 KV pruning + 低比特量化
- **效果**: 内存降低 4.42×，推理加速 5.48×

#### InfiniteVGGT (2026)
- **论文**: Visual Geometry Grounded Transformer for Endless Streams
- **链接**: https://arxiv.org/html/2601.02281
- **方法**: 有界自适应 KV cache（rolling memory）
- **特点**: Training-free, attention-agnostic pruning strategy

#### StreamCacheVGGT (2026)
- **论文**: Streaming Visual Geometry Transformers with Robust Scoring and Hybrid Cache Compression
- **链接**: https://arxiv.org/html/2604.15237v1
- **方法**: Three-Tier Token Triage + Hybrid Cache Compression
- **特点**: 基于 token importance 的三级分类策略

### 3.2 大规模场景

#### SwiftVGGT (2025)
- **论文**: A Scalable Visual Geometry Grounded Transformer for Large-Scale Scenes
- **链接**: https://arxiv.org/html/2511.18290
- **方法**: Training-free，one-shot geometry alignment + 内部语义特征做 loop closure
- **特点**: 不依赖外部 VPR 模型，支持公里级环境

#### VGGT-Long (2025)
- **论文**: Chunk it, Loop it, Align it
- **方法**: 子图对齐抑制误差累积
- **局限**: 推理速度显著降低

#### VGGT-Motion (2026)
- **论文**: Motion-Aware Calibration-Free Monocular SLAM for Long-Range Consistency
- **链接**: https://arxiv.org/html/2602.05508v1
- **方法**: 运动感知分区，避免零运动漂移

### 3.3 多模态扩展

#### OmniVGGT (2025)
- **论文**: Omni-Modality Driven Visual Geometry Grounded Transformer
- **链接**: https://arxiv.org/abs/2511.10560
- **方法**: GeoAdapter 编码深度和相机内外参，注入空间基础模型
- **特点**: 支持任意数量辅助几何模态输入

#### 4DLangVGGT (2025)
- **论文**: 4D Language-Visual Geometry Grounded Transformer
- **链接**: https://arxiv.org/html/2512.05060
- **方法**: 联合几何感知与语言对齐的统一框架

### 3.4 SLAM 应用

#### VGGT-SLAM (2025)
- **论文**: Dense RGB SLAM Optimized on the SL(4) Manifold
- **链接**: https://arxiv.org/html/2505.12549v1

#### VGGT-SLAM++ (2026)
- **链接**: https://arxiv.org/abs/2604.06830
- **特点**: 短期漂移减少，图优化收敛加速

---

## 4. VGGT 加速与 Token Reduction 方法

### 4.1 FastVGGT (ICLR 2026) — Token Merging
- **论文**: Training-Free Acceleration of Visual Geometry Transformer
- **链接**: https://arxiv.org/html/2509.02560v1 | https://github.com/mystorm16/FastVGGT
- **核心发现**: **Token Collapse 现象** — Global Attention 中不同 token 的注意力图高度相似

**方法详解**:
1. **Token 三分类**:
   - **Salient tokens**: 最具区分性的 token，直接参与注意力（固定步长采样 ~10%）
   - **Destination (dst) tokens**: 代表性锚点（第一帧所有 token + 帧内均匀采样）
   - **Source (src) tokens**: 冗余 token，被合并到最相似的 dst

2. **合并策略**:
   - 余弦相似度匹配 src → dst
   - 平均合并: x_d' = (x_d + x_s) / 2
   - 90% 合并率，从 block 0 开始

3. **Unmerge**: 复制合并后的表示恢复原始分辨率

4. **关键设计原则**:
   - 保留第一帧（世界坐标系参考）
   - 帧内均匀采样避免局部过压缩
   - 保护 salient tokens 维持跨帧对应

**效果**: 1000 张图 4× 加速，同时缓解长序列误差累积

### 4.2 Faster VGGT (CVPR 2026) — Block-Sparse Global Attention
- **论文**: Faster VGGT with Block-Sparse Global Attention
- **链接**: https://arxiv.org/abs/2509.07120
- **核心发现**: 注意力概率质量集中在少量 patch-patch 交互上，对应跨视图几何匹配

**方法**:
- 用 block-sparse mask 预测并保留对应几何匹配的 attention blocks
- Training-free，参数无关
- 利用优化的 block-sparse GPU kernel

**效果**: 3-4× 加速，性能基本不降

### 4.3 FlashVGGT (2025) — Compressed Descriptor Attention
- **论文**: Efficient and Scalable Visual Geometry Transformers with Compressed Descriptor Attention
- **链接**: https://arxiv.org/abs/2512.01540
- **方法**: 用压缩描述符替代全量 token 交互
- **效果**: 1000 张图推理时间降到 VGGT 的 9.3%，可扩展到 3000+ 张图

### 4.4 RobustVGGT (CVPR 2026) — Emergent Outlier View Rejection
- **论文**: Emergent Outlier View Rejection in Visual Geometry Grounded Transformers
- **链接**: https://arxiv.org/abs/2512.04012 | https://github.com/cvlab-kaist/RobustVGGT
- **核心发现**: VGGT 虽无显式 outlier rejection 机制，但**特定中间层天然具备区分 distractor image 的能力**

**方法**:
- 分析不同比例合成干扰图下的模型行为
- 识别出具有 outlier-suppressing 行为的特定层
- 该层编码了判别性内部表示，可直接用于 outlier-view rejection
- 无需微调或额外监督

**与传统 SfM RANSAC 的类比**:
| 传统 SfM | RobustVGGT |
|---|---|
| 几何验证 (Essential Matrix) | 内部表示的判别性 |
| 显式 RANSAC 迭代 | 隐式单次前馈 |
| 点级 outlier rejection | 视图级 outlier rejection |

---

## 5. 通用 Vision Transformer Token Reduction 方法

### 5.1 Token Merging (ToMe, 2022)
- **论文**: Token Merging: Your ViT but Faster
- **作者**: Bolya et al.
- **方法**: 基于相似度将冗余 token 合并，training-free
- **后续**: ToMeSD (扩散模型), vid-TLDR (视频)

### 5.2 Token Pruning 方法分类

| 方法 | 策略 | 特点 |
|---|---|---|
| Top-K Pruning | 按 token norm/attention score 排序 | 简单有效的 baseline |
| DynamicViT | 学习 token 重要性预测器 | 需要训练 |
| TokenLearner | MLP 自适应选择 | 可学习 |
| PuMer | 剪枝 + 合并结合 | VLM 场景 |
| VoMix | 层级相似度投票 | Plug-and-play |
| Frequency-Aware | 频域分析 token 重要性 | 保留高频细节 |

### 5.3 Token Reduction Survey 要点 (2505.18227)
- **论文**: Token Reduction Should Go Beyond Efficiency in Generative Models
- **核心观点**: Token reduction 不仅是效率工具，还可以：
  - 提升模型鲁棒性（去除噪声 token）
  - 改善泛化能力
  - 作为正则化手段

### 5.4 Training Noise Token Pruning (2024)
- **论文**: Training Noise Token Pruning
- **核心思想**: 利用 token 间预测信息差异，优先丢弃信息量最少的 token
- **与你的想法相关**: 低相似度 token 可能是"噪声"或"不一致"的信号

---

## 6. VGGT 内部几何理解机制

### 6.1 On Geometric Understanding and Learned Data Priors in VGGT (2025)
- **论文**: On Geometric Understanding and Learned Priors in Feed-forward 3D Reconstruction Models
- **链接**: https://arxiv.org/abs/2512.11508

**关键发现**:
1. **VGGT 在 Global Attention 层隐式执行对应匹配**
2. **中间层注意力头自发编码极线几何 (epipolar geometry)**
   - 通过 Sampson error 显著下降来验证
3. **无显式几何约束训练，但内部涌现几何推理能力**
4. 使用合成 ShapeNet 数据和 MLP probes 揭示内部机制

**对你方法的启示**:
- Token 的"几何一致性"可以通过中间层的 attention pattern 来衡量
- 不符合极线约束的 token 交互本质上是"冗余"或"噪声"
- 可以利用这种内部几何编码来指导 token 选择

---

## 7. 总结与研究机会

### 7.1 现有方法的 Token Reduction 策略对比

| 方法 | 策略 | 依据 | 处理方式 | Training |
|---|---|---|---|---|
| FastVGGT | Token Merging | 余弦相似度（高相似=冗余） | 平均合并 + unmerge | Free |
| Faster VGGT | Block-Sparse | 注意力概率分布（集中=重要） | Mask 非重要 block | Free |
| FlashVGGT | Descriptor Compression | 描述符压缩 | 压缩表示 | Free |
| RobustVGGT | Outlier Rejection | 内部判别表示 | 视图级丢弃 | Free |
| XStreamVGGT | KV Pruning | Token importance | 丢弃低重要性 KV | Free |
| StreamCacheVGGT | Three-Tier Triage | 重要性评分 | 三级分类处理 | Free |
| VGGT-Ω | Scene Tokens | 架构设计 | 用 scene tokens 代理全局交互 | Trained |

### 7.2 你的方法定位：降低冗余 Token

**现有工作的 gap**:
1. FastVGGT 合并"高相似度"token（冗余=相似），但不区分几何一致性
2. RobustVGGT 做视图级 rejection，粒度太粗
3. Faster VGGT 做 block-sparse，但 mask 是静态预测的
4. 没有工作在 **token 级别** 做 **几何一致性驱动** 的动态 pruning

**你的逻辑 — 降低冗余 token**:
- "冗余"的定义可以有两个角度：
  1. **表示冗余**: token 特征高度相似 → 合并即可（FastVGGT 已做）
  2. **几何冗余/不一致**: token 对几何推理贡献低或产生干扰 → 应该丢弃

**类 RANSAC 思路在 token 空间的映射**:
```
传统 RANSAC:
  1. 随机采样最小集 → 拟合模型
  2. 计算所有点到模型的距离
  3. 距离大的 = outlier → 丢弃
  4. 用 inlier 重新拟合

Token-level RANSAC analogy:
  1. 用部分 token 建立初步几何理解（前几层 attention）
  2. 评估每个 token 对全局几何一致性的贡献
  3. 贡献低/不一致的 token = 冗余 → 丢弃或降权
  4. 用保留的 token 继续精细推理
```

### 7.3 潜在研究方向

1. **Geometry-Aware Token Pruning**: 利用 VGGT 中间层涌现的极线几何编码，评估 token 的几何一致性分数，动态 prune 不一致 token

2. **Adaptive Token Budget**: 不同视图对之间的重叠度不同，可以自适应分配 token budget（高重叠区域保留更多 token）

3. **Hierarchical Pruning**: 浅层保留所有 token 建立初步关联，深层逐步 prune，类似 coarse-to-fine

4. **Zero-padding vs Attention Mask**: 零填充会在 softmax 中产生非零注意力权重，attention mask 更干净但需要处理变长序列

---

## 参考文献

1. Wang et al., "VGGT: Visual Geometry Grounded Transformer", CVPR 2025
2. Wang et al., "π³: Permutation-Equivariant Visual Geometry Learning", ICLR 2026
3. Wang et al., "VGGT-Ω", CVPR 2026 Oral
4. Shen et al., "FastVGGT: Training-Free Acceleration of Visual Geometry Transformer", ICLR 2026
5. "Faster VGGT with Block-Sparse Global Attention", CVPR 2026 (arxiv: 2509.07120)
6. "FlashVGGT: Efficient and Scalable Visual Geometry Transformers with Compressed Descriptor Attention" (arxiv: 2512.01540)
7. Han et al., "Emergent Outlier View Rejection in Visual Geometry Grounded Transformers", CVPR 2026
8. Zhuo et al., "Streaming 4D Visual Geometry Transformer" (arxiv: 2507.11539)
9. "XStreamVGGT: Extremely Memory-Efficient Streaming Vision Geometry Grounded Transformer" (arxiv: 2602.21780)
10. "InfiniteVGGT: Visual Geometry Grounded Transformer for Endless Streams" (arxiv: 2601.02281)
11. "StreamCacheVGGT: Streaming Visual Geometry Transformers with Robust Scoring and Hybrid Cache Compression" (arxiv: 2604.15237)
12. "SwiftVGGT: A Scalable Visual Geometry Grounded Transformer for Large-Scale Scenes" (arxiv: 2511.18290)
13. "On Geometric Understanding and Learned Data Priors in VGGT" (arxiv: 2512.11508)
14. Bolya et al., "Token Merging: Your ViT but Faster", 2022
15. Wang et al., "DUSt3R: Geometric 3D Vision Made Easy", CVPR 2024
16. Leroy et al., "MASt3R: Grounding Image Matching in 3D", ECCV 2024
17. Yang et al., "Fast3R: Towards 3D Reconstruction of 1000+ Images in One Forward Pass", CVPR 2025
18. Wang et al., "CUT3R: Continuous 3D Perception Model with Persistent State", CVPR 2025
19. "OmniVGGT: Omni-Modality Driven Visual Geometry Grounded Transformer" (arxiv: 2511.10560)
20. "VGGT-SLAM: Dense RGB SLAM Optimized on the SL(4) Manifold" (arxiv: 2505.12549)
21. "Token Reduction Should Go Beyond Efficiency in Generative Models" (arxiv: 2505.18227)
22. KwanWaiPang/Awesome-Transformer-based-SLAM (GitHub survey repo)
