# RANSAC-VGGT: Geometry-Verified Token Selection for Scalable Visual Geometry Transformers

## 1. 核心思想

借鉴 ORB-SLAM 中 NMS + RANSAC 的两阶段筛选逻辑，在 VGGT/π³ 的推理过程中对 token 进行几何一致性验证，保留"少而精"的 inlier token，从而在有限计算预算下支撑更长序列、更高精度的 3D 重建。

**核心 claim**: 每帧 ~1041 个 token 中，真正对几何推理有贡献的只是一部分。通过显式的几何验证筛选出 inlier token，可以实现：
- 同等显存预算下处理更长序列
- 减少噪声 token 对 attention 的干扰，提升精度
- 类似 RANSAC 的鲁棒性 — 少而精 > 多而杂

## 2. 与现有工作的区别

| 方法 | 策略 | 目标 | 粒度 | 几何验证 | 迭代 |
|---|---|---|---|---|---|
| FastVGGT | 相似度合并 | 加速 | Token | ✗ | ✗ |
| Faster VGGT | Block-sparse mask | 加速 | Attention block | ✗ | ✗ |
| LiteVGGT | Geometry-aware merging | 加速 | Token | 部分（重要性评分） | ✗ |
| FlashVGGT | 描述符压缩 | 加速 | Token | ✗ | ✗ |
| RobustVGGT | Outlier rejection | 鲁棒性 | **视图级** | 隐式 | ✗ |
| **Ours** | **几何验证筛选** | **精度+可扩展性** | **Token 级** | **显式 MVG** | **✓** |

**关键差异**:
1. **不是为了快** — 可能引入额外计算（几何验证），但换来更好的精度和更长序列能力
2. **显式几何验证** — 不是用特征相似度判断冗余，而是用多视图几何约束验证 token 的可靠性
3. **Coarse-to-fine 迭代** — 粗对齐 → 筛选 → 精细对齐，类 RANSAC 的迭代精化
4. **Token 级 inlier/outlier 区分** — 比 RobustVGGT 的视图级更细粒度

## 3. 方法概述

### 3.1 类比 ORB-SLAM Pipeline

```
ORB-SLAM:                          RANSAC-VGGT:
─────────                          ────────────
ORB 特征提取 (大量点)        →     DINO patchify (1041 tokens/帧)
        ↓                                  ↓
NMS (空间冗余抑制)           →     Stage 1: 表示冗余压缩
        ↓                                  ↓
描述子匹配                   →     前几层 Global Attention (建立跨视图关联)
        ↓                                  ↓
RANSAC 几何验证              →     Stage 2: MVG 几何一致性验证
        ↓                                  ↓
保留 inlier, 丢弃 outlier   →     保留 inlier token, mask outlier token
        ↓                                  ↓
用 inlier 估计位姿           →     用 inlier token 继续后续层推理
        ↓                                  ↓
(可选) 迭代精化              →     (可选) 用精细结果重新验证
```

### 3.2 两阶段设计

#### Stage 1: 表示冗余压缩（类 NMS）

目标：去除空间上冗余的 token（平坦区域、相邻相似 patch）

方法选项：
- 直接借用 FastVGGT/LiteVGGT 的 token merging
- 或者更简单：基于 token norm / 梯度幅度做 top-k 保留
- 这一步是"无害"的压缩，不涉及几何判断

效果：每帧从 ~1041 token 压缩到 ~300-500 token

#### Stage 2: 几何一致性验证（类 RANSAC）

目标：从剩余 token 中识别几何一致的 inlier

**输入**：经过前 L_coarse 层（如 layer 0-4）后的 token 特征 + 初步深度/位姿估计

**验证流程**：

1. **获取初步几何估计**：
   - VGGT 在 layer 4 后就有第一次深度输出
   - Camera token 给出初步位姿估计

2. **对每个 token 做跨视图几何校验**：
   - 用深度将 token 对应的 patch 反投影到 3D
   - 用位姿投影到其他帧
   - 检查重投影位置与该 token 在 Global Attention 中实际关注的位置是否一致
   - 计算 reprojection error 或 Sampson error

3. **Token 分类**：
   - Reprojection error < threshold → **inlier** (保留)
   - Reprojection error > threshold → **outlier** (mask 掉)
   - 无明确跨视图对应（如天空、遮挡区域）→ **uncertain** (可选策略)

4. **后续层只在 inlier token 上计算 Global Attention**

#### (可选) Stage 3: 迭代精化

- 用 inlier token 跑完后续层，得到更精确的深度/位姿
- 用更精确的几何估计重新验证 Stage 2 中被标记为 uncertain 的 token
- 可能恢复一些被误杀的 token，或确认更多 outlier

### 3.3 几何验证的具体信号

可以组合使用多种信号：

| 信号 | 含义 | 计算方式 |
|---|---|---|
| Reprojection error | Token 的 3D 位置投影到其他帧后与 attention 指向是否一致 | 需要深度+位姿 |
| Attention entropy | Token 的跨视图 attention 是否集中 | 低熵=有明确对应=inlier |
| Attention reciprocity | A→B 且 B→A 的双向一致性 | 对称性检查 |
| Epipolar consistency | Token 对是否满足极线约束 | 需要位姿（或用 attention head 隐式编码） |
| Depth consistency | 从不同视图估计的同一点深度是否一致 | 多视图深度交叉验证 |

### 3.4 处理 Dense Output 的需求

VGGT 需要 per-token 输出（深度图等）。被 mask 的 token 位置需要恢复：

选项：
- **插值**：用相邻 inlier token 的输出插值填充
- **最后一层恢复**：在最后几层重新引入所有 token，用 inlier 的精确特征引导 outlier 位置的预测
- **Confidence map**：输出时附带 confidence，outlier 位置标记为低置信度

## 4. 与 Base 模型的适配

### 4.1 基于 VGGT

优势：
- 第一帧作为参考帧，提供天然的几何锚点
- 中间层有深度输出（layer 4, 11, 17, 23），可以直接用于验证
- 生态成熟，对比实验方便

挑战：
- 对输入顺序敏感
- 第一帧的 token 不能轻易丢弃

### 4.2 基于 π³

优势：
- 置换等变，token 筛选标准更纯粹（不依赖位置先验）
- 没有"特权帧"，所有 token 平等竞争
- 后续加速工作少，novelty 空间大

挑战：
- 仿射不变位姿，做 reprojection 需要额外处理尺度
- 代码生态相对新

## 5. 预期实验

### 5.1 验证核心假设

- **Token 质量分析**：可视化 VGGT 中哪些 token 对最终重建贡献大/小
- **Oracle 实验**：用 GT 深度/位姿做完美的几何验证，看 token pruning 的上界
- **Ablation**：不同 pruning ratio 下的精度-序列长度 trade-off

### 5.2 对比实验

- vs VGGT baseline（同序列长度下精度对比）
- vs FastVGGT/LiteVGGT（同加速比下精度对比）
- vs VGGT（更长序列：我们能跑 1000 帧时 VGGT OOM）

### 5.3 Benchmark

- ScanNet（室内，长序列）
- 7Scenes / NRGBD
- TUM-dynamics（动态场景 — outlier token 更多）
- Tanks & Temples（大规模室外）

## 6. 潜在风险与需要验证的问题

1. **中间层深度/位姿精度够不够做验证？** 
   - 如果太不准，阈值要很松，筛选效果有限
   - 需要实验确认 layer 4 的深度质量

2. **几何验证的计算开销**
   - Reprojection 本身不贵，但如果对所有 token pair 都做就很贵
   - 可能需要只对 top-k attention 的 pair 做验证

3. **Dense output 恢复质量**
   - 被 mask 的位置能否通过插值/最后几层恢复到可接受的质量
   - 这决定了 pruning ratio 的上限

4. **Frame Evidence Rolling Memory (2603.07690) 的反面观点**
   - 这篇论文在附录中论证了"token-level compression 不适合 geometric streaming"
   - 需要仔细看他们的论点，确认是否适用于你的场景（他们讨论的是 streaming，你是 batch）

5. **与 LiteVGGT 的区分度**
   - LiteVGGT 也做了 "geometry-aware" token merging
   - 但它的 geometry-aware 是用 token 的几何重要性评分来选 anchor，不是做 MVG 验证
   - 需要在论文中清晰区分

## 7. 一句话总结

**RANSAC-VGGT 将传统 SfM 中的几何验证思想引入 Visual Geometry Transformer 的 token 空间，通过显式的多视图几何一致性校验在 token 级别区分 inlier/outlier，实现"fewer but better tokens"，从而在有限计算预算下支撑更长序列和更高精度的 3D 重建。**
