# MaskScope 项目进展记录

- **GitHub 仓库**：https://github.com/ys0o8qy/aster-recover-mask
- **在线体验 (GitHub Pages)**：https://ys0o8qy.github.io/aster-recover-mask/
- **最近更新**：2026-12-17

---

## 一、项目目标

探索**纯浏览器前端、尽量不依赖云端超大模型**的微信像素马赛克文字还原方案，并部署为公开可访问的零后端静态服务（图片全程留在用户本地，不上传服务器）。

---

## 二、已完成里程碑

### 1. 原理调研与架构定型
- 调研并拆解了 GPT-6.3 Astra 破解微信打码截图的核心链路：**多模态侦察 + 沙盒写代码正向仿真 + 语义先验剪枝 + 多轮残差图自纠错**。
- 通过对真实微信打码对比图的逐像素逆向，确认了 3 个关键真实世界特征：
  1. **小数马赛克步长（Fractional $B$）**：截图经转发/缩放后块宽呈非整数（如 `10.42px`、`10.70px`），纯整数网格检测会漂移成 $2B$ 谐波。
  2. **微信原生点采样算子（Point / 2×2 Tap）**：真实微信像素马赛克并非全块均值（Box Average），而是高对比度点采样（活跃块墨水密度 95 分位 `p95 > 0.68`，RMSE `0.156` 明显优于块均值 `0.227`）。
  3. **缩放斜坡与清晰笔画的区分**：双线性缩放后的马赛克块边缘呈单调 2px 斜坡，而清晰明文细笔画在 1~2px 内会出现亮度梯度正负号反转。

### 2. 纯前端核心引擎（零后端静态站点）
- **无框选双路自动定位**：[autoDetector.ts](src/engine/autoDetector.ts)
  - Path A（微信绿底气泡优先分割 + 高频清晰明文剔除 + 多行谷底切分 + 子框包含去重）+ Path B（全图平坦块游程检测兜底）。
  - 支持从同图未打码明文自动标定字号；无明文时利用 iOS 微信单行气泡高度比例（`H_1line × 0.42`）进行跨气泡几何字号标定。
- **浮点步长网格检测与算子自动判别**：[imageAnalysis.ts](src/engine/imageAnalysis.ts)
  - 边距无关超额边缘能量比检测器（整数快筛 + `0.25px / 0.05px` 浮点精扫）。
  - RGB $\to$ 1D 墨水密度投影（通吃白底、绿底、深色模式，抗 JPEG 色度压缩），前置拦截不可还原的花纹马赛克与纯色实心涂抹。
  - 按 `p95` 自动判别微信点采样（`point`）与块均值（`box`）。
- **离线烘焙苹果原生 `PingFang SC` 字形库（优化 1）**：[bake_pingfang.swift](scripts/bake_pingfang.swift)、[bakedPingFang.ts](src/engine/bakedPingFang.ts)
  - 用 macOS 原生 CoreText 离线烘焙 **3,849 个常用字形**（3,755 GB2312 一级汉字 + 数字 + 英文 + 标点）至 `public/assets/pingfang-glyphs.bin`（gzip 后约 **522 KB**），消除 Windows / Android 浏览器缺失苹方字体造成的跨端失真。
  - 在 [solver.ts](src/engine/solver.ts) 中加入微信点采样 `(tapU, tapV)` 联合对齐寻优。
- **4.5 万真实中文词库 + 4 万加权二元词频解码（优化 2）**：[build_lexicon.py](scripts/build_lexicon.py)、[wordLexicon.ts](src/engine/wordLexicon.ts)
  - 基于 MIT 开源 `jieba` 语料词频构建 `public/assets/zh-lexicon.txt`（45,000 真实 2~4 字词 + 40,000 加权相邻字对，gzip 后约 **403 KB**），显著抑制生僻字乱码组合。
- **WebGPU 加速与可选端侧小模型受约束解码**：[webgpuPruner.ts](src/engine/webgpuPruner.ts)、[webgpuLlm.worker.ts](src/engine/webgpuLlm.worker.ts)
  - 实现 WGSL Compute Shader 3,755 字并行物理剪枝（带 CPU 等价兜底）。
  - 集成 `@huggingface/transformers` v4（完全懒加载隔离在独立 Worker 中），支持按需在浏览器本地运行 `Qwen2.5-0.5B-Instruct`（支持 `hf-mirror.com` 镜像），通过自定义 `MosaicPhysicalLogitsProcessor` 做逐 Token 物理 Logit Masking。

### 3. 极简产品 UI 与自动化部署
- **极简两态 UI**：[LandingView.tsx](src/components/LandingView.tsx)、[App.tsx](src/App.tsx)、[CanvasWorkspace.tsx](src/components/CanvasWorkspace.tsx)、[ResultPanel.tsx](src/components/ResultPanel.tsx)
  - 移除数字/模板/自定义模拟器/高级参数等冗余控件，聚焦直线流程：**上传或 `⌘V` 粘贴图片 $\to$ 自动框出打码气泡 $\to$ 一键「开始还原」**。
  - 若最高像素匹配度低于阈值（`< 52%`），直接如实提示 **「未匹配到可靠文字」**，不强行展示乱码；高匹配结果支持「原图 vs 重打码」对比与点击单字锁定重算。
- **CI/CD 与验证**：[deploy-pages.yml](.github/workflows/deploy-pages.yml)
  - 全部 **18/18 项 Vitest 单测**通过（含真图零框选检测、小数步长、微信点采样、烘焙 `PingFang SC` 全量 3,755 字盲解 `我不清楚` 与 `明天下午开会` 100% 命中）；`oxlint` 0 警告，`pnpm build` 0 报错，首屏 JS 仅 **~107 KB gzipped**。

---

## 三、当前能力边界

- **表现良好**：标准像素马赛克（`B ≈ 4~8px`）、短中句日常中文、含清晰明文或单行规则气泡的 iOS 微信截图。
- **仍存在瓶颈**：
  1. **极粗点采样 + 二次缩放 + 无上下文长文**（例如每字仅落 `2.3×2.3` 个采样点）：纯像素模板 MSE 对 1px 相位误差、重度缩放和压缩噪点依然敏感，且单字视觉碰撞多，纯词频 2-gram 无法提供跨整段专业语义。
  2. **微信花纹马赛克与实心涂抹**：底层像素信息已彻底丢失，数学上不可逆。

---

## 四、下一步计划（Step 3：iOS 微信专用 ~12MB ONNX 视觉小模型）

为了在不依赖云端超大模型的前提下实现准确率质变，计划围绕 **限定 iOS 微信** 推进以下 5 步：

- [ ] **Step 3.1 真机算子标定**：采集 1~2 组真机 iPhone 微信「打码前原图 + 微信自带像素马赛克图」配对样本，锁死精确采样核、网格原点与压缩特性。
- [ ] **Step 3.2 百万级 iOS 合成数据管线 (`training/`)**：基于已烘焙的 CoreText `PingFang SC` 字形与开源中文口语对话语料（LCCC / 微博等），离线合成 200~500 万张统一 1D 墨水密度行图（`H = 48px`，覆盖小数块宽 `B ∈ [4..14]`、随机相位、点采样/均值、缩放模糊与 JPEG 压缩）。
- [ ] **Step 3.3 轻量视觉模型训练**：训练 `SVTR-Tiny` 或 `ConvNeXt-Nano + BiGRU + CTC`（8M~15M 参数，3,850 类词表，单卡 4090 约 4~8 小时），采用由细码到粗码的课程学习策略。
- [ ] **Step 3.4 INT8 ONNX 导出与真机评测**：导出动态宽度 ONNX 并做 INT8 量化（目标 ~10~15MB），在独立真机 iPhone 实拍测试集上分档评测单字准确率（CER）与整句命中率。
- [ ] **Step 3.5 纯前端 `onnxruntime-web` 集成**：模型托管至 CDN / HuggingFace 并由浏览器 `Cache API` 按需缓存，推理输出 `T × 3850` 概率矩阵后无缝接入现有 **4.5 万词库 CTC Prefix Beam Search** + **烘焙 `PingFang SC` 反向重打码验真**。
- [ ] **（可选 Step 4）轻量双向重排小模型**：接入 ~15MB 中文 `ALBERT-tiny / RoBERTa-tiny`（ONNX）利用左右双向上下文对 Top-20 候选句重排消歧。
