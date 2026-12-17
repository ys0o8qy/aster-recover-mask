# MaskScope (`aster-recover-mask`)

> 纯浏览器本地运行的微信像素马赛克文字还原工具  
> **在线体验 (GitHub Pages)**：https://ys0o8qy.github.io/aster-recover-mask/  
> **详细进展与路线图**：[PROGRESS.md](PROGRESS.md)

## 核心特性

- **零后端、零上传**：所有检测、渲染与推理均在浏览器本地完成，截图绝不离开本地设备。
- **无需框选**：上传、拖拽或 `⌘V / Ctrl+V` 粘贴截图后，自动定位所有微信像素马赛克气泡，支持小数步长（如 `10.4px / 10.7px`）与微信原生点采样自动判别。
- **苹果原生 `PingFang SC` 离线字形库**：预烘焙 3,849 个 CoreText 字形（~522 KB gzip），跨操作系统对齐 iOS 微信字形与字宽。
- **4.5 万真实中文词库解码**：内置 45,000 常用词 + 40,000 加权二元词频（~403 KB gzip），大幅抑制生僻字乱码；匹配度过低时如实提示“未匹配到可靠文字”。
- **可选 WebGPU 本地 AI 增强**：按需在浏览器本地运行 `Qwen2.5-0.5B-Instruct` 做逐 Token 物理受约束解码（无需 API Key）。

## 本地开发

```bash
pnpm install
pnpm dev
```

测试与构建：

```bash
pnpm test
pnpm lint
pnpm build
```

## 隐私与合规声明

本项目仅用于安全研究与演示常规像素马赛克的隐私泄露风险。分享敏感截图时，请使用**完全不透明的纯色实心涂抹或直接裁剪**，切勿仅依赖像素马赛克。
