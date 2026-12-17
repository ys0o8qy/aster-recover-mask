import React, { useEffect, useRef, useState } from 'react'
import { ArrowRight, CheckCircle2, ImagePlus, ScanSearch, ShieldCheck, Sparkles } from 'lucide-react'
import { SIMULATOR_PRESETS } from '../engine/wechatSimulator'
import type { SimulatorPreset } from '../engine/types'

interface LandingViewProps {
  onImageUpload: (file: File) => void
  onTryPreset: (preset: SimulatorPreset) => void
}

const FEATURED_PRESET_IDS = ['contract-1000w', 'verify-code', 'multi-bubble-auto']

export const LandingView: React.FC<LandingViewProps> = ({
  onImageUpload,
  onTryPreset,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const demoCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const [isDragging, setIsDragging] = useState(false)

  // Draw a crisp real mini WeChat mosaic example for the "how it works" visual strip
  useEffect(() => {
    const canvas = demoCanvasRef.current
    if (!canvas) return
    const W = 230
    const H = 48
    canvas.width = W
    canvas.height = H
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) return

    // Green WeChat bubble
    ctx.fillStyle = '#95EC69'
    ctx.beginPath()
    ctx.roundRect(0, 0, W, H, 10)
    ctx.fill()

    // Crisp text
    ctx.fillStyle = '#181818'
    ctx.font = '400 22px -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans SC", sans-serif'
    ctx.textBaseline = 'middle'
    ctx.fillText('合同金额是1000万', 16, 25)

    // Apply real 7px mosaic on the number portion ("1000")
    const img = ctx.getImageData(0, 0, W, H)
    const d = img.data
    const B = 7
    for (let by = 6; by < H - 6; by += B) {
      for (let bx = 12; bx < W - 12; bx += B) {
        const sx = Math.min(W - 2, bx + 3)
        const sy = Math.min(H - 2, by + 3)
        const i0 = (sy * W + sx) * 4
        const r = d[i0]
        const g = d[i0 + 1]
        const b = d[i0 + 2]
        for (let y = by; y < Math.min(H - 6, by + B); y++) {
          for (let x = bx; x < Math.min(W - 12, bx + B); x++) {
            const p = (y * W + x) * 4
            d[p] = r
            d[p + 1] = g
            d[p + 2] = b
            d[p + 3] = 255
          }
        }
      }
    }
    ctx.putImageData(img, 0, 0)
  }, [])

  const featuredPresets = SIMULATOR_PRESETS.filter((p) =>
    FEATURED_PRESET_IDS.includes(p.id),
  )

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setIsDragging(false)
    const file = e.dataTransfer.files?.[0]
    if (file && file.type.startsWith('image/')) {
      onImageUpload(file)
    }
  }

  return (
    <div className="mx-auto flex max-w-4xl flex-col gap-8 px-4 py-10 sm:py-14">
      {/* Minimal Hero Title */}
      <div className="text-center">
        <div className="mb-3 inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300">
          <ShieldCheck className="h-3.5 w-3.5" />
          100% 浏览器本地运算 · 截图不上传服务器
        </div>
        <h2 className="text-2xl font-bold tracking-tight text-zinc-50 sm:text-3xl">
          微信马赛克文字还原工具
        </h2>
        <p className="mx-auto mt-2.5 max-w-xl text-sm leading-relaxed text-zinc-400">
          上传或粘贴一张打了像素马赛克的微信聊天截图，自动定位打码位置并反向比对像素特征，演示常规马赛克的隐私风险。
        </p>
      </div>

      {/* Primary Upload Dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault()
          setIsDragging(true)
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
        className={`group cursor-pointer rounded-2xl border-2 border-dashed p-8 text-center transition sm:p-11 ${
          isDragging
            ? 'border-emerald-400 bg-emerald-500/10'
            : 'border-zinc-700/80 bg-zinc-900/50 hover:border-emerald-500/60 hover:bg-zinc-900/80'
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0]
            if (f) onImageUpload(f)
            e.target.value = ''
          }}
        />

        <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-emerald-500/15 ring-1 ring-emerald-500/30 transition group-hover:scale-105 group-hover:bg-emerald-500/20">
          <ImagePlus className="h-7 w-7 text-emerald-400" />
        </div>

        <p className="text-base font-semibold text-zinc-100">
          点击上传微信打码截图，拖拽到此处，或直接按{' '}
          <kbd className="rounded-md border border-zinc-700 bg-zinc-800 px-1.5 py-0.5 font-mono text-xs text-emerald-300">
            ⌘V / Ctrl+V
          </kbd>{' '}
          粘贴
        </p>
        <p className="mt-1.5 text-xs text-zinc-500">
          支持 PNG / JPG 微信聊天截图 · 无需手动框选，自动检测所有像素马赛克气泡
        </p>
      </div>

      {/* Quick One-Click Live Demos */}
      <div className="flex flex-col items-center gap-2.5">
        <span className="text-xs text-zinc-500">手头没有截图？点一个示例立刻看效果：</span>
        <div className="flex flex-wrap justify-center gap-2">
          {featuredPresets.map((preset) => (
            <button
              key={preset.id}
              type="button"
              onClick={() => onTryPreset(preset)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-800 bg-zinc-900 px-3.5 py-2 text-xs font-medium text-zinc-200 transition hover:border-emerald-500/50 hover:bg-emerald-500/10 hover:text-emerald-200"
            >
              <Sparkles className="h-3.5 w-3.5 text-emerald-400" />
              {preset.label}
              <ArrowRight className="h-3 w-3 opacity-50" />
            </button>
          ))}
        </div>
      </div>

      {/* Visual Example & 3-Step Guide */}
      <div className="rounded-2xl border border-zinc-800/90 bg-zinc-900/40 p-5 sm:p-6">
        <div className="mb-5 flex flex-col items-center justify-between gap-4 rounded-xl border border-zinc-800/80 bg-zinc-950/70 p-4 sm:flex-row">
          <div className="flex flex-col items-center gap-1.5 sm:items-start">
            <span className="text-[11px] font-medium text-zinc-500">输入：微信像素马赛克</span>
            <canvas ref={demoCanvasRef} className="pixelated rounded-lg shadow" />
          </div>

          <div className="flex flex-col items-center gap-1 text-emerald-400">
            <ArrowRight className="h-5 w-5 rotate-90 sm:rotate-0" />
            <span className="font-mono text-[10px] text-zinc-500">本地像素比对</span>
          </div>

          <div className="flex flex-col items-center gap-1.5 sm:items-end">
            <span className="text-[11px] font-medium text-zinc-500">输出：还原结果与残差验证</span>
            <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-4 py-2.5 font-mono text-base font-bold text-emerald-200">
              合同金额是1000万
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <div className="flex gap-3">
            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-zinc-800 font-mono text-xs font-bold text-emerald-400">
              1
            </div>
            <div>
              <h3 className="flex items-center gap-1.5 text-xs font-semibold text-zinc-200">
                <ScanSearch className="h-3.5 w-3.5 text-emerald-400" />
                贴图自动定位
              </h3>
              <p className="mt-1 text-xs leading-relaxed text-zinc-500">
                无需画框，自动找出图中所有像素马赛克气泡并测出块宽与采样方式。
              </p>
            </div>
          </div>

          <div className="flex gap-3">
            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-zinc-800 font-mono text-xs font-bold text-emerald-400">
              2
            </div>
            <div>
              <h3 className="flex items-center gap-1.5 text-xs font-semibold text-zinc-200">
                <Sparkles className="h-3.5 w-3.5 text-emerald-400" />
                选内容类型一键还原
              </h3>
              <p className="mt-1 text-xs leading-relaxed text-zinc-500">
                数字、验证码、已知前后文的模板秒出结果；长中文可按需开启 WebGPU 本地 AI。
              </p>
            </div>
          </div>

          <div className="flex gap-3">
            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-zinc-800 font-mono text-xs font-bold text-emerald-400">
              3
            </div>
            <div>
              <h3 className="flex items-center gap-1.5 text-xs font-semibold text-zinc-200">
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                看对比图、点字微调
              </h3>
              <p className="mt-1 text-xs leading-relaxed text-zinc-500">
                通过“原图 vs 仿真重打码”一眼验真；点击任意单字即可锁定并即时重算。
              </p>
            </div>
          </div>
        </div>
      </div>

      <p className="text-center text-[11px] text-zinc-600">
        安全提示：仅用于自查与演示像素马赛克的隐私风险。保护敏感信息请使用纯色实心涂抹或直接裁剪。
      </p>
    </div>
  )
}
