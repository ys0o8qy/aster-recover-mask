import React, { useEffect, useRef, useState } from 'react'
import { ArrowRight, ImagePlus, ShieldCheck, Sparkles } from 'lucide-react'

interface LandingViewProps {
  onImageUpload: (file: File) => void
  onTryExample: () => void
}

export const LandingView: React.FC<LandingViewProps> = ({
  onImageUpload,
  onTryExample,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const demoCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const [isDragging, setIsDragging] = useState(false)

  // Draw a crisp mini WeChat mosaic example so visitors understand the tool in 1 second
  useEffect(() => {
    const canvas = demoCanvasRef.current
    if (!canvas) return
    const W = 224
    const H = 46
    canvas.width = W
    canvas.height = H
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) return

    ctx.fillStyle = '#95EC69'
    ctx.beginPath()
    ctx.roundRect(0, 0, W, H, 10)
    ctx.fill()

    ctx.fillStyle = '#181818'
    ctx.font = '400 22px -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans SC", sans-serif'
    ctx.textBaseline = 'middle'
    ctx.fillText('明天下午3点开会', 16, 24)

    const img = ctx.getImageData(0, 0, W, H)
    const d = img.data
    const B = 6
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

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setIsDragging(false)
    const file = e.dataTransfer.files?.[0]
    if (file && file.type.startsWith('image/')) {
      onImageUpload(file)
    }
  }

  return (
    <div className="mx-auto flex max-w-3xl flex-col gap-7 px-4 py-12 sm:py-16">
      <div className="text-center">
        <div className="mb-3 inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300">
          <ShieldCheck className="h-3.5 w-3.5" />
          纯浏览器本地计算 · 图片不上传
        </div>
        <h2 className="text-2xl font-bold tracking-tight text-zinc-50 sm:text-3xl">
          微信马赛克文字还原
        </h2>
        <p className="mx-auto mt-2 max-w-lg text-sm text-zinc-400">
          放入微信像素马赛克截图，自动定位打码气泡并尝试还原文字；若信息损坏过多无法匹配，会直接如实告知。
        </p>
      </div>

      {/* Main Upload / Paste Dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault()
          setIsDragging(true)
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
        className={`group cursor-pointer rounded-2xl border-2 border-dashed p-9 text-center transition sm:p-12 ${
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

        <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-emerald-500/15 ring-1 ring-emerald-500/30 transition group-hover:scale-105">
          <ImagePlus className="h-7 w-7 text-emerald-400" />
        </div>

        <p className="text-base font-semibold text-zinc-100">
          点击上传截图、拖拽图片，或直接{' '}
          <kbd className="rounded-md border border-zinc-700 bg-zinc-800 px-1.5 py-0.5 font-mono text-xs text-emerald-300">
            ⌘V / Ctrl+V
          </kbd>{' '}
          粘贴
        </p>
        <p className="mt-1.5 text-xs text-zinc-500">无需手动框选，自动检测微信打码区域</p>
      </div>

      {/* Simple Visual Example + Single Try Button */}
      <div className="rounded-2xl border border-zinc-800/90 bg-zinc-900/40 p-5">
        <div className="flex flex-col items-center justify-between gap-4 sm:flex-row">
          <div className="flex flex-col items-center gap-1.5 sm:items-start">
            <span className="text-[11px] text-zinc-500">示例输入</span>
            <canvas ref={demoCanvasRef} className="pixelated rounded-lg shadow" />
          </div>

          <ArrowRight className="h-5 w-5 shrink-0 rotate-90 text-emerald-400 sm:rotate-0" />

          <div className="flex flex-col items-center gap-1.5 sm:items-end">
            <span className="text-[11px] text-zinc-500">自动定位并尝试还原</span>
            <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-4 py-2 font-mono text-base font-bold text-emerald-200">
              明天下午3点开会
            </div>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-zinc-800/80 pt-4 text-xs text-zinc-400">
          <span>操作方式：上传截图 → 点图中绿框选气泡 → 点「开始还原」</span>
          <button
            type="button"
            onClick={onTryExample}
            className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800 px-3 py-1.5 font-medium text-zinc-100 transition hover:border-emerald-500/50 hover:bg-emerald-500/15 hover:text-emerald-200"
          >
            <Sparkles className="h-3.5 w-3.5 text-emerald-400" />
            用示例图试一下
          </button>
        </div>
      </div>
    </div>
  )
}
