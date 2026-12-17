import React, { useEffect, useRef, useState } from 'react'
import {
  Crosshair,
  Eye,
  EyeOff,
  Grid3X3,
  ScanSearch,
  Sparkles,
  Upload,
} from 'lucide-react'
import type { AutoDetectionReport, DetectedMosaicRegion } from '../engine/autoDetector'
import type { GridInfo, Rect } from '../engine/types'

interface CanvasWorkspaceProps {
  imageData: ImageData | null
  detectionReport: AutoDetectionReport | null
  selectedRegionId: string | null
  roi: Rect | null
  gridInfo: GridInfo | null
  manualDragEnabled: boolean
  onToggleManualDrag: () => void
  onSelectDetectedRegion: (region: DetectedMosaicRegion) => void
  onRedetect: () => void
  onRoiChange: (roi: Rect) => void
  onImageUpload: (file: File) => void
}

export const CanvasWorkspace: React.FC<CanvasWorkspaceProps> = ({
  imageData,
  detectionReport,
  selectedRegionId,
  roi,
  gridInfo,
  manualDragEnabled,
  onToggleManualDrag,
  onSelectDetectedRegion,
  onRedetect,
  onRoiChange,
  onImageUpload,
}) => {
  const mainCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const zoomCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null)
  const [dragCurrent, setDragCurrent] = useState<{ x: number; y: number } | null>(null)
  const [showGridOverlay, setShowGridOverlay] = useState(true)
  const [showInkMode, setShowInkMode] = useState(false)

  const getCanvasPoint = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = mainCanvasRef.current
    if (!canvas || !imageData) return null
    const rect = canvas.getBoundingClientRect()
    const scaleX = imageData.width / rect.width
    const scaleY = imageData.height / rect.height
    return {
      x: Math.max(0, Math.min(imageData.width, (e.clientX - rect.left) * scaleX)),
      y: Math.max(0, Math.min(imageData.height, (e.clientY - rect.top) * scaleY)),
    }
  }

  // Draw full image + all auto-detected mosaic regions (clickable!) or manual drag box
  useEffect(() => {
    const canvas = mainCanvasRef.current
    if (!canvas || !imageData) return

    canvas.width = imageData.width
    canvas.height = imageData.height
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    ctx.putImageData(imageData, 0, 0)

    const regions = detectionReport?.regions ?? []
    const dragRect =
      dragStart && dragCurrent
        ? {
            x: Math.min(dragStart.x, dragCurrent.x),
            y: Math.min(dragStart.y, dragCurrent.y),
            w: Math.abs(dragCurrent.x - dragStart.x),
            h: Math.abs(dragCurrent.y - dragStart.y),
          }
        : null

    // Render all auto-detected regions
    if (!dragRect && regions.length > 0) {
      for (const reg of regions) {
        const isActive = reg.id === selectedRegionId
        const r = isActive && roi ? roi : reg.roi
        ctx.save()
        ctx.strokeStyle = isActive ? '#10b981' : 'rgba(56, 189, 248, 0.85)'
        ctx.lineWidth = isActive ? 2.5 : 1.75
        if (!isActive) ctx.setLineDash([5, 3])
        ctx.strokeRect(r.x + 1, r.y + 1, Math.max(1, r.w - 2), Math.max(1, r.h - 2))

        if (isActive) {
          ctx.fillStyle = 'rgba(16, 185, 129, 0.08)'
          ctx.fillRect(r.x, r.y, r.w, r.h)
        }

        // Numbered badge
        ctx.setLineDash([])
        const label = `#${reg.index} 自动检出 · B=${reg.gridInfo.blockSize}px`
        ctx.font = '12px ui-monospace, SFMono-Regular, monospace'
        const tw = ctx.measureText(label).width + 12
        const tagY = r.y > 22 ? r.y - 20 : r.y + 4
        ctx.fillStyle = isActive ? '#059669' : '#0284c7'
        ctx.fillRect(r.x, tagY, tw, 18)
        ctx.fillStyle = '#ffffff'
        ctx.fillText(label, r.x + 6, tagY + 13)
        ctx.restore()
      }
    } else {
      // Fallback: show manual drag box or custom ROI
      const activeRect = dragRect ?? roi
      if (activeRect && activeRect.w > 2 && activeRect.h > 2) {
        ctx.save()
        ctx.strokeStyle = '#10b981'
        ctx.lineWidth = 2
        ctx.setLineDash(dragRect ? [6, 4] : [])
        ctx.strokeRect(
          activeRect.x + 1,
          activeRect.y + 1,
          Math.max(1, activeRect.w - 2),
          Math.max(1, activeRect.h - 2),
        )
        ctx.setLineDash([])
        const label = `手动区域 ${Math.round(activeRect.w)}×${Math.round(activeRect.h)}`
        ctx.font = '12px ui-monospace, SFMono-Regular, monospace'
        const tw = ctx.measureText(label).width + 12
        const tagY = activeRect.y > 22 ? activeRect.y - 20 : activeRect.y + 4
        ctx.fillStyle = '#059669'
        ctx.fillRect(activeRect.x, tagY, tw, 18)
        ctx.fillStyle = '#ffffff'
        ctx.fillText(label, activeRect.x + 6, tagY + 13)
        ctx.restore()
      }
    }
  }, [imageData, detectionReport, selectedRegionId, roi, dragStart, dragCurrent])

  // Draw zoomed ROI inspector with detected mosaic grid lines or 1D ink density blocks
  useEffect(() => {
    const canvas = zoomCanvasRef.current
    if (!canvas || !imageData || !roi || !gridInfo) return

    const scale = Math.max(2, Math.min(5, Math.floor(620 / Math.max(1, roi.w))))
    const w = Math.max(1, Math.round(roi.w))
    const h = Math.max(1, Math.round(roi.h))
    canvas.width = w * scale
    canvas.height = h * scale
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    ctx.imageSmoothingEnabled = false
    ctx.clearRect(0, 0, canvas.width, canvas.height)

    if (showInkMode) {
      ctx.fillStyle = '#09090b'
      ctx.fillRect(0, 0, canvas.width, canvas.height)
      const { blockSize: B, offsetX: ox, offsetY: oy, rows, cols, inkGrid } = gridInfo
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const val = inkGrid[r * cols + c]
          const lum = Math.round(val * 255)
          ctx.fillStyle = `rgb(${Math.round(lum * 0.2)}, ${lum}, ${Math.round(lum * 0.65)})`
          ctx.fillRect(
            (ox + c * B) * scale,
            (oy + r * B) * scale,
            B * scale,
            B * scale,
          )
        }
      }
    } else {
      const tmp = document.createElement('canvas')
      tmp.width = w
      tmp.height = h
      const tctx = tmp.getContext('2d')!
      const sx = Math.max(0, Math.round(roi.x))
      const sy = Math.max(0, Math.round(roi.y))
      const out = tctx.createImageData(w, h)
      for (let y = 0; y < h; y++) {
        const srcRow = Math.min(imageData.height - 1, sy + y)
        for (let x = 0; x < w; x++) {
          const srcCol = Math.min(imageData.width - 1, sx + x)
          const si = (srcRow * imageData.width + srcCol) * 4
          const di = (y * w + x) * 4
          out.data[di] = imageData.data[si]
          out.data[di + 1] = imageData.data[si + 1]
          out.data[di + 2] = imageData.data[si + 2]
          out.data[di + 3] = 255
        }
      }
      tctx.putImageData(out, 0, 0)
      ctx.drawImage(tmp, 0, 0, canvas.width, canvas.height)
    }

    if (showGridOverlay) {
      const { blockSize: B, offsetX: ox, offsetY: oy, rows, cols } = gridInfo
      ctx.strokeStyle = showInkMode ? 'rgba(255,255,255,0.2)' : 'rgba(16, 185, 129, 0.55)'
      ctx.lineWidth = 1
      ctx.beginPath()
      for (let c = 0; c <= cols; c++) {
        const gx = (ox + c * B) * scale + 0.5
        ctx.moveTo(gx, oy * scale)
        ctx.lineTo(gx, (oy + rows * B) * scale)
      }
      for (let r = 0; r <= rows; r++) {
        const gy = (oy + r * B) * scale + 0.5
        ctx.moveTo(ox * scale, gy)
        ctx.lineTo((ox + cols * B) * scale, gy)
      }
      ctx.stroke()
    }
  }, [imageData, roi, gridInfo, showGridOverlay, showInkMode])

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (manualDragEnabled) return
    const pt = getCanvasPoint(e)
    if (!pt || !detectionReport) return
    for (const reg of detectionReport.regions) {
      const r = reg.roi
      if (pt.x >= r.x && pt.x <= r.x + r.w && pt.y >= r.y && pt.y <= r.y + r.h) {
        onSelectDetectedRegion(reg)
        return
      }
    }
  }

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!manualDragEnabled) return
    const pt = getCanvasPoint(e)
    if (!pt) return
    setDragStart(pt)
    setDragCurrent(pt)
  }

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!manualDragEnabled || !dragStart) return
    const pt = getCanvasPoint(e)
    if (pt) setDragCurrent(pt)
  }

  const finishDrag = () => {
    if (!manualDragEnabled || !dragStart || !dragCurrent) return
    const rect: Rect = {
      x: Math.round(Math.min(dragStart.x, dragCurrent.x)),
      y: Math.round(Math.min(dragStart.y, dragCurrent.y)),
      w: Math.round(Math.abs(dragCurrent.x - dragStart.x)),
      h: Math.round(Math.abs(dragCurrent.y - dragStart.y)),
    }
    setDragStart(null)
    setDragCurrent(null)
    if (rect.w >= 12 && rect.h >= 10) {
      onRoiChange(rect)
    }
  }

  const regions = detectionReport?.regions ?? []

  return (
    <div className="flex flex-col gap-3">
      {/* Zero-Selection Auto-Detection Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-zinc-800 bg-zinc-900/70 px-3 py-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-300">
            <ScanSearch className="h-4 w-4" />
            {detectionReport
              ? regions.length > 0
                ? `已自动定位 ${regions.length} 处马赛克`
                : '未自动检出标准像素马赛克'
              : '等待截图输入'}
          </span>

          {detectionReport && (
            <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[11px] text-zinc-400">
              {detectionReport.elapsedMs}ms
              {detectionReport.detectedClearFontSize
                ? ` · 明文自标定 ${detectionReport.detectedClearFontSize}px`
                : ''}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onRedetect}
            disabled={!imageData}
            className="inline-flex items-center gap-1 rounded-lg bg-zinc-800 px-2 py-1.5 text-xs text-zinc-300 transition hover:bg-zinc-700 disabled:opacity-40"
          >
            <Sparkles className="h-3.5 w-3.5 text-emerald-400" />
            重新检测
          </button>

          <button
            type="button"
            onClick={onToggleManualDrag}
            title="正常情况无需框选；仅在特殊截图漏检时开启手动补选"
            className={`inline-flex items-center gap-1 rounded-lg px-2 py-1.5 text-xs transition ${
              manualDragEnabled
                ? 'bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/40'
                : 'text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200'
            }`}
          >
            <Crosshair className="h-3.5 w-3.5" />
            {manualDragEnabled ? '退出手动补选' : '手动补选'}
          </button>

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
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1.5 text-xs font-medium text-emerald-200 transition hover:bg-emerald-500/25"
          >
            <Upload className="h-3.5 w-3.5" />
            上传 / ⌘V 粘贴截图
          </button>
        </div>
      </div>

      {/* Detected Region Selector Pills (when multiple regions found) */}
      {regions.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[11px] text-zinc-500">自动检出目标：</span>
          {regions.map((reg) => {
            const active = reg.id === selectedRegionId
            return (
              <button
                key={reg.id}
                type="button"
                onClick={() => onSelectDetectedRegion(reg)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 font-mono text-xs transition ${
                  active
                    ? 'bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/50'
                    : 'border border-zinc-800 bg-zinc-900 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200'
                }`}
              >
                <span className="font-semibold">#{reg.index}</span>
                <span>
                  {reg.roi.w}×{reg.roi.h}
                </span>
                <span className="text-[10px] opacity-75">B={reg.gridInfo.blockSize}px</span>
              </button>
            )
          })}
        </div>
      )}

      {/* Main Canvas Stage */}
      <div className="checker-bg relative overflow-hidden rounded-xl border border-zinc-800 p-3">
        {imageData ? (
          <div className="flex flex-col items-center">
            <canvas
              ref={mainCanvasRef}
              onClick={handleCanvasClick}
              onMouseDown={handleMouseDown}
              onMouseMove={handleMouseMove}
              onMouseUp={finishDrag}
              onMouseLeave={finishDrag}
              className={`max-h-[420px] max-w-full rounded-lg border border-zinc-800 shadow-lg ${
                manualDragEnabled ? 'cursor-crosshair' : 'cursor-pointer'
              }`}
            />
            <p className="mt-2 text-[11px] text-zinc-500">
              {manualDragEnabled
                ? '手动补选模式已开启：可拖拽覆盖自动检测区域；再次点击“退出手动补选”恢复自动点选。'
                : regions.length > 1
                  ? '无需框选：已自动定位多处马赛克，直接点击图中绿/蓝框即可切换目标并还原。'
                  : '无需框选：上传或 ⌘V 粘贴任意微信截图，自动完成打码定位、网格测算与明文字号标定。'}
            </p>
          </div>
        ) : (
          <div className="flex h-56 flex-col items-center justify-center gap-2 text-zinc-500">
            <Upload className="h-8 w-8 opacity-40" />
            <p className="text-sm">上传微信打码截图，或直接按 ⌘V / Ctrl+V 粘贴，全自动定位马赛克</p>
          </div>
        )}
      </div>

      {/* Zoomed Grid Inspector */}
      {roi && gridInfo && (
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-3">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Grid3X3 className="h-4 w-4 text-emerald-400" />
              <span className="text-xs font-semibold text-zinc-200">
                自动标定透视
              </span>
              <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[11px] text-emerald-300">
                B={Number.isInteger(gridInfo.blockSize) ? gridInfo.blockSize : gridInfo.blockSize.toFixed(2)}px · ({gridInfo.offsetX}, {gridInfo.offsetY}) ·{' '}
                {gridInfo.cols}×{gridInfo.rows} 块
              </span>
              <span className="rounded bg-sky-500/15 px-1.5 py-0.5 font-mono text-[11px] text-sky-300">
                {gridInfo.samplingMode === 'point' ? '点采样(微信原生)' : '块均值(Box)'}
              </span>
              <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[11px] text-zinc-400">
                周期置信度 {Math.round(gridInfo.confidence * 100)}%
              </span>
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setShowInkMode((v) => !v)}
                className={`rounded-md px-2 py-1 text-[11px] font-medium transition ${
                  showInkMode
                    ? 'bg-emerald-500/20 text-emerald-300'
                    : 'bg-zinc-800 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {showInkMode ? '1D 墨水密度' : '原始像素'}
              </button>
              <button
                type="button"
                onClick={() => setShowGridOverlay((v) => !v)}
                className="inline-flex items-center gap-1 rounded-md bg-zinc-800 px-2 py-1 text-[11px] font-medium text-zinc-300 hover:bg-zinc-700"
              >
                {showGridOverlay ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
                网格线
              </button>
            </div>
          </div>

          <div className="flex justify-center overflow-x-auto rounded-lg bg-zinc-950 p-2.5">
            <canvas ref={zoomCanvasRef} className="pixelated max-w-full rounded" />
          </div>

          {gridInfo.unrecoverableWarning && (
            <div className="mt-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
              {gridInfo.unrecoverableWarning}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
