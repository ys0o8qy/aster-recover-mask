import React, { useEffect, useRef, useState } from 'react'
import { Crosshair, Grid3X3, ScanSearch } from 'lucide-react'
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
  onRoiChange: (roi: Rect) => void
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
  onRoiChange,
}) => {
  const mainCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const zoomCanvasRef = useRef<HTMLCanvasElement | null>(null)

  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null)
  const [dragCurrent, setDragCurrent] = useState<{ x: number; y: number } | null>(null)
  const [inspectorOpen, setInspectorOpen] = useState(false)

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

  // Draw full image + clickable auto-detected mosaic boxes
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

        ctx.setLineDash([])
        const label = regions.length > 1 ? `#${reg.index}` : '已自动定位'
        ctx.font = '600 12px -apple-system, BlinkMacSystemFont, sans-serif'
        const tw = ctx.measureText(label).width + 12
        const tagY = r.y > 22 ? r.y - 20 : r.y + 4
        ctx.fillStyle = isActive ? '#059669' : '#0284c7'
        ctx.fillRect(r.x, tagY, tw, 18)
        ctx.fillStyle = '#ffffff'
        ctx.fillText(label, r.x + 6, tagY + 13)
        ctx.restore()
      }
    } else {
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
        ctx.restore()
      }
    }
  }, [imageData, detectionReport, selectedRegionId, roi, dragStart, dragCurrent])

  // Draw zoomed grid inspector only when user opens it
  useEffect(() => {
    if (!inspectorOpen) return
    const canvas = zoomCanvasRef.current
    if (!canvas || !imageData || !roi || !gridInfo) return

    const scale = Math.max(2, Math.min(4, Math.floor(540 / Math.max(1, roi.w))))
    const w = Math.max(1, Math.round(roi.w))
    const h = Math.max(1, Math.round(roi.h))
    canvas.width = w * scale
    canvas.height = h * scale
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    ctx.imageSmoothingEnabled = false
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

    const { blockSize: B, offsetX: ox, offsetY: oy, rows, cols } = gridInfo
    ctx.strokeStyle = 'rgba(16, 185, 129, 0.55)'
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
  }, [inspectorOpen, imageData, roi, gridInfo])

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
      {/* Main Screenshot Card */}
      <div className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-3.5">
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs">
            <ScanSearch className="h-4 w-4 text-emerald-400" />
            <span className="font-medium text-zinc-200">
              {regions.length > 0
                ? regions.length > 1
                  ? `已自动发现 ${regions.length} 处打码，点击绿/蓝框切换`
                  : '已自动定位马赛克区域'
                : '未自动检出标准像素马赛克'}
            </span>
          </div>

          <button
            type="button"
            onClick={onToggleManualDrag}
            className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] transition ${
              manualDragEnabled
                ? 'bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/40'
                : 'text-zinc-500 hover:bg-zinc-800 hover:text-zinc-300'
            }`}
          >
            <Crosshair className="h-3 w-3" />
            {manualDragEnabled ? '完成手动框选' : '定位不准？手动补选'}
          </button>
        </div>

        {/* Multi-region quick switcher */}
        {regions.length > 1 && (
          <div className="mb-2.5 flex flex-wrap gap-1.5">
            {regions.map((reg) => (
              <button
                key={reg.id}
                type="button"
                onClick={() => onSelectDetectedRegion(reg)}
                className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                  reg.id === selectedRegionId
                    ? 'bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/50'
                    : 'bg-zinc-950 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                打码 #{reg.index}
              </button>
            ))}
          </div>
        )}

        <div className="checker-bg flex justify-center overflow-hidden rounded-xl border border-zinc-800/80 p-3">
          {imageData && (
            <canvas
              ref={mainCanvasRef}
              onClick={handleCanvasClick}
              onMouseDown={handleMouseDown}
              onMouseMove={handleMouseMove}
              onMouseUp={finishDrag}
              onMouseLeave={finishDrag}
              className={`max-h-[440px] max-w-full rounded-lg shadow-lg ${
                manualDragEnabled ? 'cursor-crosshair' : 'cursor-pointer'
              }`}
            />
          )}
        </div>

        {gridInfo?.unrecoverableWarning && (
          <div className="mt-2.5 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
            {gridInfo.unrecoverableWarning}
          </div>
        )}
      </div>

      {/* Collapsible Technical Grid Inspector (hidden by default to reduce clutter) */}
      {roi && gridInfo && (
        <details
          open={inspectorOpen}
          onToggle={(e) => setInspectorOpen(e.currentTarget.open)}
          className="rounded-xl border border-zinc-800/80 bg-zinc-900/40"
        >
          <summary className="flex cursor-pointer items-center justify-between px-3.5 py-2.5 text-xs text-zinc-400 hover:text-zinc-200">
            <span className="inline-flex items-center gap-1.5">
              <Grid3X3 className="h-3.5 w-3.5 text-emerald-400" />
              查看马赛克网格标定细节
            </span>
            <span className="font-mono text-[11px] text-zinc-500">
              B={Number.isInteger(gridInfo.blockSize) ? gridInfo.blockSize : gridInfo.blockSize.toFixed(1)}px ·{' '}
              {gridInfo.samplingMode === 'point' ? '微信点采样' : '块均值'}
            </span>
          </summary>
          <div className="border-t border-zinc-800/80 p-3">
            <div className="flex justify-center overflow-x-auto rounded-lg bg-zinc-950 p-2.5">
              <canvas ref={zoomCanvasRef} className="pixelated max-w-full rounded" />
            </div>
          </div>
        </details>
      )}
    </div>
  )
}
