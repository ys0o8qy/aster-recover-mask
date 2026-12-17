import React, { useEffect, useRef, useState } from 'react'
import { Crosshair, Eye, EyeOff, Grid3X3, Ruler, Upload } from 'lucide-react'
import type { GridInfo, Rect } from '../engine/types'

interface CanvasWorkspaceProps {
  imageData: ImageData | null
  roi: Rect | null
  gridInfo: GridInfo | null
  selectMode: 'mosaic' | 'clear-ref'
  onSelectModeChange: (mode: 'mosaic' | 'clear-ref') => void
  onRoiChange: (roi: Rect) => void
  onClearRefSelect: (rect: Rect) => void
  onImageUpload: (file: File) => void
}

export const CanvasWorkspace: React.FC<CanvasWorkspaceProps> = ({
  imageData,
  roi,
  gridInfo,
  selectMode,
  onSelectModeChange,
  onRoiChange,
  onClearRefSelect,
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

  // Draw full image + ROI overlay
  useEffect(() => {
    const canvas = mainCanvasRef.current
    if (!canvas || !imageData) return

    canvas.width = imageData.width
    canvas.height = imageData.height
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    ctx.putImageData(imageData, 0, 0)

    const activeRect =
      dragStart && dragCurrent
        ? {
            x: Math.min(dragStart.x, dragCurrent.x),
            y: Math.min(dragStart.y, dragCurrent.y),
            w: Math.abs(dragCurrent.x - dragStart.x),
            h: Math.abs(dragCurrent.y - dragStart.y),
          }
        : roi

    if (activeRect && activeRect.w > 2 && activeRect.h > 2) {
      // Dim outside region slightly when dragging or ROI selected
      ctx.save()
      ctx.fillStyle = 'rgba(0, 0, 0, 0.28)'
      ctx.fillRect(0, 0, imageData.width, activeRect.y)
      ctx.fillRect(
        0,
        activeRect.y + activeRect.h,
        imageData.width,
        imageData.height - (activeRect.y + activeRect.h),
      )
      ctx.fillRect(0, activeRect.y, activeRect.x, activeRect.h)
      ctx.fillRect(
        activeRect.x + activeRect.w,
        activeRect.y,
        imageData.width - (activeRect.x + activeRect.w),
        activeRect.h,
      )

      const isRef = selectMode === 'clear-ref' && dragStart !== null
      ctx.strokeStyle = isRef ? '#38bdf8' : '#10b981'
      ctx.lineWidth = 2
      ctx.setLineDash(dragStart ? [6, 4] : [])
      ctx.strokeRect(
        activeRect.x + 1,
        activeRect.y + 1,
        Math.max(1, activeRect.w - 2),
        Math.max(1, activeRect.h - 2),
      )

      // Label tag
      ctx.setLineDash([])
      const label = isRef
        ? `明文标定 ${Math.round(activeRect.w)}×${Math.round(activeRect.h)}`
        : `ROI ${Math.round(activeRect.w)}×${Math.round(activeRect.h)}`
      ctx.font = '12px ui-monospace, SFMono-Regular, monospace'
      const tw = ctx.measureText(label).width + 12
      const tagY = activeRect.y > 24 ? activeRect.y - 22 : activeRect.y + 4
      ctx.fillStyle = isRef ? '#0284c7' : '#059669'
      ctx.fillRect(activeRect.x, tagY, tw, 18)
      ctx.fillStyle = '#ffffff'
      ctx.fillText(label, activeRect.x + 6, tagY + 13)
      ctx.restore()
    }
  }, [imageData, roi, dragStart, dragCurrent, selectMode])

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
      // Render quantized 1D ink block grid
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
      // Draw cropped original pixels crisp-scaled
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

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pt = getCanvasPoint(e)
    if (!pt) return
    setDragStart(pt)
    setDragCurrent(pt)
  }

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!dragStart) return
    const pt = getCanvasPoint(e)
    if (pt) setDragCurrent(pt)
  }

  const finishDrag = () => {
    if (!dragStart || !dragCurrent) return
    const rect: Rect = {
      x: Math.round(Math.min(dragStart.x, dragCurrent.x)),
      y: Math.round(Math.min(dragStart.y, dragCurrent.y)),
      w: Math.round(Math.abs(dragCurrent.x - dragStart.x)),
      h: Math.round(Math.abs(dragCurrent.y - dragStart.y)),
    }
    setDragStart(null)
    setDragCurrent(null)
    if (rect.w >= 12 && rect.h >= 10) {
      if (selectMode === 'clear-ref') {
        onClearRefSelect(rect)
        onSelectModeChange('mosaic')
      } else {
        onRoiChange(rect)
      }
    }
  }

  return (
    <div className="flex flex-col gap-3">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-zinc-800 bg-zinc-900/70 px-3 py-2">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => onSelectModeChange('mosaic')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
              selectMode === 'mosaic'
                ? 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40'
                : 'text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200'
            }`}
          >
            <Crosshair className="h-3.5 w-3.5" />
            框选打码区
          </button>
          <button
            type="button"
            onClick={() => onSelectModeChange('clear-ref')}
            title="在同图任意未打码文字上框选，自动反推精确字号"
            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
              selectMode === 'clear-ref'
                ? 'bg-sky-500/20 text-sky-300 ring-1 ring-sky-500/40'
                : 'text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200'
            }`}
          >
            <Ruler className="h-3.5 w-3.5" />
            框选明文标定字号
          </button>
        </div>

        <div className="flex items-center gap-2">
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
            className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800 px-2.5 py-1.5 text-xs font-medium text-zinc-200 transition hover:border-zinc-600 hover:bg-zinc-700"
          >
            <Upload className="h-3.5 w-3.5" />
            上传截图 / ⌘V 粘贴
          </button>
        </div>
      </div>

      {/* Main Canvas Stage */}
      <div className="checker-bg relative overflow-hidden rounded-xl border border-zinc-800 p-3">
        {imageData ? (
          <div className="flex flex-col items-center">
            <canvas
              ref={mainCanvasRef}
              onMouseDown={handleMouseDown}
              onMouseMove={handleMouseMove}
              onMouseUp={finishDrag}
              onMouseLeave={finishDrag}
              className={`max-h-[360px] max-w-full rounded-lg border border-zinc-800 shadow-lg ${
                selectMode === 'clear-ref' ? 'cursor-cell' : 'cursor-crosshair'
              }`}
            />
            <p className="mt-2 text-[11px] text-zinc-500">
              {selectMode === 'clear-ref'
                ? '提示：在图中未打码的一行微信文字上拖框，将自动测算该截图的真实字号。'
                : '提示：在打码气泡内部拖拽框选单行马赛克文字（建议在文字上下左右各留 4~10px 气泡底色边距）。'}
            </p>
          </div>
        ) : (
          <div className="flex h-56 flex-col items-center justify-center gap-2 text-zinc-500">
            <Upload className="h-8 w-8 opacity-40" />
            <p className="text-sm">上传微信打码截图，直接按 ⌘V / Ctrl+V 粘贴，或选用下方模拟样本</p>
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
                马赛克网格标定透视
              </span>
              <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[11px] text-emerald-300">
                B={gridInfo.blockSize}px · ({gridInfo.offsetX}, {gridInfo.offsetY}) ·{' '}
                {gridInfo.cols}×{gridInfo.rows} 块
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
