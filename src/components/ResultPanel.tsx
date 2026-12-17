import React, { useEffect, useRef, useState } from 'react'
import { Check, Copy, Lock, Sparkles, Unlock } from 'lucide-react'
import type { GridInfo, RecoveryCandidate, RecoveryResult } from '../engine/types'

interface ResultPanelProps {
  gridInfo: GridInfo | null
  result: RecoveryResult | null
  pinnedChars: Record<number, string>
  groundTruthText?: string | null
  onPinChar: (index: number, char: string | null) => void
  onClearPins: () => void
}

function drawInkGridCanvas(
  canvas: HTMLCanvasElement | null,
  grid: GridInfo,
  values: Float32Array,
  mode: 'observed' | 'simulated' | 'residual',
  obsGrid?: Float32Array,
) {
  if (!canvas) return
  const { cols, rows } = grid
  const cell = Math.max(4, Math.min(11, Math.floor(340 / Math.max(1, cols))))
  canvas.width = cols * cell
  canvas.height = rows * cell
  const ctx = canvas.getContext('2d')
  if (!ctx) return

  const [bgR, bgG, bgB] = grid.bgColor
  const [fgR, fgG, fgB] = grid.fgColor

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c
      if (mode === 'residual' && obsGrid) {
        const diff = Math.abs(values[idx] - obsGrid[idx])
        const norm = Math.min(1, diff * 3.5)
        const rr = Math.round(16 + norm * 235)
        const gg = Math.round(185 * (1 - norm * 0.85))
        const bb = Math.round(105 * (1 - norm))
        ctx.fillStyle = `rgb(${rr}, ${gg}, ${bb})`
      } else {
        const a = Math.max(0, Math.min(1, values[idx]))
        const rr = Math.round(bgR + a * (fgR - bgR))
        const gg = Math.round(bgG + a * (fgG - bgG))
        const bb = Math.round(bgB + a * (fgB - bgB))
        ctx.fillStyle = `rgb(${rr}, ${gg}, ${bb})`
      }
      ctx.fillRect(c * cell, r * cell, cell, cell)
    }
  }
}

export const ResultPanel: React.FC<ResultPanelProps> = ({
  gridInfo,
  result,
  pinnedChars,
  groundTruthText,
  onPinChar,
  onClearPins,
}) => {
  const [selectedIdx, setSelectedIdx] = useState(0)
  const [openSlot, setOpenSlot] = useState<number | null>(null)
  const [copiedKey, setCopiedKey] = useState<string | null>(null)

  const obsCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const simCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const resCanvasRef = useRef<HTMLCanvasElement | null>(null)

  const safeIdx = result && selectedIdx < result.candidates.length ? selectedIdx : 0
  const activeCandidate: RecoveryCandidate | null = result?.candidates[safeIdx] ?? null

  useEffect(() => {
    if (!gridInfo || !activeCandidate) return
    drawInkGridCanvas(obsCanvasRef.current, gridInfo, gridInfo.inkGrid, 'observed')
    drawInkGridCanvas(simCanvasRef.current, gridInfo, activeCandidate.simGrid, 'simulated')
    drawInkGridCanvas(
      resCanvasRef.current,
      gridInfo,
      activeCandidate.simGrid,
      'residual',
      gridInfo.inkGrid,
    )
  }, [gridInfo, activeCandidate])

  const copyText = async (text: string, key: string) => {
    try {
      await navigator.clipboard.writeText(text)
      setCopiedKey(key)
      setTimeout(() => setCopiedKey(null), 1500)
    } catch {
      // ignore clipboard errors
    }
  }

  if (!result || !activeCandidate) {
    return (
      <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-zinc-800 bg-zinc-900/30 px-6 py-10 text-center">
        <Sparkles className="mb-2 h-5 w-5 text-zinc-600" />
        <p className="text-sm font-medium text-zinc-400">点击上方「开始还原」查看结果</p>
        <p className="mt-1 text-xs text-zinc-500">
          还原后会展示“原图 vs 仿真重打码”对比图，并支持点击单个字符微调
        </p>
      </div>
    )
  }

  const chars = Array.from(activeCandidate.text)
  const truthChars = groundTruthText ? Array.from(groundTruthText) : null
  const exactMatch = groundTruthText !== null && groundTruthText === activeCandidate.text
  const pinnedCount = Object.keys(pinnedChars).length

  return (
    <div className="flex flex-col gap-3">
      {/* Main Recovered Text Card */}
      <div className="rounded-2xl border border-emerald-500/35 bg-emerald-950/20 p-4">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold text-emerald-300">还原结果</span>
            <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 font-mono text-[11px] text-emerald-200">
              像素匹配 {(activeCandidate.similarity * 100).toFixed(1)}%
            </span>
          </div>
          <div className="flex items-center gap-2">
            <span className="font-mono text-[11px] text-zinc-500">{result.elapsedMs}ms</span>
            <button
              type="button"
              onClick={() => copyText(activeCandidate.text, 'winner')}
              className="inline-flex items-center gap-1 rounded-lg bg-zinc-800 px-2.5 py-1 text-xs text-zinc-200 transition hover:bg-zinc-700"
            >
              {copiedKey === 'winner' ? (
                <Check className="h-3.5 w-3.5 text-emerald-400" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
              复制
            </button>
          </div>
        </div>

        {/* Clickable Character Tiles */}
        <div className="mt-3 flex flex-wrap items-center gap-1.5">
          {chars.map((ch, idx) => {
            const isPinned = Boolean(pinnedChars[idx])
            const alts = result.slotSuggestions[idx] ?? []
            const matchesTruth = truthChars ? truthChars[idx] === ch : null
            return (
              <div key={`${idx}-${ch}`} className="relative">
                <button
                  type="button"
                  onClick={() => setOpenSlot(openSlot === idx ? null : idx)}
                  title="点击替换或锁定该字"
                  className={`flex min-w-[36px] flex-col items-center rounded-xl border px-2.5 py-2 transition ${
                    isPinned
                      ? 'border-amber-400/70 bg-amber-500/15 text-amber-200'
                      : matchesTruth === false
                        ? 'border-rose-500/50 bg-rose-950/30 text-rose-200 hover:border-rose-400'
                        : 'border-zinc-700/90 bg-zinc-900/90 text-zinc-50 hover:border-emerald-400'
                  }`}
                >
                  <span className="font-mono text-lg leading-none font-bold">{ch}</span>
                  {isPinned && <Lock className="mt-1 h-2.5 w-2.5 text-amber-400" />}
                </button>

                {openSlot === idx && (
                  <div className="absolute left-0 top-full z-30 mt-1.5 w-44 rounded-xl border border-zinc-700 bg-zinc-900 p-2 shadow-2xl">
                    <div className="mb-1.5 flex items-center justify-between text-[11px] text-zinc-400">
                      <span>第 {idx + 1} 字候选</span>
                      {isPinned && (
                        <button
                          type="button"
                          onClick={() => {
                            onPinChar(idx, null)
                            setOpenSlot(null)
                          }}
                          className="inline-flex items-center gap-0.5 text-amber-300 hover:underline"
                        >
                          <Unlock className="h-3 w-3" /> 解锁
                        </button>
                      )}
                    </div>
                    <div className="flex flex-col gap-0.5">
                      {alts.slice(0, 5).map((alt) => (
                        <button
                          key={alt.char}
                          type="button"
                          onClick={() => {
                            onPinChar(idx, alt.char)
                            setOpenSlot(null)
                          }}
                          className="flex items-center justify-between rounded-lg px-2 py-1 text-left hover:bg-zinc-800"
                        >
                          <span className="font-mono text-sm font-semibold text-zinc-100">
                            {alt.char}
                          </span>
                          <span className="font-mono text-[11px] text-emerald-300">
                            {(alt.prob * 100).toFixed(0)}%
                          </span>
                        </button>
                      ))}
                    </div>
                    <input
                      type="text"
                      maxLength={1}
                      placeholder="或输入单字 + 回车锁定"
                      className="mt-1.5 w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs text-zinc-100 outline-none focus:border-emerald-500"
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' && e.currentTarget.value.trim()) {
                          onPinChar(idx, e.currentTarget.value.trim())
                          setOpenSlot(null)
                        }
                      }}
                    />
                  </div>
                )}
              </div>
            )
          })}
        </div>

        <div className="mt-2.5 flex items-center justify-between text-[11px] text-zinc-500">
          <span>点任意字符可切换候选或锁定重算</span>
          {pinnedCount > 0 && (
            <button
              type="button"
              onClick={onClearPins}
              className="text-amber-300 hover:underline"
            >
              清除 {pinnedCount} 个锁定
            </button>
          )}
        </div>

        {groundTruthText && (
          <div
            className={`mt-2.5 flex items-center justify-between rounded-lg px-3 py-1.5 text-xs ${
              exactMatch
                ? 'bg-emerald-500/20 text-emerald-200'
                : 'bg-zinc-900/80 text-zinc-300'
            }`}
          >
            <span>
              示例真值：<code className="font-mono font-bold">{groundTruthText}</code>
            </span>
            <span className="font-medium">{exactMatch ? '100% 命中' : '部分匹配'}</span>
          </div>
        )}
      </div>

      {/* Clean Visual Verification Strip */}
      <div className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-3.5">
        <div className="mb-2 flex items-center justify-between">
          <span className="text-xs font-medium text-zinc-300">像素还原效果对比</span>
          <span className="text-[11px] text-zinc-500">越接近原图马赛克越可信</span>
        </div>

        <div className="space-y-1.5">
          <div className="flex items-center justify-between gap-3 rounded-lg bg-zinc-950 px-3 py-2">
            <span className="w-16 shrink-0 text-[11px] text-zinc-400">原图打码</span>
            <canvas ref={obsCanvasRef} className="pixelated max-w-full rounded" />
          </div>
          <div className="flex items-center justify-between gap-3 rounded-lg bg-zinc-950 px-3 py-2">
            <span className="w-16 shrink-0 text-[11px] text-zinc-400">仿真重打</span>
            <canvas ref={simCanvasRef} className="pixelated max-w-full rounded" />
          </div>
          <div className="flex items-center justify-between gap-3 rounded-lg bg-zinc-950 px-3 py-2">
            <span className="w-16 shrink-0 text-[11px] text-zinc-400">误差热图</span>
            <canvas ref={resCanvasRef} className="pixelated max-w-full rounded" />
          </div>
        </div>
      </div>

      {/* Compact Top-5 Candidates */}
      {result.candidates.length > 1 && (
        <div className="rounded-2xl border border-zinc-800/80 bg-zinc-900/40 p-3">
          <div className="mb-2 text-xs font-medium text-zinc-400">其他高匹配候选</div>
          <div className="space-y-1">
            {result.candidates.slice(0, 5).map((cand, i) => (
              <button
                key={`${i}-${cand.text}`}
                type="button"
                onClick={() => {
                  setSelectedIdx(i)
                  setOpenSlot(null)
                }}
                className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left transition ${
                  i === safeIdx
                    ? 'bg-emerald-500/15 ring-1 ring-emerald-500/40'
                    : 'bg-zinc-950/60 hover:bg-zinc-800/80'
                }`}
              >
                <span className="truncate font-mono text-sm text-zinc-100">
                  <span className="mr-2 text-[11px] text-zinc-500">#{i + 1}</span>
                  {cand.text}
                </span>
                <span className="shrink-0 font-mono text-[11px] text-emerald-300">
                  {(cand.similarity * 100).toFixed(1)}%
                </span>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
