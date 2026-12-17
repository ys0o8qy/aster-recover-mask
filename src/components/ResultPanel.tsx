import React, { useEffect, useRef, useState } from 'react'
import { AlertCircle, Check, Copy, Lock, Sparkles, Unlock } from 'lucide-react'
import type { GridInfo, RecoveryCandidate, RecoveryResult } from '../engine/types'

interface ResultPanelProps {
  gridInfo: GridInfo | null
  result: RecoveryResult | null
  pinnedChars: Record<number, string>
  onPinChar: (index: number, char: string | null) => void
  onClearPins: () => void
}

/** Below this pixel correlation similarity, treat result as no reliable match */
const MIN_RELIABLE_SIMILARITY = 0.52

function drawInkGridCanvas(
  canvas: HTMLCanvasElement | null,
  grid: GridInfo,
  values: Float32Array,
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
      const a = Math.max(0, Math.min(1, values[r * cols + c]))
      const rr = Math.round(bgR + a * (fgR - bgR))
      const gg = Math.round(bgG + a * (fgG - bgG))
      const bb = Math.round(bgB + a * (fgB - bgB))
      ctx.fillStyle = `rgb(${rr}, ${gg}, ${bb})`
      ctx.fillRect(c * cell, r * cell, cell, cell)
    }
  }
}

export const ResultPanel: React.FC<ResultPanelProps> = ({
  gridInfo,
  result,
  pinnedChars,
  onPinChar,
  onClearPins,
}) => {
  const [selectedIdx, setSelectedIdx] = useState(0)
  const [openSlot, setOpenSlot] = useState<number | null>(null)
  const [copied, setCopied] = useState(false)
  const [showLowConf, setShowLowConf] = useState(false)

  const obsCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const simCanvasRef = useRef<HTMLCanvasElement | null>(null)

  const safeIdx = result && selectedIdx < result.candidates.length ? selectedIdx : 0
  const activeCandidate: RecoveryCandidate | null = result?.candidates[safeIdx] ?? null
  const isReliable = Boolean(
    activeCandidate && activeCandidate.similarity >= MIN_RELIABLE_SIMILARITY,
  )

  useEffect(() => {
    if (!gridInfo || !activeCandidate || (!isReliable && !showLowConf)) return
    drawInkGridCanvas(obsCanvasRef.current, gridInfo, gridInfo.inkGrid)
    drawInkGridCanvas(simCanvasRef.current, gridInfo, activeCandidate.simGrid)
  }, [gridInfo, activeCandidate, isReliable, showLowConf])

  const copyText = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch {
      // ignore clipboard errors
    }
  }

  if (!result) {
    return (
      <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-zinc-800 bg-zinc-900/30 px-6 py-10 text-center">
        <Sparkles className="mb-2 h-5 w-5 text-zinc-600" />
        <p className="text-sm text-zinc-400">点击上方「开始还原」尝试识别文字</p>
      </div>
    )
  }

  // No match or low-confidence result -> honestly report "no reliable match"
  if (!activeCandidate || (!isReliable && !showLowConf)) {
    return (
      <div className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-5 text-center">
        <AlertCircle className="mx-auto mb-2 h-6 w-6 text-zinc-400" />
        <p className="text-sm font-medium text-zinc-200">未匹配到可靠文字</p>
        <p className="mt-1.5 text-xs leading-relaxed text-zinc-500">
          {activeCandidate
            ? `当前马赛克过粗或字体差异过大，最高像素匹配度仅 ${(activeCandidate.similarity * 100).toFixed(0)}%，无法确认原文。`
            : '当前区域没有找到匹配的文字候选。'}
        </p>
        {activeCandidate && (
          <button
            type="button"
            onClick={() => setShowLowConf(true)}
            className="mt-3 text-xs text-zinc-400 underline underline-offset-4 hover:text-zinc-200"
          >
            仍查看低置信猜测结果
          </button>
        )}
      </div>
    )
  }

  const chars = Array.from(activeCandidate.text)
  const pinnedCount = Object.keys(pinnedChars).length

  return (
    <div className="flex flex-col gap-3">
      {/* Recovered Text Card */}
      <div
        className={`rounded-2xl border p-4 ${
          isReliable
            ? 'border-emerald-500/35 bg-emerald-950/20'
            : 'border-amber-500/35 bg-amber-950/15'
        }`}
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span
              className={`text-xs font-semibold ${
                isReliable ? 'text-emerald-300' : 'text-amber-300'
              }`}
            >
              {isReliable ? '还原结果' : '低置信猜测（仅供参考）'}
            </span>
            <span className="rounded-full bg-zinc-900/80 px-2 py-0.5 font-mono text-[11px] text-zinc-300">
              匹配度 {(activeCandidate.similarity * 100).toFixed(0)}%
            </span>
          </div>

          <button
            type="button"
            onClick={() => copyText(activeCandidate.text)}
            className="inline-flex items-center gap-1 rounded-lg bg-zinc-800 px-2.5 py-1 text-xs text-zinc-200 transition hover:bg-zinc-700"
          >
            {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
            复制
          </button>
        </div>

        {/* Clickable Character Tiles for Pin & Re-solve */}
        <div className="mt-3 flex flex-wrap items-center gap-1.5">
          {chars.map((ch, idx) => {
            const isPinned = Boolean(pinnedChars[idx])
            const alts = result.slotSuggestions[idx] ?? []
            return (
              <div key={`${idx}-${ch}`} className="relative">
                <button
                  type="button"
                  onClick={() => setOpenSlot(openSlot === idx ? null : idx)}
                  title="点击可替换或锁定该字"
                  className={`flex min-w-[36px] flex-col items-center rounded-xl border px-2.5 py-2 transition ${
                    isPinned
                      ? 'border-amber-400/70 bg-amber-500/15 text-amber-200'
                      : 'border-zinc-700/90 bg-zinc-900/90 text-zinc-50 hover:border-emerald-400'
                  }`}
                >
                  <span className="font-mono text-lg leading-none font-bold">{ch}</span>
                  {isPinned && <Lock className="mt-1 h-2.5 w-2.5 text-amber-400" />}
                </button>

                {openSlot === idx && (
                  <div className="absolute left-0 top-full z-30 mt-1.5 w-40 rounded-xl border border-zinc-700 bg-zinc-900 p-2 shadow-2xl">
                    <div className="mb-1 flex items-center justify-between text-[11px] text-zinc-400">
                      <span>第 {idx + 1} 字</span>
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
                      placeholder="输入单字回车锁定"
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
          <span>点任意字可微调锁定 · 耗时 {result.elapsedMs}ms</span>
          {pinnedCount > 0 && (
            <button type="button" onClick={onClearPins} className="text-amber-300 hover:underline">
              清除锁定
            </button>
          )}
        </div>
      </div>

      {/* Simple Observed vs Simulated Mosaic Comparison */}
      <div className="rounded-2xl border border-zinc-800 bg-zinc-900/50 p-3.5">
        <div className="mb-2 text-xs font-medium text-zinc-400">原图 vs 还原后重新打码</div>
        <div className="space-y-1.5">
          <div className="flex items-center justify-between gap-3 rounded-lg bg-zinc-950 px-3 py-2">
            <span className="w-14 shrink-0 text-[11px] text-zinc-500">原图</span>
            <canvas ref={obsCanvasRef} className="pixelated max-w-full rounded" />
          </div>
          <div className="flex items-center justify-between gap-3 rounded-lg bg-zinc-950 px-3 py-2">
            <span className="w-14 shrink-0 text-[11px] text-zinc-500">重打码</span>
            <canvas ref={simCanvasRef} className="pixelated max-w-full rounded" />
          </div>
        </div>
      </div>

      {/* Other Candidates */}
      {result.candidates.length > 1 && (
        <div className="rounded-2xl border border-zinc-800/80 bg-zinc-900/40 p-3">
          <div className="mb-2 text-xs font-medium text-zinc-400">其他候选</div>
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
                <span className="truncate font-mono text-sm text-zinc-100">{cand.text}</span>
                <span className="shrink-0 font-mono text-[11px] text-emerald-300">
                  {(cand.similarity * 100).toFixed(0)}%
                </span>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
