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
  const cell = Math.max(4, Math.min(12, Math.floor(380 / Math.max(1, cols))))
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
        // 0 error -> deep emerald/dark; high error -> bright red/orange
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

  useEffect(() => {
    setSelectedIdx(0)
    setOpenSlot(null)
  }, [result])

  const activeCandidate: RecoveryCandidate | null =
    result?.candidates[selectedIdx] ?? result?.candidates[0] ?? null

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
      setTimeout(() => setCopiedKey(null), 1600)
    } catch {
      // ignore clipboard errors
    }
  }

  const buildAiRerankPrompt = () => {
    if (!result) return ''
    const lines = result.candidates
      .slice(0, 15)
      .map(
        (c, i) =>
          `${i + 1}. "${c.text}" (像素相似度 ${(c.similarity * 100).toFixed(1)}%, RMSE ${c.rmse.toFixed(4)})`,
      )
      .join('\n')
    return `以下是纯本地像素马赛克逆向引擎根据微信截图物理残差筛出的 Top 候选文本（已满足马赛克色块分布和宽度约束）。请结合你的聊天上下文语境，帮我判断哪一条最可能是原文：\n\n${lines}`
  }

  if (!result || !activeCandidate) {
    return (
      <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-zinc-800 bg-zinc-900/30 px-6 py-12 text-center">
        <Sparkles className="mb-2 h-6 w-6 text-zinc-600" />
        <p className="text-sm font-medium text-zinc-400">等待运行本地马赛克求解</p>
        <p className="mt-1 max-w-xs text-xs text-zinc-500">
          点击“开始本地还原”后，这里将展示像素级残差对比热力图、Top-K 候选以及可点击锁定的逐字精修槽位。
        </p>
      </div>
    )
  }

  const chars = Array.from(activeCandidate.text)
  const truthChars = groundTruthText ? Array.from(groundTruthText) : null
  const exactMatch = groundTruthText !== null && groundTruthText === activeCandidate.text
  let charMatches = 0
  if (truthChars) {
    const len = Math.min(chars.length, truthChars.length)
    for (let i = 0; i < len; i++) {
      if (chars[i] === truthChars[i]) charMatches++
    }
  }
  const pinnedCount = Object.keys(pinnedChars).length

  return (
    <div className="flex flex-col gap-3">
      {/* Winner Hero Card */}
      <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold text-emerald-300">
              最佳匹配 #{selectedIdx + 1}
            </span>
            <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[11px] text-emerald-200">
              相似度 {(activeCandidate.similarity * 100).toFixed(1)}%
            </span>
            <span className="rounded bg-zinc-800/90 px-1.5 py-0.5 font-mono text-[11px] text-zinc-300">
              RMSE {activeCandidate.rmse.toFixed(4)}
            </span>
          </div>
          <div className="flex items-center gap-1.5 text-[11px] text-zinc-400 font-mono">
            <span>{result.elapsedMs}ms</span>
            <span>·</span>
            <span>{result.statesEvaluated.toLocaleString()} 状态</span>
            <span>·</span>
            <span>
              对齐({activeCandidate.alignDx >= 0 ? `+${activeCandidate.alignDx}` : activeCandidate.alignDx},
              {activeCandidate.alignDy >= 0 ? `+${activeCandidate.alignDy}` : activeCandidate.alignDy})
            </span>
          </div>
        </div>

        {/* Interactive Clickable Character Slots (Pin & Re-solve) */}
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
                  title="点击查看该位置的视觉候选并锁定重算"
                  className={`group flex min-w-[34px] flex-col items-center rounded-lg border px-2 py-1.5 transition ${
                    isPinned
                      ? 'border-amber-400/70 bg-amber-500/15 text-amber-200'
                      : matchesTruth === true
                        ? 'border-emerald-500/50 bg-zinc-900/90 text-zinc-100 hover:border-emerald-400'
                        : matchesTruth === false
                          ? 'border-rose-500/50 bg-rose-950/30 text-rose-200 hover:border-rose-400'
                          : 'border-zinc-700 bg-zinc-900/90 text-zinc-100 hover:border-emerald-400'
                  }`}
                >
                  <span className="font-mono text-lg leading-none font-bold">{ch}</span>
                  <span className="mt-1 flex items-center gap-0.5 text-[9px] text-zinc-500">
                    {isPinned ? (
                      <Lock className="h-2.5 w-2.5 text-amber-400" />
                    ) : (
                      <span>#{idx + 1}</span>
                    )}
                  </span>
                </button>

                {openSlot === idx && (
                  <div className="absolute left-0 top-full z-30 mt-1.5 w-44 rounded-lg border border-zinc-700 bg-zinc-900 p-2 shadow-xl">
                    <div className="mb-1.5 flex items-center justify-between text-[11px] text-zinc-400">
                      <span>位置 #{idx + 1} 视觉候选</span>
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
                    <div className="flex flex-col gap-1">
                      {alts.map((alt) => (
                        <button
                          key={alt.char}
                          type="button"
                          onClick={() => {
                            onPinChar(idx, alt.char)
                            setOpenSlot(null)
                          }}
                          className="flex items-center justify-between rounded px-2 py-1 text-left text-xs hover:bg-zinc-800"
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
                    <div className="mt-1.5 border-t border-zinc-800 pt-1.5">
                      <input
                        type="text"
                        maxLength={1}
                        placeholder="手动锁定单字 + 回车"
                        className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs text-zinc-100 outline-none focus:border-emerald-500"
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' && e.currentTarget.value.trim()) {
                            onPinChar(idx, e.currentTarget.value.trim())
                            setOpenSlot(null)
                          }
                        }}
                      />
                    </div>
                  </div>
                )}
              </div>
            )
          })}
        </div>

        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-zinc-400">
          <span>点击任意字符可锁定锚点并 50ms 局部重算（人机协同消歧）</span>
          <div className="flex items-center gap-2">
            {pinnedCount > 0 && (
              <button
                type="button"
                onClick={onClearPins}
                className="text-amber-300 hover:underline"
              >
                清除 {pinnedCount} 个锁定
              </button>
            )}
            <button
              type="button"
              onClick={() => copyText(activeCandidate.text, 'winner')}
              className="inline-flex items-center gap-1 rounded bg-zinc-800 px-2 py-1 text-zinc-200 hover:bg-zinc-700"
            >
              {copiedKey === 'winner' ? (
                <Check className="h-3 w-3 text-emerald-400" />
              ) : (
                <Copy className="h-3 w-3" />
              )}
              复制原文
            </button>
          </div>
        </div>

        {/* Ground truth comparison banner for built-in simulator */}
        {groundTruthText && truthChars && (
          <div
            className={`mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-xs ${
              exactMatch
                ? 'bg-emerald-500/20 text-emerald-200'
                : 'bg-zinc-900/80 text-zinc-300'
            }`}
          >
            <span>
              模拟样本真值：<code className="font-mono font-bold">{groundTruthText}</code>
            </span>
            <span className="font-mono">
              {exactMatch
                ? '100% 精确还原'
                : `单字命中 ${charMatches}/${truthChars.length} (${Math.round((charMatches / Math.max(1, truthChars.length)) * 100)}%)`}
            </span>
          </div>
        )}
      </div>

      {/* Forensic Residual Comparison Strip */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-3">
        <div className="mb-2 flex items-center justify-between">
          <span className="text-xs font-semibold text-zinc-200">
            物理反向仿真验证（Observed vs Simulated vs Residual）
          </span>
          <span className="text-[11px] text-zinc-500">绿=残差极小 · 红=偏差明显</span>
        </div>

        <div className="grid grid-cols-1 gap-2">
          <div className="flex items-center justify-between gap-3 rounded-lg bg-zinc-950 px-3 py-2">
            <span className="w-20 shrink-0 text-[11px] text-zinc-400">原图马赛克</span>
            <canvas ref={obsCanvasRef} className="pixelated max-w-full rounded" />
          </div>
          <div className="flex items-center justify-between gap-3 rounded-lg bg-zinc-950 px-3 py-2">
            <span className="w-20 shrink-0 text-[11px] text-zinc-400">仿真重打码</span>
            <canvas ref={simCanvasRef} className="pixelated max-w-full rounded" />
          </div>
          <div className="flex items-center justify-between gap-3 rounded-lg bg-zinc-950 px-3 py-2">
            <span className="w-20 shrink-0 text-[11px] text-zinc-400">残差热力图</span>
            <canvas ref={resCanvasRef} className="pixelated max-w-full rounded" />
          </div>
        </div>
      </div>

      {/* Top-K Candidate List */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-3">
        <div className="mb-2 flex items-center justify-between gap-2">
          <span className="text-xs font-semibold text-zinc-200">
            Top-{result.candidates.length} 物理候选排名
          </span>
          <button
            type="button"
            onClick={() => copyText(buildAiRerankPrompt(), 'ai-prompt')}
            className="inline-flex items-center gap-1 rounded-md border border-zinc-700 bg-zinc-800 px-2 py-1 text-[11px] text-zinc-300 transition hover:bg-zinc-700"
          >
            {copiedKey === 'ai-prompt' ? (
              <Check className="h-3 w-3 text-emerald-400" />
            ) : (
              <Copy className="h-3 w-3" />
            )}
            复制 Top-K 给外部 AI 挑（可选）
          </button>
        </div>

        <div className="max-h-52 space-y-1 overflow-y-auto pr-1">
          {result.candidates.map((cand, i) => (
            <button
              key={`${i}-${cand.text}`}
              type="button"
              onClick={() => setSelectedIdx(i)}
              className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left transition ${
                i === selectedIdx
                  ? 'bg-emerald-500/15 ring-1 ring-emerald-500/40'
                  : 'bg-zinc-950/60 hover:bg-zinc-800/80'
              }`}
            >
              <div className="flex min-w-0 items-center gap-2">
                <span className="w-5 font-mono text-[11px] text-zinc-500">#{i + 1}</span>
                <span className="truncate font-mono text-sm font-medium text-zinc-100">
                  {cand.text}
                </span>
                {groundTruthText === cand.text && (
                  <span className="rounded bg-emerald-500/20 px-1 py-0.5 text-[10px] text-emerald-300">
                    真值
                  </span>
                )}
              </div>
              <div className="flex shrink-0 items-center gap-2 font-mono text-[11px]">
                <span className="text-emerald-300">{(cand.similarity * 100).toFixed(1)}%</span>
                <span className="text-zinc-500">RMSE {cand.rmse.toFixed(3)}</span>
              </div>
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}
