import {
  defaultLanguageModel,
  getCharsetForMode,
  parseTemplateSlots,
  type TemplateSlot,
} from './charsetAndLm'
import {
  buildGlyphAtlas,
  renderFullStringToGrid,
  type GlyphAtlas,
  type TextRasterizer,
} from './glyphAtlas'
import {
  packAtlasForGpu,
  pruneTopKCharsCpu,
  type PackedPhaseAtlas,
} from './webgpuPruner'
import type { WordLexiconLm } from './wordLexicon'
import type {
  CharSlotCandidate,
  GridInfo,
  RecoveryCandidate,
  RecoveryResult,
  SolverConfig,
  TextCalibration,
} from './types'

const BUF_COLS = 10

interface BeamState {
  text: string
  lastChar: string | null
  x: number
  /** Columns strictly < settledCol have been permanently scored into settledDeltaE */
  settledCol: number
  /** Column-major accumulated ink for columns [settledCol, settledCol + BUF_COLS - 1] */
  buf: Float32Array
  /**
   * Error delta relative to all-zero background on columns < settledCol:
   * sum_{c < settledCol, r} [ (sim - obs)^2 - obs^2 ]
   * Lower (more negative) is better!
   */
  settledDeltaE: number
  /** Admissible lower bound from overshoot on unsettled columns in buf */
  overshootE: number
  /** Accumulated language model log score */
  lmScore: number
  /** Combined priority score (higher is better) */
  score: number
}

/**
 * Convert row-major inkGrid[r * cols + c] to column-major obsCol[c * rows + r]
 * and compute baseline all-zero energy E0 = sum(obs^2).
 */
function prepareObservedColumnMajor(grid: GridInfo): {
  obsCol: Float32Array
  e0: number
  colEnergy: Float32Array
} {
  const { rows, cols, inkGrid } = grid
  const obsCol = new Float32Array(cols * rows)
  const colEnergy = new Float32Array(cols)
  let e0 = 0

  for (let c = 0; c < cols; c++) {
    let ce = 0
    for (let r = 0; r < rows; r++) {
      const v = inkGrid[r * cols + c]
      obsCol[c * rows + r] = v
      ce += v * v
    }
    colEnergy[c] = ce
    e0 += ce
  }

  return { obsCol, e0, colEnergy }
}

/**
 * Compute final exact grid SSE for a beam state (closing all remaining unsettled columns).
 */
function finalizeStateError(
  state: BeamState,
  obsCol: Float32Array,
  rows: number,
  cols: number,
  e0: number,
): number {
  let deltaE = state.settledDeltaE
  const maxLocal = Math.min(BUF_COLS, cols - state.settledCol)
  for (let lc = 0; lc < maxLocal; lc++) {
    const gc = state.settledCol + lc
    if (gc < 0) continue
    const obsBase = gc * rows
    const bufBase = lc * rows
    for (let r = 0; r < rows; r++) {
      const sim = state.buf[bufBase + r]
      if (sim !== 0) {
        const clamped = sim > 1 ? 1 : sim
        const obs = obsCol[obsBase + r]
        deltaE += (clamped - obs) * (clamped - obs) - obs * obs
      }
    }
  }
  return Math.max(0, e0 + deltaE)
}

/**
 * Compute exact metrics (RMSE & normalized cosine/correlation similarity) between
 * observed inkGrid and simulated simGrid.
 */
export function compareGrids(
  obsGrid: Float32Array,
  simGrid: Float32Array,
): { sse: number; rmse: number; similarity: number } {
  const n = obsGrid.length
  let sse = 0
  let dot = 0
  let normObs = 0
  let normSim = 0
  let active = 0

  for (let i = 0; i < n; i++) {
    const o = obsGrid[i]
    const s = simGrid[i]
    const d = s - o
    sse += d * d
    dot += o * s
    normObs += o * o
    normSim += s * s
    if (o > 0.02 || s > 0.02) active++
  }

  const rmse = Math.sqrt(sse / Math.max(1, active))
  const denom = Math.sqrt(normObs * normSim)
  const cos = denom > 1e-8 ? dot / denom : 0
  // Combine cosine similarity with energy-ratio penalty so scaling mismatch is penalized
  const ratio =
    normObs > 1e-8 && normSim > 1e-8
      ? Math.min(normObs, normSim) / Math.max(normObs, normSim)
      : 0
  const similarity = Math.max(0, Math.min(1, cos * Math.sqrt(ratio)))

  return { sse, rmse, similarity }
}

/**
 * Core linear-additivity step: evaluate extending `state` by character `ch`
 * using a reusable scratch buffer to avoid GC overhead on rejected candidates.
 */
function evaluateExtension(
  state: BeamState,
  ch: string,
  atlas: GlyphAtlas,
  obsCol: Float32Array,
  rows: number,
  cols: number,
  offsetX: number,
  lmWeight: number,
  scratchBuf: Float32Array,
  wordLm?: WordLexiconLm | null,
): {
  nextX: number
  newSettledCol: number
  newSettledDeltaE: number
  overshootE: number
  lmScore: number
  score: number
  shift: number
} | null {
  const entry = atlas.entries.get(ch)
  if (!entry) return null

  const B = atlas.blockSize
  const relX = state.x - offsetX
  const colFloat = relX / B
  const colOfX = Math.floor(colFloat)
  const frac = colFloat - colOfX
  const phase = Math.min(atlas.phaseBins - 1, Math.max(0, Math.round(frac * atlas.phaseBins) % atlas.phaseBins))
  const tpl = entry.phases[phase]

  // Copy state.buf into scratchBuf
  scratchBuf.set(state.buf)

  let outOfBoundsPenalty = 0

  // Add glyph block contribution onto scratchBuf
  for (let tc = 0; tc < tpl.numCols; tc++) {
    const gc = colOfX + tpl.dcStart + tc
    const lc = gc - state.settledCol
    const tplBase = tc * rows
    if (lc < 0 || lc >= BUF_COLS) {
      // Ink fell outside tracked window -> penalize
      for (let r = 0; r < rows; r++) {
        const v = tpl.blocks[tplBase + r]
        outOfBoundsPenalty += v * v
      }
      continue
    }
    const bufBase = lc * rows
    for (let r = 0; r < rows; r++) {
      scratchBuf[bufBase + r] += tpl.blocks[tplBase + r]
    }
  }

  const nextX = state.x + entry.advance
  // Any column strictly before floor((nextX - offsetX)/B) - 1 can no longer be touched by future glyphs
  const rawSettled = Math.floor((nextX - offsetX) / B) - 1
  const newSettledCol = Math.max(state.settledCol, Math.min(cols, rawSettled))
  const shift = newSettledCol - state.settledCol

  let newSettledDeltaE = state.settledDeltaE + outOfBoundsPenalty

  // Settle columns [state.settledCol, newSettledCol - 1]
  for (let lc = 0; lc < shift && lc < BUF_COLS; lc++) {
    const gc = state.settledCol + lc
    if (gc < 0 || gc >= cols) continue
    const obsBase = gc * rows
    const bufBase = lc * rows
    for (let r = 0; r < rows; r++) {
      const sim = scratchBuf[bufBase + r]
      const clamped = sim > 1 ? 1 : sim
      const obs = obsCol[obsBase + r]
      newSettledDeltaE += (clamped - obs) * (clamped - obs) - obs * obs
    }
  }

  // Compute admissible lower-bound overshoot + partial match hint on remaining unsettled columns
  let overshootE = 0
  let partialDeltaE = 0
  for (let lc = shift; lc < BUF_COLS; lc++) {
    const gc = state.settledCol + lc
    if (gc < 0 || gc >= cols) continue
    const obsBase = gc * rows
    const bufBase = lc * rows
    for (let r = 0; r < rows; r++) {
      const sim = scratchBuf[bufBase + r]
      if (sim > 0) {
        const clamped = sim > 1 ? 1 : sim
        const obs = obsCol[obsBase + r]
        if (clamped > obs) {
          const diff = clamped - obs
          overshootE += diff * diff
        }
        // Also measure partial progress so narrow glyphs get immediate visual signal
        partialDeltaE += (clamped - obs) * (clamped - obs) - obs * obs
      }
    }
  }

  const lmInc =
    lmWeight > 0
      ? wordLm
        ? wordLm.scoreStep(state.text.slice(-3), ch)
        : defaultLanguageModel.scoreTransition(state.lastChar, ch)
      : 0
  const lmScore = state.lmScore + lmInc

  // Higher score is better: minimize settledDeltaE + partial guidance + overshoot penalty
  const visualCost = newSettledDeltaE + 0.72 * partialDeltaE + 0.6 * overshootE
  const score = -visualCost + lmWeight * 0.06 * lmScore

  return {
    nextX,
    newSettledCol,
    newSettledDeltaE,
    overshootE,
    lmScore,
    score,
    shift,
  }
}

function materializeNextState(
  prev: BeamState,
  ch: string,
  ev: NonNullable<ReturnType<typeof evaluateExtension>>,
  scratchBuf: Float32Array,
  rows: number,
): BeamState {
  const nextBuf = new Float32Array(BUF_COLS * rows)
  const keepCols = BUF_COLS - ev.shift
  if (keepCols > 0) {
    nextBuf.set(scratchBuf.subarray(ev.shift * rows, (ev.shift + keepCols) * rows), 0)
  }
  return {
    text: prev.text + ch,
    lastChar: ch,
    x: ev.nextX,
    settledCol: ev.newSettledCol,
    buf: nextBuf,
    settledDeltaE: ev.newSettledDeltaE,
    overshootE: ev.overshootE,
    lmScore: ev.lmScore,
    score: ev.score,
  }
}

/**
 * Run fixed-slot Template Beam Search (e.g. `合同金额是####万`, `138########`, `wx_??????`).
 */
function runTemplateBeamSearch(
  slots: TemplateSlot[],
  atlas: GlyphAtlas,
  grid: GridInfo,
  startX: number,
  beamWidth: number,
  lmWeight: number,
  wordLm?: WordLexiconLm | null,
): { results: Array<{ text: string; sse: number; lmScore: number; x: number }>; evaluated: number } {
  const { obsCol, e0 } = prepareObservedColumnMajor(grid)
  const { rows, cols, offsetX, blockSize: B } = grid
  const scratchBuf = new Float32Array(BUF_COLS * rows)

  const initCol = Math.max(0, Math.floor((startX - offsetX) / B) - 1)
  let beam: BeamState[] = [
    {
      text: '',
      lastChar: null,
      x: startX,
      settledCol: initCol,
      buf: new Float32Array(BUF_COLS * rows),
      settledDeltaE: 0,
      overshootE: 0,
      lmScore: 0,
      score: 0,
    },
  ]

  let evaluated = 0

  for (let step = 0; step < slots.length; step++) {
    const slot = slots[step]
    const nextCandidates: BeamState[] = []

    for (const st of beam) {
      for (const ch of slot.candidates) {
        evaluated++
        const ev = evaluateExtension(
          st,
          ch,
          atlas,
          obsCol,
          rows,
          cols,
          offsetX,
          lmWeight,
          scratchBuf,
          wordLm,
        )
        if (!ev) continue
        nextCandidates.push(materializeNextState(st, ch, ev, scratchBuf, rows))
      }
    }

    if (nextCandidates.length === 0) break
    nextCandidates.sort((a, b) => b.score - a.score)
    beam = nextCandidates.slice(0, beamWidth)
  }

  const results = beam.map((st) => ({
    text: st.text,
    sse: finalizeStateError(st, obsCol, rows, cols, e0),
    lmScore: st.lmScore,
    x: st.x,
  }))
  results.sort((a, b) => (a.sse - lmWeight * 0.05 * a.lmScore) - (b.sse - lmWeight * 0.05 * b.lmScore))

  return { results, evaluated }
}

/**
 * Run variable-length Pixel-Synchronized Beam Search (for open digits, alphanumeric, or Chinese sentences).
 * Buckets beam states by horizontal X coordinate to completely eliminate short-vs-long length bias.
 */
function runVariableLengthBeamSearch(
  charset: string[],
  pinnedChars: Record<number, string>,
  atlas: GlyphAtlas,
  grid: GridInfo,
  startX: number,
  targetEndX: number,
  beamWidth: number,
  lmWeight: number,
  packedForPruning?: PackedPhaseAtlas | null,
  wordLm?: WordLexiconLm | null,
): { results: Array<{ text: string; sse: number; lmScore: number; x: number }>; evaluated: number } {
  const { obsCol, e0 } = prepareObservedColumnMajor(grid)
  const { rows, cols, offsetX, blockSize: B } = grid
  const scratchBuf = new Float32Array(BUF_COLS * rows)

  // When searching large Chinese dictionaries (e.g. 3,755 chars), pre-prune per (col, phase)
  // to the Top-90 physically plausible chars in < 1ms -> 40x speedup!
  const usePrePrune = charset.length > 400
  const packed = usePrePrune ? (packedForPruning ?? packAtlasForGpu(atlas, charset)) : null
  const pruneCache = new Map<string, string[]>()
  const getPrunedCharset = (x: number): string[] => {
    if (!packed) return charset
    const relX = x - offsetX
    const colFloat = relX / B
    const colOfX = Math.floor(colFloat)
    const frac = colFloat - colOfX
    const phase = Math.min(
      atlas.phaseBins - 1,
      Math.max(0, Math.round(frac * atlas.phaseBins) % atlas.phaseBins),
    )
    const key = `${colOfX}:${phase}`
    let list = pruneCache.get(key)
    if (!list) {
      list = pruneTopKCharsCpu(packed, obsCol, null, cols, colOfX, phase, 90).map((r) => r.char)
      pruneCache.set(key, list)
    }
    return list
  }

  const bucketStep = Math.max(4, Math.round(B * 0.75))
  const maxX = Math.min(offsetX + cols * B + B, targetEndX + B * 1.25)
  const minEndX = Math.max(startX + 4, targetEndX - B * 1.4)
  const numBuckets = Math.max(4, Math.ceil((maxX - startX) / bucketStep) + 2)

  const buckets: BeamState[][] = Array.from({ length: numBuckets }, () => [])
  const initCol = Math.max(0, Math.floor((startX - offsetX) / B) - 1)
  buckets[0].push({
    text: '',
    lastChar: null,
    x: startX,
    settledCol: initCol,
    buf: new Float32Array(BUF_COLS * rows),
    settledDeltaE: 0,
    overshootE: 0,
    lmScore: 0,
    score: 0,
  })

  const finished = new Map<string, { text: string; sse: number; lmScore: number; x: number }>()
  let evaluated = 0

  for (let bIdx = 0; bIdx < numBuckets; bIdx++) {
    const bucket = buckets[bIdx]
    if (bucket.length === 0) continue

    bucket.sort((a, b) => b.score - a.score)
    const active = bucket.slice(0, beamWidth)
    // Free processed bucket memory
    buckets[bIdx] = []

    for (const st of active) {
      const charIdx = Array.from(st.text).length
      const pinned = pinnedChars[charIdx]
      const allowed = pinned ? [Array.from(pinned)[0]] : getPrunedCharset(st.x)

      for (const ch of allowed) {
        evaluated++
        const ev = evaluateExtension(
          st,
          ch,
          atlas,
          obsCol,
          rows,
          cols,
          offsetX,
          lmWeight,
          scratchBuf,
          wordLm,
        )
        if (!ev) continue
        if (ev.nextX > maxX) continue

        const nextState = materializeNextState(st, ch, ev, scratchBuf, rows)

        // Check if this state reaches the target right ink boundary
        if (nextState.x >= minEndX) {
          const sse = finalizeStateError(nextState, obsCol, rows, cols, e0)
          const prev = finished.get(nextState.text)
          if (!prev || sse < prev.sse) {
            finished.set(nextState.text, {
              text: nextState.text,
              sse,
              lmScore: nextState.lmScore,
              x: nextState.x,
            })
          }
        }

        const nextBucket = Math.floor((nextState.x - startX) / bucketStep)
        if (nextBucket > bIdx && nextBucket < numBuckets) {
          buckets[nextBucket].push(nextState)
        }
      }
    }
  }

  const results = Array.from(finished.values())
  results.sort(
    (a, b) =>
      a.sse - lmWeight * 0.055 * a.lmScore - (b.sse - lmWeight * 0.055 * b.lmScore),
  )
  return { results: results.slice(0, Math.max(beamWidth, 30)), evaluated }
}

/**
 * Generate per-position Top-5 alternative character suggestions around the best candidate
 * so the user can click any character slot to pin & re-solve in 50ms.
 */
function buildSlotSuggestions(
  bestText: string,
  beamTexts: string[],
  mode: SolverConfig['mode'],
  slots: TemplateSlot[] | null,
  charset: string[],
  rasterizer: TextRasterizer,
  grid: GridInfo,
  cal: TextCalibration,
  bestDx: number,
  bestDy: number,
): CharSlotCandidate[][] {
  const chars = Array.from(bestText)
  if (chars.length === 0) return []

  const suggestions: CharSlotCandidate[][] = []
  const maxProbePerSlot = mode === 'chinese' ? 40 : 64

  for (let i = 0; i < chars.length; i++) {
    const slotCandidates = slots?.[i]?.candidates ?? charset
    if (slots?.[i]?.isFixed) {
      suggestions.push([{ char: chars[i], score: 1, prob: 1 }])
      continue
    }

    const probeSet = new Set<string>([chars[i]])
    // Prioritize actual runner-up characters surfaced by Beam Search at this position
    for (const bt of beamTexts) {
      const bChars = Array.from(bt)
      if (bChars.length === chars.length && bChars[i]) {
        probeSet.add(bChars[i])
      }
      if (probeSet.size >= maxProbePerSlot) break
    }
    for (const c of slotCandidates) {
      if (probeSet.size >= maxProbePerSlot) break
      probeSet.add(c)
    }

    const scored: Array<{ char: string; sse: number; sim: number }> = []
    for (const alt of probeSet) {
      const trial = chars.slice(0, i).join('') + alt + chars.slice(i + 1).join('')
      const { simGrid } = renderFullStringToGrid(rasterizer, trial, grid, cal, bestDx, bestDy)
      const { sse, similarity } = compareGrids(grid.inkGrid, simGrid)
      scored.push({ char: alt, sse, sim: similarity })
    }

    scored.sort((a, b) => a.sse - b.sse)
    const top = scored.slice(0, 6)
    const minSse = top[0]?.sse ?? 0
    const temp = 0.08
    const exps = top.map((t) => Math.exp(-(t.sse - minSse) / temp))
    const sumExp = exps.reduce((a, b) => a + b, 0) || 1

    suggestions.push(
      top.map((t, idx) => ({
        char: t.char,
        score: t.sim,
        prob: exps[idx] / sumExp,
      })),
    )
  }

  return suggestions
}

/**
 * Main entry point: run full mosaic recovery pipeline with optional (dx, dy) alignment sweep,
 * linear-additivity Beam Search, exact full-string verification, and per-slot suggestions.
 */
export function solveMosaic(
  rasterizer: TextRasterizer,
  grid: GridInfo,
  calibration: TextCalibration,
  config: SolverConfig,
  onProgress?: (pct: number, message: string) => void,
  wordLm?: WordLexiconLm | null,
): RecoveryResult {
  const t0 = performance.now()
  let totalEvaluated = 0

  const baseCharset = getCharsetForMode(
    config.mode,
    config.customCharset,
    config.chineseDictSize ?? 'fast-650',
  )
  const useTemplate = config.mode === 'template' && config.template.trim().length > 0
  const slots = useTemplate
    ? parseTemplateSlots(config.template, baseCharset, config.pinnedChars)
    : null

  // Collect all unique characters needed for atlas precomputation
  const neededChars = new Set<string>()
  if (slots) {
    for (const s of slots) {
      for (const c of s.candidates) neededChars.add(c)
    }
  } else {
    for (const c of baseCharset) neededChars.add(c)
    for (const c of Object.values(config.pinnedChars)) {
      if (c) neededChars.add(Array.from(c)[0])
    }
  }
  const uniqueChars = Array.from(neededChars)
  const lmWeight = config.mode === 'chinese' ? config.lmWeight : 0

  const targetEndX =
    calibration.targetEndX > calibration.textX + 4
      ? calibration.targetEndX
      : grid.inkBounds.x + grid.inkBounds.w

  // Determine alignment search grid covering ±ceil(B/2) quantization uncertainty
  const alignOffsets: Array<{ dx: number; dy: number }> = [{ dx: 0, dy: 0 }]
  if (config.autoAlign) {
    alignOffsets.length = 0
    const maxDx = Math.min(5, Math.ceil(grid.blockSize / 2))
    const maxDy = Math.min(5, Math.ceil(grid.blockSize / 2))
    const step = grid.blockSize >= 8 ? 2 : 1
    for (let dy = -maxDy; dy <= maxDy; dy += step) {
      for (let dx = -maxDx; dx <= maxDx; dx += step) {
        alignOffsets.push({ dx, dy })
      }
    }
  }

  onProgress?.(10, `正在预渲染 ${uniqueChars.length} 个候选字形模板...`)

  // Cache atlases by (dy, tapU, tapV)
  const atlasCache = new Map<string, GlyphAtlas>()
  const getAtlas = (dy: number, tapU = grid.sampleTapU, tapV = grid.sampleTapV) => {
    const key = `${dy}:${tapU}:${tapV}`
    let a = atlasCache.get(key)
    if (!a) {
      const g =
        tapU === grid.sampleTapU && tapV === grid.sampleTapV
          ? grid
          : { ...grid, sampleTapU: tapU, sampleTapV: tapV }
      a = buildGlyphAtlas(rasterizer, uniqueChars, g, calibration, dy)
      atlasCache.set(key, a)
    }
    return a
  }

  // Stage 1: Coarse alignment & point-tap search (if autoAlign enabled)
  let bestAlign = { dx: 0, dy: 0, tapU: grid.sampleTapU, tapV: grid.sampleTapV }
  if (config.autoAlign && alignOffsets.length > 1) {
    let bestCoarseScore = Infinity
    const coarseBeam = Math.max(12, Math.min(28, Math.floor(config.beamWidth / 2)))
    // For WeChat point-sampled mosaics, test 3 common sub-block tap coordinates (0.3, 0.5, 0.7)
    const tapPairs: Array<[number, number]> =
      grid.samplingMode === 'point'
        ? [
            [0.5, 0.5],
            [0.3, 0.3],
            [0.7, 0.7],
          ]
        : [[grid.sampleTapU, grid.sampleTapV]]

    let iter = 0
    const totalCoarse = tapPairs.length * alignOffsets.length
    for (const [tapU, tapV] of tapPairs) {
      for (let i = 0; i < alignOffsets.length; i++) {
        iter++
        const { dx, dy } = alignOffsets[i]
        const atlas = getAtlas(dy, tapU, tapV)
        const res = slots
          ? runTemplateBeamSearch(slots, atlas, grid, calibration.textX + dx, coarseBeam, lmWeight, wordLm)
          : runVariableLengthBeamSearch(
              baseCharset,
              config.pinnedChars,
              atlas,
              grid,
              calibration.textX + dx,
              targetEndX + dx,
              coarseBeam,
              lmWeight,
              null,
              wordLm,
            )
        totalEvaluated += res.evaluated

        const top = res.results[0]
        if (top && top.sse < bestCoarseScore) {
          bestCoarseScore = top.sse
          bestAlign = { dx, dy, tapU, tapV }
        }
        if (iter % 5 === 0) {
          onProgress?.(
            15 + Math.round((iter / totalCoarse) * 35),
            `自动对齐相位与采样点 (${iter}/${totalCoarse})...`,
          )
        }
      }
    }
  }

  const effectiveGrid: GridInfo =
    bestAlign.tapU === grid.sampleTapU && bestAlign.tapV === grid.sampleTapV
      ? grid
      : { ...grid, sampleTapU: bestAlign.tapU, sampleTapV: bestAlign.tapV }

  // Stage 2: Fine search around bestAlign (1px refinement when autoAlign is on)
  const fineOffsets = config.autoAlign
    ? [
        bestAlign,
        { ...bestAlign, dx: bestAlign.dx - 1 },
        { ...bestAlign, dx: bestAlign.dx + 1 },
        { ...bestAlign, dy: bestAlign.dy - 1 },
        { ...bestAlign, dy: bestAlign.dy + 1 },
      ]
    : [{ dx: 0, dy: 0, tapU: grid.sampleTapU, tapV: grid.sampleTapV }]

  onProgress?.(55, '正在执行词级格点 Beam Search 求解...')

  const rawPool = new Map<
    string,
    { text: string; approxSse: number; lmScore: number; dx: number; dy: number }
  >()

  for (let i = 0; i < fineOffsets.length; i++) {
    const { dx, dy, tapU, tapV } = fineOffsets[i]
    const atlas = getAtlas(dy, tapU, tapV)
    const res = slots
      ? runTemplateBeamSearch(slots, atlas, effectiveGrid, calibration.textX + dx, config.beamWidth, lmWeight, wordLm)
      : runVariableLengthBeamSearch(
          baseCharset,
          config.pinnedChars,
          atlas,
          effectiveGrid,
          calibration.textX + dx,
          targetEndX + dx,
          config.beamWidth,
          lmWeight,
          null,
          wordLm,
        )
    totalEvaluated += res.evaluated

    for (const item of res.results.slice(0, Math.max(config.topK * 2, 20))) {
      const existing = rawPool.get(item.text)
      if (!existing || item.sse < existing.approxSse) {
        rawPool.set(item.text, {
          text: item.text,
          approxSse: item.sse,
          lmScore: item.lmScore,
          dx,
          dy,
        })
      }
    }
    onProgress?.(60 + Math.round(((i + 1) / fineOffsets.length) * 25), '正在精排高置信候选...')
  }

  // Stage 3: Exact full-string re-render verification (zero approximation error!)
  onProgress?.(88, '正在进行整句物理重渲染验证...')
  const poolList = Array.from(rawPool.values())
    .sort(
      (a, b) =>
        a.approxSse - lmWeight * 0.05 * a.lmScore - (b.approxSse - lmWeight * 0.05 * b.lmScore),
    )
    .slice(0, Math.max(config.topK * 3, 24))

  const verified: RecoveryCandidate[] = poolList.map((item) => {
    const { simGrid, renderedWidth, charSpans } = renderFullStringToGrid(
      rasterizer,
      item.text,
      effectiveGrid,
      calibration,
      item.dx,
      item.dy,
    )
    const { sse, rmse, similarity } = compareGrids(effectiveGrid.inkGrid, simGrid)
    const lmScore =
      lmWeight > 0
        ? wordLm
          ? wordLm.scoreSequence(item.text)
          : defaultLanguageModel.scoreSequence(item.text)
        : 0
    const totalScore = -sse + lmWeight * 0.045 * lmScore

    return {
      text: item.text,
      rmse,
      similarity,
      lmScore,
      totalScore,
      renderedWidth,
      alignDx: item.dx,
      alignDy: item.dy,
      simGrid,
      charSpans,
    }
  })

  verified.sort((a, b) => b.totalScore - a.totalScore)
  const topCandidates = verified.slice(0, config.topK)
  const winner = topCandidates[0]

  const slotSuggestions = winner
    ? buildSlotSuggestions(
        winner.text,
        verified.map((v) => v.text),
        config.mode,
        slots,
        baseCharset,
        rasterizer,
        effectiveGrid,
        calibration,
        winner.alignDx,
        winner.alignDy,
      )
    : []

  onProgress?.(100, '求解完成')

  return {
    candidates: topCandidates,
    slotSuggestions,
    elapsedMs: Math.round(performance.now() - t0),
    statesEvaluated: totalEvaluated,
    bestAlignDx: winner?.alignDx ?? bestAlign.dx,
    bestAlignDy: winner?.alignDy ?? bestAlign.dy,
    usedFontSize: calibration.fontSize,
  }
}
