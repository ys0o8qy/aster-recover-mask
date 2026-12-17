import { BakedPingFangRasterizer, parseBakedPingFang } from './bakedPingFang'
import { CanvasTextRasterizer, type TextRasterizer } from './glyphAtlas'
import { solveMosaic } from './solver'
import type { GridInfo, RecoveryResult, SolverConfig, TextCalibration } from './types'
import { parseWordLexicon, type WordLexiconLm } from './wordLexicon'

export interface WorkerSolveRequest {
  type: 'solve'
  runId: number
  assetBaseUrl: string
  grid: GridInfo
  calibration: TextCalibration
  config: SolverConfig
}

export type WorkerResponse =
  | { type: 'progress'; runId: number; pct: number; message: string }
  | { type: 'result'; runId: number; result: RecoveryResult }
  | { type: 'error'; runId: number; error: string }

let cachedRasterizer: TextRasterizer | null = null
let cachedWordLm: WordLexiconLm | null = null
let assetsInitPromise: Promise<void> | null = null

async function ensureAssetsLoaded(assetBaseUrl: string, runId: number): Promise<void> {
  if (assetsInitPromise) return assetsInitPromise
  const base = assetBaseUrl.endsWith('/') ? assetBaseUrl : `${assetBaseUrl}/`

  assetsInitPromise = (async () => {
    const fallback = typeof OffscreenCanvas !== 'undefined' ? new CanvasTextRasterizer() : null
    cachedRasterizer = fallback

    const post = (pct: number, message: string) => {
      self.postMessage({ type: 'progress', runId, pct, message } satisfies WorkerResponse)
    }

    post(4, '首次加载苹果 PingFang 字形库与 4.5 万中文词库...')

    const [glyphRes, lexRes] = await Promise.allSettled([
      fetch(`${base}assets/pingfang-glyphs.bin`).then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`)
        return r.arrayBuffer()
      }),
      fetch(`${base}assets/zh-lexicon.txt`).then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`)
        return r.text()
      }),
    ])

    if (glyphRes.status === 'fulfilled') {
      try {
        const baked = parseBakedPingFang(glyphRes.value)
        cachedRasterizer = new BakedPingFangRasterizer(baked, fallback)
      } catch {
        // Keep Canvas fallback if binary parse fails
      }
    }

    if (lexRes.status === 'fulfilled') {
      try {
        cachedWordLm = parseWordLexicon(lexRes.value)
      } catch {
        cachedWordLm = null
      }
    }
  })()

  return assetsInitPromise
}

self.onmessage = async (event: MessageEvent<WorkerSolveRequest>) => {
  const msg = event.data
  if (msg.type !== 'solve') return

  try {
    await ensureAssetsLoaded(msg.assetBaseUrl || '/', msg.runId)
    if (!cachedRasterizer) {
      cachedRasterizer = new CanvasTextRasterizer()
    }

    const result = solveMosaic(
      cachedRasterizer,
      msg.grid,
      msg.calibration,
      msg.config,
      (pct, message) => {
        const update: WorkerResponse = {
          type: 'progress',
          runId: msg.runId,
          pct,
          message,
        }
        self.postMessage(update)
      },
      cachedWordLm,
    )

    const done: WorkerResponse = {
      type: 'result',
      runId: msg.runId,
      result,
    }
    self.postMessage(done)
  } catch (err) {
    const fail: WorkerResponse = {
      type: 'error',
      runId: msg.runId,
      error: err instanceof Error ? err.message : String(err),
    }
    self.postMessage(fail)
  }
}
