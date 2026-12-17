import { CanvasTextRasterizer } from './glyphAtlas'
import { solveMosaic } from './solver'
import type { GridInfo, RecoveryResult, SolverConfig, TextCalibration } from './types'

export interface WorkerSolveRequest {
  type: 'solve'
  runId: number
  grid: GridInfo
  calibration: TextCalibration
  config: SolverConfig
}

export type WorkerResponse =
  | { type: 'progress'; runId: number; pct: number; message: string }
  | { type: 'result'; runId: number; result: RecoveryResult }
  | { type: 'error'; runId: number; error: string }

let rasterizer: CanvasTextRasterizer | null = null

self.onmessage = (event: MessageEvent<WorkerSolveRequest>) => {
  const msg = event.data
  if (msg.type !== 'solve') return

  try {
    if (!rasterizer) {
      rasterizer = new CanvasTextRasterizer()
    }
    const result = solveMosaic(
      rasterizer,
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
