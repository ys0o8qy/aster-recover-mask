import type { GridInfo, TextCalibration } from './types'

/**
 * Abstract pixel-level text rasterizer so the solver runs natively on Canvas2D/OffscreenCanvas
 * in browsers & Web Workers, and can also run deterministically in Node/Vitest unit tests.
 */
export interface TextRasterizer {
  measureWidth(text: string, fontSpec: string): number
  /**
   * Render text onto a transparent canvas of size (width x height) at (x, baselineY),
   * returning a 1D alpha/ink Float32Array of length width * height in [0, 1].
   */
  rasterizeInk(
    text: string,
    width: number,
    height: number,
    x: number,
    baselineY: number,
    fontSpec: string,
  ): Float32Array
}

/**
 * Browser / Web Worker Canvas2D rasterizer using OffscreenCanvas (with HTMLCanvasElement fallback).
 */
export class CanvasTextRasterizer implements TextRasterizer {
  private canvas: OffscreenCanvas | HTMLCanvasElement
  private ctx: OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D

  constructor() {
    if (typeof OffscreenCanvas !== 'undefined') {
      this.canvas = new OffscreenCanvas(256, 128)
      this.ctx = this.canvas.getContext('2d', { willReadFrequently: true })!
    } else if (typeof document !== 'undefined') {
      this.canvas = document.createElement('canvas')
      this.canvas.width = 256
      this.canvas.height = 128
      this.ctx = this.canvas.getContext('2d', { willReadFrequently: true })!
    } else {
      throw new Error('CanvasTextRasterizer requires a browser or OffscreenCanvas environment.')
    }
  }

  private ensureSize(width: number, height: number) {
    if (this.canvas.width < width) this.canvas.width = Math.max(width, this.canvas.width * 2)
    if (this.canvas.height < height) this.canvas.height = Math.max(height, this.canvas.height * 2)
  }

  measureWidth(text: string, fontSpec: string): number {
    this.ctx.font = fontSpec
    return this.ctx.measureText(text).width
  }

  rasterizeInk(
    text: string,
    width: number,
    height: number,
    x: number,
    baselineY: number,
    fontSpec: string,
  ): Float32Array {
    const w = Math.max(1, Math.ceil(width))
    const h = Math.max(1, Math.ceil(height))
    this.ensureSize(w, h)

    const ctx = this.ctx
    ctx.clearRect(0, 0, w, h)
    ctx.font = fontSpec
    ctx.textAlign = 'left'
    ctx.textBaseline = 'alphabetic'
    ctx.fillStyle = '#000000'
    ctx.fillText(text, x, baselineY)

    const img = ctx.getImageData(0, 0, w, h)
    const data = img.data
    const out = new Float32Array(w * h)
    for (let i = 0; i < out.length; i++) {
      out[i] = data[i * 4 + 3] / 255
    }
    return out
  }
}

export interface GlyphPhaseTemplate {
  /** Block column offset relative to floor((x - offsetX) / B) */
  dcStart: number
  /** Number of non-empty block columns spanned by this glyph at this phase */
  numCols: number
  /** Column-major block ink densities: blocks[c * rows + r] */
  blocks: Float32Array
}

export interface GlyphEntry {
  char: string
  advance: number
  /** Precomputed templates for each integer horizontal phase p in [0, B - 1] */
  phases: GlyphPhaseTemplate[]
}

export interface GlyphAtlas {
  blockSize: number
  phaseBins: number
  rows: number
  entries: Map<string, GlyphEntry>
  fontSpec: string
  baselineY: number
  inkGain: number
  samplingMode: 'point' | 'box'
}

export function buildFontSpec(cal: Pick<TextCalibration, 'fontWeight' | 'fontSize' | 'fontFamily'>): string {
  return `${cal.fontWeight} ${cal.fontSize}px ${cal.fontFamily}`
}

/**
 * Sample a single block (px0..px1, py0..py1) from a 1D ink raster using either
 * 'box' (full-area average) or 'point' (WeChat native 2x2 bilinear tap at (u, v)).
 */
function sampleBlockInk(
  ink: Float32Array,
  rasterW: number,
  rasterH: number,
  x0: number,
  x1: number,
  y0: number,
  y1: number,
  mode: 'point' | 'box',
  tapU: number,
  tapV: number,
  gain: number,
): number {
  if (mode === 'point') {
    const ix = Math.floor(x0 + tapU * (x1 - x0))
    const iy = Math.floor(y0 + tapV * (y1 - y0))
    const get = (x: number, y: number) => {
      if (x < 0 || x >= rasterW || y < 0 || y >= rasterH) return 0
      return ink[y * rasterW + x]
    }
    const val =
      0.25 * (get(ix, iy) + get(ix + 1, iy) + get(ix, iy + 1) + get(ix + 1, iy + 1))
    return Math.min(1, val * gain)
  }

  const px0 = Math.max(0, Math.round(x0))
  const px1 = Math.min(rasterW, Math.max(px0 + 1, Math.round(x1)))
  const py0 = Math.max(0, Math.round(y0))
  const py1 = Math.min(rasterH, Math.max(py0 + 1, Math.round(y1)))
  let sum = 0
  let cnt = 0
  for (let y = py0; y < py1; y++) {
    const rowBase = y * rasterW
    for (let x = px0; x < px1; x++) {
      sum += ink[rowBase + x]
      cnt++
    }
  }
  return cnt > 0 ? Math.min(1, (sum / cnt) * gain) : 0
}

/**
 * Precompute exact per-block ink density contributions for all unique characters
 * across horizontal phases p in [0, phaseBins - 1].
 *
 * Supports fractional blockSize B and both 'box' (area average) and 'point' (WeChat native tap) models.
 */
export function buildGlyphAtlas(
  rasterizer: TextRasterizer,
  chars: string[],
  grid: Pick<GridInfo, 'blockSize' | 'offsetY' | 'rows' | 'samplingMode' | 'sampleTapU' | 'sampleTapV'>,
  cal: Pick<TextCalibration, 'fontFamily' | 'fontSize' | 'fontWeight' | 'baselineY' | 'inkGain'>,
  alignDy = 0,
): GlyphAtlas {
  const B = grid.blockSize
  const phaseBins = Math.max(2, Math.round(B))
  const rows = grid.rows
  const oy = grid.offsetY
  const fontSpec = buildFontSpec(cal)
  const baselineY = cal.baselineY + alignDy
  const gain = cal.inkGain || 1
  const mode = grid.samplingMode ?? 'box'
  const tapU = grid.sampleTapU ?? 0.5
  const tapV = grid.sampleTapV ?? 0.5

  const scratchH = Math.ceil(oy + rows * B) + 2
  const padCols = 1
  const padPx = padCols * B

  const entries = new Map<string, GlyphEntry>()
  const uniqueChars = Array.from(new Set(chars))

  for (const ch of uniqueChars) {
    const advance = rasterizer.measureWidth(ch, fontSpec)
    const totalCols = Math.max(3, Math.ceil((padPx + advance + 2 * B) / B))
    const scratchW = Math.ceil(totalCols * B) + 2
    const phases: GlyphPhaseTemplate[] = new Array(phaseBins)

    for (let phase = 0; phase < phaseBins; phase++) {
      const phaseOffsetPx = (phase / phaseBins) * B
      const ink = rasterizer.rasterizeInk(
        ch,
        scratchW,
        scratchH,
        padPx + phaseOffsetPx,
        baselineY,
        fontSpec,
      )

      const rawBlocks = new Float32Array(totalCols * rows)
      let firstCol = totalCols
      let lastCol = -1

      for (let c = 0; c < totalCols; c++) {
        const bx0 = c * B
        const bx1 = (c + 1) * B
        let colMax = 0
        for (let r = 0; r < rows; r++) {
          const by0 = oy + r * B
          const by1 = oy + (r + 1) * B
          const val = sampleBlockInk(
            ink,
            scratchW,
            scratchH,
            bx0,
            bx1,
            by0,
            by1,
            mode,
            tapU,
            tapV,
            gain,
          )
          rawBlocks[c * rows + r] = val
          if (val > colMax) colMax = val
        }
        if (colMax > 1e-4) {
          if (c < firstCol) firstCol = c
          if (c > lastCol) lastCol = c
        }
      }

      if (lastCol < firstCol) {
        phases[phase] = {
          dcStart: 0,
          numCols: 0,
          blocks: new Float32Array(0),
        }
      } else {
        const numCols = lastCol - firstCol + 1
        const trimmed = rawBlocks.slice(firstCol * rows, (lastCol + 1) * rows)
        phases[phase] = {
          dcStart: firstCol - padCols,
          numCols,
          blocks: trimmed,
        }
      }
    }

    entries.set(ch, { char: ch, advance, phases })
  }

  return {
    blockSize: B,
    phaseBins,
    rows,
    entries,
    fontSpec,
    baselineY,
    inkGain: gain,
    samplingMode: mode,
  }
}

/**
 * Exact full-string forward render + mosaic sampling onto the observed (rows x cols) grid.
 */
export function renderFullStringToGrid(
  rasterizer: TextRasterizer,
  text: string,
  grid: Pick<
    GridInfo,
    'blockSize' | 'offsetX' | 'offsetY' | 'rows' | 'cols' | 'samplingMode' | 'sampleTapU' | 'sampleTapV'
  >,
  cal: Pick<TextCalibration, 'fontFamily' | 'fontSize' | 'fontWeight' | 'textX' | 'baselineY' | 'inkGain'>,
  alignDx = 0,
  alignDy = 0,
): {
  simGrid: Float32Array
  renderedWidth: number
  charSpans: Array<{ char: string; x0: number; x1: number }>
} {
  const B = grid.blockSize
  const { offsetX: ox, offsetY: oy, rows, cols } = grid
  const fontSpec = buildFontSpec(cal)
  const gain = cal.inkGain || 1
  const mode = grid.samplingMode ?? 'box'
  const tapU = grid.sampleTapU ?? 0.5
  const tapV = grid.sampleTapV ?? 0.5

  const canvasW = Math.ceil(ox + cols * B) + 2
  const canvasH = Math.ceil(oy + rows * B) + 2
  const startX = cal.textX + alignDx
  const baselineY = cal.baselineY + alignDy

  const ink = rasterizer.rasterizeInk(text, canvasW, canvasH, startX, baselineY, fontSpec)
  const simGrid = new Float32Array(rows * cols)

  for (let r = 0; r < rows; r++) {
    const by0 = oy + r * B
    const by1 = oy + (r + 1) * B
    for (let c = 0; c < cols; c++) {
      const bx0 = ox + c * B
      const bx1 = ox + (c + 1) * B
      simGrid[r * cols + c] = sampleBlockInk(
        ink,
        canvasW,
        canvasH,
        bx0,
        bx1,
        by0,
        by1,
        mode,
        tapU,
        tapV,
        gain,
      )
    }
  }

  const chars = Array.from(text)
  const charSpans: Array<{ char: string; x0: number; x1: number }> = []
  let prevW = 0
  let prefix = ''
  for (const ch of chars) {
    prefix += ch
    const curW = rasterizer.measureWidth(prefix, fontSpec)
    charSpans.push({
      char: ch,
      x0: startX + prevW,
      x1: startX + curW,
    })
    prevW = curW
  }

  return {
    simGrid,
    renderedWidth: prevW,
    charSpans,
  }
}
