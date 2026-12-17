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
  rows: number
  entries: Map<string, GlyphEntry>
  fontSpec: string
  baselineY: number
  inkGain: number
}

export function buildFontSpec(cal: Pick<TextCalibration, 'fontWeight' | 'fontSize' | 'fontFamily'>): string {
  return `${cal.fontWeight} ${cal.fontSize}px ${cal.fontFamily}`
}

/**
 * Precompute exact per-block ink density contributions for all unique characters
 * across all horizontal phases p in [0, B - 1].
 *
 * Exploits Box Filter linearity: adjacent characters' block densities sum linearly!
 */
export function buildGlyphAtlas(
  rasterizer: TextRasterizer,
  chars: string[],
  grid: Pick<GridInfo, 'blockSize' | 'offsetY' | 'rows'>,
  cal: Pick<TextCalibration, 'fontFamily' | 'fontSize' | 'fontWeight' | 'baselineY' | 'inkGain'>,
  alignDy = 0,
): GlyphAtlas {
  const B = grid.blockSize
  const rows = grid.rows
  const oy = grid.offsetY
  const fontSpec = buildFontSpec(cal)
  const baselineY = cal.baselineY + alignDy
  const gain = cal.inkGain || 1
  const invArea = gain / (B * B)

  const scratchH = oy + rows * B
  // Left padding of 1 full block so negative left-bearings never clip
  const padCols = 1
  const padPx = padCols * B

  const entries = new Map<string, GlyphEntry>()
  const uniqueChars = Array.from(new Set(chars))

  for (const ch of uniqueChars) {
    const advance = rasterizer.measureWidth(ch, fontSpec)
    const totalCols = Math.max(3, Math.ceil((padPx + advance + 2 * B) / B))
    const scratchW = totalCols * B
    const phases: GlyphPhaseTemplate[] = new Array(B)

    for (let phase = 0; phase < B; phase++) {
      const ink = rasterizer.rasterizeInk(
        ch,
        scratchW,
        scratchH,
        padPx + phase,
        baselineY,
        fontSpec,
      )

      // Downsample onto totalCols x rows block grid
      const rawBlocks = new Float32Array(totalCols * rows)
      let firstCol = totalCols
      let lastCol = -1

      for (let c = 0; c < totalCols; c++) {
        const px0 = c * B
        let colMax = 0
        for (let r = 0; r < rows; r++) {
          const py0 = oy + r * B
          let sum = 0
          for (let dy = 0; dy < B; dy++) {
            const rowBase = (py0 + dy) * scratchW + px0
            for (let dx = 0; dx < B; dx++) {
              sum += ink[rowBase + dx]
            }
          }
          const val = sum * invArea
          rawBlocks[c * rows + r] = val
          if (val > colMax) colMax = val
        }
        if (colMax > 1e-4) {
          if (c < firstCol) firstCol = c
          if (c > lastCol) lastCol = c
        }
      }

      if (lastCol < firstCol) {
        // Space or blank glyph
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
    rows,
    entries,
    fontSpec,
    baselineY,
    inkGain: gain,
  }
}

/**
 * Exact full-string forward render + box-filter downsample onto the observed (rows x cols) grid.
 * Used to verify top Beam Search candidates with zero approximation error (including kerning).
 */
export function renderFullStringToGrid(
  rasterizer: TextRasterizer,
  text: string,
  grid: Pick<GridInfo, 'blockSize' | 'offsetX' | 'offsetY' | 'rows' | 'cols'>,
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
  const invArea = gain / (B * B)

  const canvasW = ox + cols * B
  const canvasH = oy + rows * B
  const startX = cal.textX + alignDx
  const baselineY = cal.baselineY + alignDy

  const ink = rasterizer.rasterizeInk(text, canvasW, canvasH, startX, baselineY, fontSpec)
  const simGrid = new Float32Array(rows * cols)

  for (let r = 0; r < rows; r++) {
    const py0 = oy + r * B
    for (let c = 0; c < cols; c++) {
      const px0 = ox + c * B
      let sum = 0
      for (let dy = 0; dy < B; dy++) {
        const rowBase = (py0 + dy) * canvasW + px0
        for (let dx = 0; dx < B; dx++) {
          sum += ink[rowBase + dx]
        }
      }
      const val = sum * invArea
      simGrid[r * cols + c] = val > 1 ? 1 : val
    }
  }

  // Compute exact character X spans via cumulative measureText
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
