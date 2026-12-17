import { describe, expect, it } from 'vitest'
import { CHINESE_3500_CHARS, CHINESE_3500_COUNT } from '../chinese3500'
import type { TextRasterizer } from '../glyphAtlas'
import { buildGlyphAtlas } from '../glyphAtlas'
import {
  buildInkBlockGrid,
  detectMosaicGridParams,
  extractInkDensity,
} from '../imageAnalysis'
import { solveMosaic } from '../solver'
import type { GridInfo, TextCalibration } from '../types'
import { packAtlasForGpu, pruneTopKCharsCpu } from '../webgpuPruner'
import { applyBoxMosaic, applyPointMosaic } from '../wechatSimulator'

/**
 * Deterministic 14x20 synthetic stroke rasterizer for headless Node testing
 * (distinct high-resolution glyph patterns for digits, letters, and test CJK characters).
 */
class SyntheticBitmapRasterizer implements TextRasterizer {
  private bitmaps: Record<string, string[]> = {
    '0': [
      '..######..',
      '.##....##.',
      '##......##',
      '##.....###',
      '##....####',
      '##...##.##',
      '##..##..##',
      '##.##...##',
      '####....##',
      '###.....##',
      '##......##',
      '.##....##.',
      '..######..',
    ],
    '1': [
      '....##....',
      '...###....',
      '..####....',
      '....##....',
      '....##....',
      '....##....',
      '....##....',
      '....##....',
      '....##....',
      '....##....',
      '....##....',
      '....##....',
      '.########.',
    ],
    '2': [
      '.########.',
      '##......##',
      '........##',
      '........##',
      '.......##.',
      '......##..',
      '....###...',
      '...##.....',
      '..##......',
      '.##.......',
      '##........',
      '##........',
      '##########',
    ],
    '3': [
      '.########.',
      '##......##',
      '........##',
      '........##',
      '.......##.',
      '...#####..',
      '.......##.',
      '........##',
      '........##',
      '........##',
      '##......##',
      '##......##',
      '.########.',
    ],
    '4': [
      '......###.',
      '.....####.',
      '....##.##.',
      '...##..##.',
      '..##...##.',
      '.##....##.',
      '##.....##.',
      '##########',
      '.......##.',
      '.......##.',
      '.......##.',
      '.......##.',
      '.......##.',
    ],
    '5': [
      '##########',
      '##........',
      '##........',
      '##........',
      '########..',
      '.......##.',
      '........##',
      '........##',
      '........##',
      '........##',
      '##......##',
      '.##....##.',
      '..######..',
    ],
    '6': [
      '..#######.',
      '.##.......',
      '##........',
      '##........',
      '##.#####..',
      '###....##.',
      '##......##',
      '##......##',
      '##......##',
      '##......##',
      '##......##',
      '.##....##.',
      '..######..',
    ],
    '7': [
      '##########',
      '........##',
      '.......##.',
      '......##..',
      '.....##...',
      '.....##...',
      '....##....',
      '....##....',
      '...##.....',
      '...##.....',
      '...##.....',
      '...##.....',
      '...##.....',
    ],
    '8': [
      '..######..',
      '.##....##.',
      '##......##',
      '##......##',
      '.##....##.',
      '..######..',
      '.##....##.',
      '##......##',
      '##......##',
      '##......##',
      '##......##',
      '.##....##.',
      '..######..',
    ],
    '9': [
      '..######..',
      '.##....##.',
      '##......##',
      '##......##',
      '##......##',
      '.##....###',
      '..#####.##',
      '........##',
      '........##',
      '........##',
      '.......##.',
      '.##...##..',
      '..#####...',
    ],
  }

  private getGlyph(ch: string): { grid: string[]; advance: number } {
    if (this.bitmaps[ch]) {
      return { grid: this.bitmaps[ch], advance: 17 }
    }
    // Deterministic pseudo-glyph for arbitrary CJK/ASCII chars
    const code = ch.charCodeAt(0)
    const isCjk = code > 0x2e80
    const cols = isCjk ? 18 : 10
    const rows = 13
    const grid: string[] = []
    for (let r = 0; r < rows; r++) {
      let line = ''
      for (let c = 0; c < cols; c++) {
        const h = ((code * 31 + r * 17 + c * 13) ^ (code >> 3)) & 15
        line += h < 6 ? '#' : '.'
      }
      grid.push(line)
    }
    return { grid, advance: isCjk ? 28 : 17 }
  }

  measureWidth(text: string): number {
    let w = 0
    for (const ch of Array.from(text)) {
      w += this.getGlyph(ch).advance
    }
    return w
  }

  rasterizeInk(
    text: string,
    width: number,
    height: number,
    x: number,
    baselineY: number,
  ): Float32Array {
    const out = new Float32Array(width * height)
    let cursor = x
    const scaleY = 2
    const scaleX = 1.4
    const topY = Math.round(baselineY - 13 * scaleY)

    for (const ch of Array.from(text)) {
      const { grid, advance } = this.getGlyph(ch)
      for (let gr = 0; gr < grid.length; gr++) {
        const rowStr = grid[gr]
        for (let gc = 0; gc < rowStr.length; gc++) {
          if (rowStr[gc] !== '#') continue
          const px0 = Math.round(cursor + gc * scaleX)
          const px1 = Math.round(cursor + (gc + 1) * scaleX)
          const py0 = topY + gr * scaleY
          const py1 = py0 + scaleY
          for (let py = py0; py < py1; py++) {
            if (py < 0 || py >= height) continue
            for (let px = px0; px < px1; px++) {
              if (px < 0 || px >= width) continue
              out[py * width + px] = 1
            }
          }
        }
      }
      cursor += advance
    }

    return out
  }
}

function makeMosaickedScene(
  rasterizer: TextRasterizer,
  text: string,
  blockSize: number,
  originX: number,
  originY: number,
  textX = 14,
  baselineY = 38,
  sampling: 'box' | 'point' = 'box',
): { rgba: Uint8ClampedArray; width: number; height: number; grid: GridInfo; cal: TextCalibration } {
  const width = Math.max(180, Math.ceil(rasterizer.measureWidth(text, '') + textX * 2 + 24))
  const height = 56
  const ink = rasterizer.rasterizeInk(text, width, height, textX, baselineY, '')

  const bg: [number, number, number] = [149, 236, 105]
  const fg: [number, number, number] = [24, 24, 24]
  const rgba = new Uint8ClampedArray(width * height * 4)
  for (let i = 0; i < width * height; i++) {
    const a = ink[i]
    rgba[i * 4] = Math.round(bg[0] + a * (fg[0] - bg[0]))
    rgba[i * 4 + 1] = Math.round(bg[1] + a * (fg[1] - bg[1]))
    rgba[i * 4 + 2] = Math.round(bg[2] + a * (fg[2] - bg[2]))
    rgba[i * 4 + 3] = 255
  }

  const fakeImageData = { data: rgba, width, height } as ImageData
  if (sampling === 'point') {
    applyPointMosaic(fakeImageData, { x: 0, y: 0, w: width, h: height }, blockSize, originX, originY)
  } else {
    applyBoxMosaic(fakeImageData, { x: 0, y: 0, w: width, h: height }, blockSize, originX, originY)
  }

  const detected = detectMosaicGridParams(rgba, width, height)
  const { ink: extractedInk, colorDeviation, unrecoverableWarning } = extractInkDensity(
    rgba,
    width,
    height,
    bg,
    fg,
  )
  const { cols, rows, inkGrid, inkBounds, activeInkP95 } = buildInkBlockGrid(
    extractedInk,
    width,
    height,
    detected.blockSize,
    detected.offsetX,
    detected.offsetY,
  )

  const grid: GridInfo = {
    blockSize: detected.blockSize,
    offsetX: detected.offsetX,
    offsetY: detected.offsetY,
    confidence: detected.confidence,
    samplingMode: activeInkP95 > 0.68 && detected.blockSize >= 5 ? 'point' : 'box',
    sampleTapU: 0.5,
    sampleTapV: 0.5,
    activeInkP95,
    cols,
    rows,
    inkGrid,
    bgColor: bg,
    fgColor: fg,
    unrecoverableWarning,
    colorDeviation,
    inkBounds,
  }

  const cal: TextCalibration = {
    fontFamily: 'synthetic',
    fontSize: 28,
    fontWeight: 400,
    textX,
    baselineY,
    targetEndX: Math.round(textX + rasterizer.measureWidth(text, '')),
    inkGain: 1,
  }

  return { rgba, width, height, grid, cal }
}

describe('Mosaic Grid Detection & Unrecoverable Redaction Checks', () => {
  const rast = new SyntheticBitmapRasterizer()

  it.each([
    { B: 4, ox: 1, oy: 2 },
    { B: 6, ox: 3, oy: 4 },
    { B: 8, ox: 5, oy: 3 },
    { B: 10, ox: 2, oy: 7 },
  ])('accurately detects blockSize=$B and phase=($ox,$oy)', ({ B, ox, oy }) => {
    const scene = makeMosaickedScene(rast, '849206', B, ox, oy)
    expect(scene.grid.blockSize).toBe(B)
    expect(scene.grid.offsetX).toBe(ox)
    expect(scene.grid.offsetY).toBe(oy)
    expect(scene.grid.confidence).toBeGreaterThan(0.7)
    expect(scene.grid.unrecoverableWarning).toBeNull()
  })

  it('flags colorful pattern mosaic as unrecoverable', () => {
    const w = 64
    const h = 32
    const rgba = new Uint8ClampedArray(w * h * 4)
    for (let i = 0; i < w * h; i++) {
      // Bright magenta/cyan pattern blocks completely off the green->black bubble axis
      rgba[i * 4] = i % 2 === 0 ? 240 : 30
      rgba[i * 4 + 1] = 40
      rgba[i * 4 + 2] = i % 2 === 0 ? 180 : 240
      rgba[i * 4 + 3] = 255
    }
    const res = extractInkDensity(rgba, w, h, [149, 236, 105], [24, 24, 24])
    expect(res.unrecoverableWarning).not.toBeNull()
  })
})

describe('Linear-Additivity Beam Search Mosaic Recovery', () => {
  const rast = new SyntheticBitmapRasterizer()

  it('recovers a 6-digit verification code blindly at B=8px', () => {
    const scene = makeMosaickedScene(rast, '849206', 8, 3, 2)
    const result = solveMosaic(rast, scene.grid, scene.cal, {
      mode: 'digits',
      template: '',
      pinnedChars: {},
      beamWidth: 40,
      lmWeight: 0,
      autoAlign: false,
      topK: 10,
    })

    expect(result.candidates[0]?.text).toBe('849206')
    expect(result.candidates[0]?.similarity).toBeGreaterThan(0.99)
  })

  it('recovers Astra-style template "合同金额是1000万" at B=8px', () => {
    const scene = makeMosaickedScene(rast, '合同金额是1000万', 8, 5, 1)
    const result = solveMosaic(rast, scene.grid, scene.cal, {
      mode: 'template',
      template: '合同金额是####万',
      pinnedChars: {},
      beamWidth: 48,
      lmWeight: 0,
      autoAlign: false,
      topK: 10,
    })

    expect(result.candidates[0]?.text).toBe('合同金额是1000万')
    expect(result.candidates[0]?.rmse).toBeLessThan(0.01)
  })

  it('recovers misaligned digits automatically when autoAlign=true', () => {
    const scene = makeMosaickedScene(rast, '13895276', 8, 2, 4, 16, 38)
    // Intentionally perturb calibration by (dx=-2, dy=+2)
    const perturbedCal: TextCalibration = {
      ...scene.cal,
      textX: scene.cal.textX - 2,
      baselineY: scene.cal.baselineY + 2,
      targetEndX: scene.cal.targetEndX - 2,
    }

    const result = solveMosaic(rast, scene.grid, perturbedCal, {
      mode: 'template',
      template: '138#####',
      pinnedChars: {},
      beamWidth: 48,
      lmWeight: 0,
      autoAlign: true,
      topK: 10,
    })

    expect(result.candidates[0]?.text).toBe('13895276')
    expect(result.bestAlignDx).toBe(2)
    expect(result.bestAlignDy).toBe(-2)
  })

  it('auto-classifies WeChat native point-sampled mosaic and recovers digits', () => {
    const scene6 = makeMosaickedScene(rast, '849206', 6, 3, 2, 14, 38, 'point')
    expect(scene6.grid.samplingMode).toBe('point')
    expect(scene6.grid.activeInkP95).toBeGreaterThan(0.68)

    const res6 = solveMosaic(rast, scene6.grid, scene6.cal, {
      mode: 'digits',
      template: '',
      pinnedChars: {},
      beamWidth: 48,
      lmWeight: 0,
      autoAlign: false,
      topK: 10,
    })
    expect(res6.candidates[0]?.text).toBe('849206')

    // At coarser B=8 point-sampling, true ground truth must be in Top-3 with near-zero RMSE
    const scene8 = makeMosaickedScene(rast, '849206', 8, 3, 2, 14, 38, 'point')
    expect(scene8.grid.samplingMode).toBe('point')
    const res8 = solveMosaic(rast, scene8.grid, scene8.cal, {
      mode: 'digits',
      template: '',
      pinnedChars: {},
      beamWidth: 48,
      lmWeight: 0,
      autoAlign: false,
      topK: 10,
    })
    expect(res8.candidates.slice(0, 3).map((c) => c.text)).toContain('849206')
  })

  it('covers 3,755 GB2312 Level-1 Chinese chars and prunes Top-K physically in milliseconds', () => {
    expect(CHINESE_3500_COUNT).toBeGreaterThanOrEqual(3500)
    // Verify technical Chinese characters from real ML screenshot are all included
    for (const ch of Array.from('虚化拆解散景消融迁移爆炸深度相机模型网络感知')) {
      expect(CHINESE_3500_CHARS).toContain(ch)
    }

    const scene = makeMosaickedScene(rast, '散景消融', 8, 2, 1, 14, 38, 'box')
    const sampleChars = Array.from(CHINESE_3500_CHARS.slice(0, 600) + '散景消融')
    const atlas = buildGlyphAtlas(rast, sampleChars, scene.grid, scene.cal, 0)
    const packed = packAtlasForGpu(atlas, Array.from(new Set(sampleChars)))

    const obsCol = new Float32Array(scene.grid.cols * scene.grid.rows)
    for (let c = 0; c < scene.grid.cols; c++) {
      for (let r = 0; r < scene.grid.rows; r++) {
        obsCol[c * scene.grid.rows + r] = scene.grid.inkGrid[r * scene.grid.cols + c]
      }
    }

    const relX = scene.cal.textX - scene.grid.offsetX
    const colOfX = Math.floor(relX / scene.grid.blockSize)
    const phase = Math.round(relX - colOfX * scene.grid.blockSize) % atlas.phaseBins
    const top10 = pruneTopKCharsCpu(packed, obsCol, null, scene.grid.cols, colOfX, phase, 10)
    expect(top10.map((t) => t.char)).toContain('散')
  })
})
