import { describe, expect, it } from 'vitest'
import { autoDetectMosaics } from '../autoDetector'
import type { TextRasterizer } from '../glyphAtlas'
import { solveMosaic } from '../solver'
import type { RGB, TextCalibration } from '../types'
import { applyBoxMosaic } from '../wechatSimulator'

/**
 * Deterministic crisp stroke rasterizer for Node-based full-screenshot WeChat tests.
 */
class FullSceneRasterizer implements TextRasterizer {
  private bitmaps: Record<string, string[]> = {
    '0': [
      '..######..', '.##....##.', '##......##', '##.....###', '##....####',
      '##...##.##', '##..##..##', '##.##...##', '####....##', '###.....##',
      '##......##', '.##....##.', '..######..',
    ],
    '1': [
      '....##....', '...###....', '..####....', '....##....', '....##....',
      '....##....', '....##....', '....##....', '....##....', '....##....',
      '....##....', '....##....', '.########.',
    ],
    '2': [
      '.########.', '##......##', '........##', '........##', '.......##.',
      '......##..', '....###...', '...##.....', '..##......', '.##.......',
      '##........', '##........', '##########',
    ],
    '3': [
      '.########.', '##......##', '........##', '........##', '.......##.',
      '...#####..', '.......##.', '........##', '........##', '........##',
      '##......##', '##......##', '.########.',
    ],
    '4': [
      '......###.', '.....####.', '....##.##.', '...##..##.', '..##...##.',
      '.##....##.', '##.....##.', '##########', '.......##.', '.......##.',
      '.......##.', '.......##.', '.......##.',
    ],
    '5': [
      '##########', '##........', '##........', '##........', '########..',
      '.......##.', '........##', '........##', '........##', '........##',
      '##......##', '.##....##.', '..######..',
    ],
    '6': [
      '..#######.', '.##.......', '##........', '##........', '##.#####..',
      '###....##.', '##......##', '##......##', '##......##', '##......##',
      '##......##', '.##....##.', '..######..',
    ],
    '7': [
      '##########', '........##', '.......##.', '......##..', '.....##...',
      '.....##...', '....##....', '....##....', '...##.....', '...##.....',
      '...##.....', '...##.....', '...##.....',
    ],
    '8': [
      '..######..', '.##....##.', '##......##', '##......##', '.##....##.',
      '..######..', '.##....##.', '##......##', '##......##', '##......##',
      '##......##', '.##....##.', '..######..',
    ],
    '9': [
      '..######..', '.##....##.', '##......##', '##......##', '##......##',
      '.##....###', '..#####.##', '........##', '........##', '........##',
      '.......##.', '.##...##..', '..#####...',
    ],
  }

  private getGlyph(ch: string): { grid: string[]; advance: number } {
    if (this.bitmaps[ch]) return { grid: this.bitmaps[ch], advance: 17 }
    const code = ch.charCodeAt(0)
    const cols = code > 0x2e80 ? 18 : 10
    const grid: string[] = []
    for (let r = 0; r < 13; r++) {
      let line = ''
      for (let c = 0; c < cols; c++) {
        const h = ((code * 31 + r * 17 + c * 13) ^ (code >> 3)) & 15
        line += h < 6 ? '#' : '.'
      }
      grid.push(line)
    }
    return { grid, advance: code > 0x2e80 ? 28 : 17 }
  }

  measureWidth(text: string): number {
    let w = 0
    for (const ch of Array.from(text)) w += this.getGlyph(ch).advance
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

function fillRect(
  rgba: Uint8ClampedArray,
  W: number,
  H: number,
  x: number,
  y: number,
  w: number,
  h: number,
  color: RGB,
) {
  const x0 = Math.max(0, Math.round(x))
  const y0 = Math.max(0, Math.round(y))
  const x1 = Math.min(W, Math.round(x + w))
  const y1 = Math.min(H, Math.round(y + h))
  for (let py = y0; py < y1; py++) {
    for (let px = x0; px < x1; px++) {
      const i = (py * W + px) * 4
      rgba[i] = color[0]
      rgba[i + 1] = color[1]
      rgba[i + 2] = color[2]
      rgba[i + 3] = 255
    }
  }
}

function compositeInk(
  rgba: Uint8ClampedArray,
  W: number,
  H: number,
  ink: Float32Array,
  fg: RGB,
) {
  for (let i = 0; i < W * H; i++) {
    const a = ink[i]
    if (a <= 0) continue
    const p = i * 4
    rgba[p] = Math.round(rgba[p] * (1 - a) + fg[0] * a)
    rgba[p + 1] = Math.round(rgba[p + 1] * (1 - a) + fg[1] * a)
    rgba[p + 2] = Math.round(rgba[p + 2] * (1 - a) + fg[2] * a)
  }
}

function buildMockWeChatScreenshot(
  rast: FullSceneRasterizer,
  bubbles: Array<{ text: string; mosaicked: boolean; blockSize?: number; theme: 'white' | 'green' }>,
): ImageData {
  const W = 720
  const H = 90 + bubbles.length * 96
  const rgba = new Uint8ClampedArray(W * H * 4)

  // Outer WeChat light gray chat background
  fillRect(rgba, W, H, 0, 0, W, H, [237, 237, 237])
  // Top header bar
  fillRect(rgba, W, H, 0, 0, W, 44, [229, 229, 229])

  const fg: RGB = [24, 24, 24]
  let curY = 66
  for (const b of bubbles) {
    const textW = Math.ceil(rast.measureWidth(b.text))
    const padX = 20
    const bubbleW = textW + padX * 2
    const bubbleH = 60
    const bubbleX = b.theme === 'white' ? 86 : W - 86 - bubbleW
    const bg: RGB = b.theme === 'white' ? [255, 255, 255] : [149, 236, 105]

    // Avatar box on side
    const avX = b.theme === 'white' ? 24 : W - 24 - 46
    fillRect(rgba, W, H, avX, curY, 46, 46, b.theme === 'white' ? [180, 195, 210] : [7, 193, 96])

    // Bubble
    fillRect(rgba, W, H, bubbleX, curY, bubbleW, bubbleH, bg)
    const textX = bubbleX + padX
    const baseY = curY + 44
    const ink = rast.rasterizeInk(b.text, W, H, textX, baseY)
    compositeInk(rgba, W, H, ink, fg)

    if (b.mosaicked) {
      const B = b.blockSize ?? 8
      const imgObj = { data: rgba, width: W, height: H } as ImageData
      applyBoxMosaic(
        imgObj,
        { x: bubbleX + 6, y: curY + 6, w: bubbleW - 12, h: bubbleH - 12 },
        B,
        3,
        2,
      )
    }

    curY += 92
  }

  return { data: rgba, width: W, height: H } as ImageData
}

describe('Zero-Selection Auto Mosaic Detection', () => {
  const rast = new FullSceneRasterizer()

  it.each([6, 8, 10])('auto-detects single mosaicked bubble and clear font size at B=%ipx', (B) => {
    const screenshot = buildMockWeChatScreenshot(rast, [
      { text: '请把验证码发我确认', mosaicked: false, theme: 'white' },
      { text: '849206', mosaicked: true, blockSize: B, theme: 'green' },
    ])

    const report = autoDetectMosaics(screenshot, 'auto')
    expect(report.dominantBlockSize).toBe(B)
    expect(report.regions.length).toBe(1)
    expect(report.regions[0].gridInfo.blockSize).toBe(B)
    // Clear text ink height is 26px -> fontSize ≈ round(26/0.88) = 30px
    expect(report.detectedClearFontSize).not.toBeNull()
    expect(report.detectedClearFontSize!).toBeGreaterThanOrEqual(26)
    expect(report.detectedClearFontSize!).toBeLessThanOrEqual(33)
  })

  it('auto-detects multiple mosaicked bubbles in top-to-bottom order', () => {
    const screenshot = buildMockWeChatScreenshot(rast, [
      { text: '合同金额和验证码都发一下', mosaicked: false, theme: 'white' },
      { text: '合同金额是1000万', mosaicked: true, blockSize: 8, theme: 'green' },
      { text: '849206', mosaicked: true, blockSize: 8, theme: 'green' },
    ])

    const report = autoDetectMosaics(screenshot, 'auto')
    expect(report.regions.length).toBe(2)
    expect(report.regions[0].roi.y).toBeLessThan(report.regions[1].roi.y)
    expect(report.regions[0].gridInfo.blockSize).toBe(8)
    expect(report.regions[1].gridInfo.blockSize).toBe(8)
  })

  it('recovers 6-digit code end-to-end with ZERO manual ROI or coordinates', () => {
    const screenshot = buildMockWeChatScreenshot(rast, [
      { text: '登录验证码发我一下', mosaicked: false, theme: 'white' },
      { text: '849206', mosaicked: true, blockSize: 8, theme: 'green' },
    ])

    const report = autoDetectMosaics(screenshot, 'auto')
    expect(report.regions.length).toBe(1)
    const reg = report.regions[0]

    const autoCal: TextCalibration = {
      fontFamily: 'synthetic',
      fontSize: reg.layout.fontSize,
      fontWeight: 400,
      textX: reg.layout.textX,
      baselineY: reg.layout.baselineY,
      targetEndX: reg.layout.targetEndX,
      inkGain: 1,
    }

    const res = solveMosaic(rast, reg.gridInfo, autoCal, {
      mode: 'digits',
      template: '',
      pinnedChars: {},
      beamWidth: 48,
      lmWeight: 0,
      autoAlign: true,
      topK: 10,
    })

    expect(res.candidates[0]?.text).toBe('849206')
  })
})
