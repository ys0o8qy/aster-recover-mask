import fs from 'node:fs'
import path from 'node:path'
import { describe, expect, it } from 'vitest'
import { BakedPingFangRasterizer, parseBakedPingFang } from '../bakedPingFang'
import { analyzeMosaicRoi } from '../imageAnalysis'
import { solveMosaic } from '../solver'
import type { TextCalibration } from '../types'
import { applyBoxMosaic, applyPointMosaic } from '../wechatSimulator'
import { parseWordLexicon } from '../wordLexicon'

const ROOT = process.cwd()
const GLYPH_BIN_PATH = path.join(ROOT, 'public/assets/pingfang-glyphs.bin')
const LEXICON_PATH = path.join(ROOT, 'public/assets/zh-lexicon.txt')

function makePingFangScene(
  rast: BakedPingFangRasterizer,
  text: string,
  fontSize: number,
  blockSize: number,
  sampling: 'box' | 'point' = 'box',
) {
  const fontSpec = `400 ${fontSize}px PingFang SC`
  const textW = rast.measureWidth(text, fontSpec)
  const textX = 16
  const baselineY = Math.round(fontSize * 1.35)
  const width = Math.max(180, Math.ceil(textW + textX * 2 + 16))
  const height = Math.round(fontSize * 2.1)

  const ink = rast.rasterizeInk(text, width, height, textX, baselineY, fontSpec)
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

  const fakeImg = { data: rgba, width, height } as ImageData
  if (sampling === 'point') {
    applyPointMosaic(fakeImg, { x: 0, y: 0, w: width, h: height }, blockSize, 3, 2, 0.5, 0.5)
  } else {
    applyBoxMosaic(fakeImg, { x: 0, y: 0, w: width, h: height }, blockSize, 3, 2)
  }

  const grid = analyzeMosaicRoi(fakeImg, 'wechat-green', undefined, sampling)
  const cal: TextCalibration = {
    fontFamily: 'PingFang SC',
    fontSize,
    fontWeight: 400,
    textX,
    baselineY,
    targetEndX: Math.round(textX + textW),
    inkGain: 1,
  }
  return { grid, cal }
}

describe('Baked Apple PingFang SC + 45k Chinese Word Lexicon (Zero-LLM)', () => {
  const buf = fs.readFileSync(GLYPH_BIN_PATH)
  const bakedFont = parseBakedPingFang(
    buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
  )
  const rast = new BakedPingFangRasterizer(bakedFont)
  const wordLm = parseWordLexicon(fs.readFileSync(LEXICON_PATH, 'utf8'))

  it('loads 3,849 baked Apple PingFang SC glyphs and 45,000 Chinese words', () => {
    expect(bakedFont.glyphs.size).toBeGreaterThanOrEqual(3800)
    expect(wordLm.wordCount).toBe(45000)
    expect(wordLm.bigramCount).toBe(40000)
    expect(wordLm.hasWord('不清楚')).toBe(true)
    expect(wordLm.hasWord('不好意思')).toBe(true)

    // Real Chinese words must vastly outscore random rare-char gibberish
    expect(wordLm.scoreSequence('我不清楚')).toBeGreaterThan(wordLm.scoreSequence('包则撮竿') + 15)
    expect(wordLm.scoreSequence('明天下午开会')).toBeGreaterThan(
      wordLm.scoreSequence('骇酚幌撮竿丑') + 20,
    )
  })

  it('recovers open-domain Chinese phrases blindly across full 3,755 chars at B=6px', () => {
    const { grid, cal } = makePingFangScene(rast, '我不清楚', 30, 6, 'box')
    const res = solveMosaic(
      rast,
      grid,
      cal,
      {
        mode: 'chinese',
        template: '',
        chineseDictSize: 'full-3755',
        pinnedChars: {},
        beamWidth: 40,
        lmWeight: 0.45,
        autoAlign: false,
        topK: 8,
      },
      undefined,
      wordLm,
    )

    expect(res.candidates[0]?.text).toBe('我不清楚')
    expect(res.candidates[0]?.similarity).toBeGreaterThan(0.95)
  })

  it('recovers WeChat point-sampled Chinese phrase "明天下午开会" at B=6px across 3,755 chars', () => {
    const { grid, cal } = makePingFangScene(rast, '明天下午开会', 30, 6, 'point')
    const res = solveMosaic(
      rast,
      grid,
      cal,
      {
        mode: 'chinese',
        template: '',
        chineseDictSize: 'full-3755',
        pinnedChars: {},
        beamWidth: 40,
        lmWeight: 0.45,
        autoAlign: false,
        topK: 8,
      },
      undefined,
      wordLm,
    )

    expect(res.candidates[0]?.text).toBe('明天下午开会')
  })
})
