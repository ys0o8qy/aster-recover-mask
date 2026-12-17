import type { TextRasterizer } from './glyphAtlas'

export interface BakedGlyph {
  advanceRatio: number
  /** Unpacked grayscale bitmap [0..1], length = bmpSize * bmpSize */
  bitmap: Float32Array
}

export interface BakedPingFangFont {
  bmpSize: number
  canonicalFs: number
  originX: number
  baselineY: number
  glyphs: Map<string, BakedGlyph>
}

/**
 * Parse a PFG1 binary produced by scripts/bake_pingfang.swift (< 3ms for 3,849 glyphs).
 */
export function parseBakedPingFang(buffer: ArrayBuffer): BakedPingFangFont {
  const view = new DataView(buffer)
  const bytes = new Uint8Array(buffer)

  const magic =
    String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3])
  if (magic !== 'PFG1') {
    throw new Error(`Invalid PingFang glyph atlas magic: ${magic}`)
  }

  const glyphCount = view.getUint32(4, true)
  const bmpSize = view.getUint16(8, true)
  const canonicalFs = view.getUint16(10, true)
  const originX = view.getInt16(12, true) / 10
  const baselineY = view.getInt16(14, true) / 10

  const metaOffset = 16
  const bitmapOffset = metaOffset + glyphCount * 8
  const packedBytesPerGlyph = (bmpSize * bmpSize) / 2
  const glyphs = new Map<string, BakedGlyph>()

  for (let i = 0; i < glyphCount; i++) {
    const mOff = metaOffset + i * 8
    const cp = view.getUint32(mOff, true)
    const advanceRatio = view.getFloat32(mOff + 4, true)
    const ch = String.fromCodePoint(cp)

    const bOff = bitmapOffset + i * packedBytesPerGlyph
    const bmp = new Float32Array(bmpSize * bmpSize)
    let pi = 0
    for (let j = 0; j < packedBytesPerGlyph; j++) {
      const byte = bytes[bOff + j]
      bmp[pi++] = ((byte >> 4) & 0x0f) / 15
      bmp[pi++] = (byte & 0x0f) / 15
    }
    glyphs.set(ch, { advanceRatio, bitmap: bmp })
  }

  return {
    bmpSize,
    canonicalFs,
    originX,
    baselineY,
    glyphs,
  }
}

function parseFontSizeFromSpec(fontSpec: string): number {
  const m = fontSpec.match(/(\d+(?:\.\d+)?)px/)
  return m ? Number(m[1]) : 28
}

/**
 * OS-independent Apple PingFangSC-Regular rasterizer backed by offline CoreText bitmaps.
 * Produces identical iOS glyphs & character advance widths on Windows, Android, Linux, and macOS.
 */
export class BakedPingFangRasterizer implements TextRasterizer {
  private font: BakedPingFangFont
  private fallback: TextRasterizer | null

  constructor(font: BakedPingFangFont, fallback: TextRasterizer | null = null) {
    this.font = font
    this.fallback = fallback
  }

  hasChar(ch: string): boolean {
    return this.font.glyphs.has(ch)
  }

  measureWidth(text: string, fontSpec: string): number {
    const fs = parseFontSizeFromSpec(fontSpec)
    let total = 0
    for (const ch of Array.from(text)) {
      const g = this.font.glyphs.get(ch)
      if (g) {
        total += g.advanceRatio * fs
      } else if (this.fallback) {
        total += this.fallback.measureWidth(ch, fontSpec)
      } else {
        total += ch.charCodeAt(0) > 0x2e80 ? fs : fs * 0.56
      }
    }
    return total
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
    const out = new Float32Array(w * h)

    const fs = parseFontSizeFromSpec(fontSpec)
    const { bmpSize, canonicalFs, originX, baselineY: canonBaseY, glyphs } = this.font
    const scale = fs / canonicalFs
    const invScale = canonicalFs / fs

    let cursorX = x
    for (const ch of Array.from(text)) {
      const g = glyphs.get(ch)
      if (!g) {
        if (this.fallback) {
          const fb = this.fallback.rasterizeInk(ch, w, h, cursorX, baselineY, fontSpec)
          for (let i = 0; i < out.length; i++) {
            const v = out[i] + fb[i]
            out[i] = v > 1 ? 1 : v
          }
          cursorX += this.fallback.measureWidth(ch, fontSpec)
        } else {
          cursorX += ch.charCodeAt(0) > 0x2e80 ? fs : fs * 0.56
        }
        continue
      }

      // Map destination pixel box [dstX0..dstX1, dstY0..dstY1] back to canonical 24x24 bitmap
      const dstX0 = Math.max(0, Math.floor(cursorX - originX * scale))
      const dstX1 = Math.min(w - 1, Math.ceil(cursorX + (bmpSize - originX) * scale))
      const dstY0 = Math.max(0, Math.floor(baselineY - canonBaseY * scale))
      const dstY1 = Math.min(h - 1, Math.ceil(baselineY + (bmpSize - canonBaseY) * scale))

      const bmp = g.bitmap
      for (let py = dstY0; py <= dstY1; py++) {
        const sy = (py - baselineY) * invScale + canonBaseY
        if (sy < 0 || sy >= bmpSize - 1) continue
        const iy = Math.floor(sy)
        const fy = sy - iy
        const row0 = iy * bmpSize
        const row1 = row0 + bmpSize
        const dstRow = py * w

        for (let px = dstX0; px <= dstX1; px++) {
          const sx = (px - cursorX) * invScale + originX
          if (sx < 0 || sx >= bmpSize - 1) continue
          const ix = Math.floor(sx)
          const fx = sx - ix

          const v00 = bmp[row0 + ix]
          const v10 = bmp[row0 + ix + 1]
          const v01 = bmp[row1 + ix]
          const v11 = bmp[row1 + ix + 1]
          const val =
            (v00 * (1 - fx) + v10 * fx) * (1 - fy) +
            (v01 * (1 - fx) + v11 * fx) * fy

          if (val > 0.002) {
            const next = out[dstRow + px] + val
            out[dstRow + px] = next > 1 ? 1 : next
          }
        }
      }

      cursorX += g.advanceRatio * fs
    }

    return out
  }
}
