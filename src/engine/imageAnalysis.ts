import type { BubbleTheme, GridInfo, RGB, Rect } from './types'

export const THEME_COLORS: Record<Exclude<BubbleTheme, 'auto'>, { bg: RGB; fg: RGB }> = {
  'wechat-green': { bg: [149, 236, 105], fg: [24, 24, 24] },
  'wechat-white': { bg: [255, 255, 255], fg: [24, 24, 24] },
  'wechat-dark-gray': { bg: [44, 44, 44], fg: [214, 214, 214] },
  'wechat-dark-green': { bg: [62, 181, 117], fg: [17, 17, 17] },
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v
}

/**
 * Estimate bubble background and text foreground RGB from border pixels of an ROI.
 */
export function detectBubbleColors(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  theme: BubbleTheme,
): { bgColor: RGB; fgColor: RGB } {
  if (theme !== 'auto') {
    const preset = THEME_COLORS[theme]
    return { bgColor: [...preset.bg] as RGB, fgColor: [...preset.fg] as RGB }
  }

  // Sample border strip (top/bottom 2px + left/right 2px) to estimate background robustly via median
  const rs: number[] = []
  const gs: number[] = []
  const bs: number[] = []

  const pushPixel = (x: number, y: number) => {
    const idx = (y * width + x) * 4
    rs.push(rgba[idx])
    gs.push(rgba[idx + 1])
    bs.push(rgba[idx + 2])
  }

  const border = Math.max(1, Math.min(3, Math.floor(Math.min(width, height) * 0.1)))
  for (let x = 0; x < width; x++) {
    for (let b = 0; b < border; b++) {
      pushPixel(x, b)
      pushPixel(x, height - 1 - b)
    }
  }
  for (let y = border; y < height - border; y++) {
    for (let b = 0; b < border; b++) {
      pushPixel(b, y)
      pushPixel(width - 1 - b, y)
    }
  }

  rs.sort((a, b) => a - b)
  gs.sort((a, b) => a - b)
  bs.sort((a, b) => a - b)
  const mid = Math.floor(rs.length / 2)
  const bgColor: RGB = [rs[mid] ?? 255, gs[mid] ?? 255, bs[mid] ?? 255]

  const bgLuma = 0.299 * bgColor[0] + 0.587 * bgColor[1] + 0.114 * bgColor[2]

  // Check if it's WeChat dark-mode gray vs light mode
  if (bgLuma < 110) {
    return { bgColor, fgColor: [218, 218, 218] }
  }
  // Light white or green bubble -> dark ink (#181818)
  return { bgColor, fgColor: [24, 24, 24] }
}

/**
 * Project an RGB image onto the (bg -> fg) axis to obtain 1D ink density in [0, 1],
 * while also detecting colorful pattern mosaics or solid black/color overlays.
 */
export function extractInkDensity(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  bgColor: RGB,
  fgColor: RGB,
): {
  ink: Float32Array
  colorDeviation: number
  unrecoverableWarning: string | null
} {
  const n = width * height
  const ink = new Float32Array(n)

  const vr = fgColor[0] - bgColor[0]
  const vg = fgColor[1] - bgColor[1]
  const vb = fgColor[2] - bgColor[2]
  const vNormSq = vr * vr + vg * vg + vb * vb || 1

  let totalDev = 0
  let highDevCount = 0
  let saturatedCount = 0
  let inkActiveCount = 0

  for (let i = 0; i < n; i++) {
    const p = i * 4
    const dr = rgba[p] - bgColor[0]
    const dg = rgba[p + 1] - bgColor[1]
    const db = rgba[p + 2] - bgColor[2]

    const proj = (dr * vr + dg * vg + db * vb) / vNormSq
    const a = clamp01(proj)
    ink[i] = a

    // Orthogonal residual from the bg->fg line segment
    const rr = dr - a * vr
    const rg = dg - a * vg
    const rb = db - a * vb
    const dev = Math.sqrt(rr * rr + rg * rg + rb * rb) / 255

    totalDev += dev
    if (dev > 0.16) highDevCount++
    if (a > 0.92) saturatedCount++
    if (a > 0.04) inkActiveCount++
  }

  const colorDeviation = totalDev / Math.max(1, n)
  const highDevRatio = highDevCount / Math.max(1, n)
  const satRatio = saturatedCount / Math.max(1, n)

  let unrecoverableWarning: string | null = null
  if (highDevRatio > 0.25 || colorDeviation > 0.14) {
    unrecoverableWarning =
      '检测到明显偏离气泡底色/文字色的异常色块（疑似微信花纹马赛克或彩色涂抹），原始文字信息可能已被完全覆盖。'
  } else if (satRatio > 0.55) {
    unrecoverableWarning =
      '检测到超过半数区域为高饱和纯色涂抹（如实心黑条），底层的像素信息已永久丢失，无法还原。'
  } else if (inkActiveCount < Math.max(8, n * 0.004)) {
    unrecoverableWarning = '选区内几乎未检测到文字墨水像素，请调整选区框或气泡配色模式。'
  }

  return { ink, colorDeviation, unrecoverableWarning }
}

/**
 * Score a 1D edge energy array for periodicity B and phase offset using the
 * margin-invariant excess captured energy ratio: (E_on / E_total) - (1 / B).
 *
 * Why this peaks strictly at the true fundamental period B:
 * - True B captures ~100% of edge energy -> score ≈ 1 - 1/B.
 * - Sub-harmonic B/2 also captures ~100%, but pays higher baseline 2/B -> strictly lower.
 * - Harmonic 2B drops ~50% of true grid lines into off-grid -> score ≈ 0.5 - 1/(2B) << 1 - 1/B.
 * - Empty padding margins contribute 0 to both numerator and denominator (zero margin bias).
 */
function scoreAxisPeriod(
  edge: Float64Array,
  len: number,
  B: number,
): { bestOffset: number; score: number; capturedRatio: number } {
  let totalEnergy = 0
  const phaseSums = new Float64Array(B)

  for (let i = 1; i < len; i++) {
    const e = edge[i]
    totalEnergy += e
    phaseSums[i % B] += e
  }

  if (totalEnergy <= 1e-9) {
    return { bestOffset: 0, score: 0, capturedRatio: 0 }
  }

  let bestOffset = 0
  let bestCaptured = 0
  for (let o = 0; o < B; o++) {
    const ratio = phaseSums[o] / totalEnergy
    if (ratio > bestCaptured) {
      bestCaptured = ratio
      bestOffset = o
    }
  }

  const score = bestCaptured - 1 / B
  return { bestOffset, score, capturedRatio: bestCaptured }
}

/**
 * Detect mosaic block size B (in [3, 20]) and phase offsets (offsetX, offsetY)
 * directly from RGB gradients using excess captured edge energy maximization.
 */
export function detectMosaicGridParams(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  minB = 3,
  maxB = 20,
): { blockSize: number; offsetX: number; offsetY: number; confidence: number } {
  const edgeX = new Float64Array(width)
  const edgeY = new Float64Array(height)

  // Horizontal gradient energy at column x: |I(x, y) - I(x-1, y)|
  for (let y = 0; y < height; y++) {
    const rowOff = y * width * 4
    for (let x = 1; x < width; x++) {
      const i = rowOff + x * 4
      const prev = i - 4
      const d =
        Math.abs(rgba[i] - rgba[prev]) +
        Math.abs(rgba[i + 1] - rgba[prev + 1]) +
        Math.abs(rgba[i + 2] - rgba[prev + 2])
      edgeX[x] += d
    }
  }

  // Vertical gradient energy at row y: |I(x, y) - I(x, y-1)|
  for (let y = 1; y < height; y++) {
    const rowOff = y * width * 4
    const prevRowOff = (y - 1) * width * 4
    let sum = 0
    for (let x = 0; x < width; x++) {
      const i = rowOff + x * 4
      const prev = prevRowOff + x * 4
      sum +=
        Math.abs(rgba[i] - rgba[prev]) +
        Math.abs(rgba[i + 1] - rgba[prev + 1]) +
        Math.abs(rgba[i + 2] - rgba[prev + 2])
    }
    edgeY[y] = sum
  }

  const upperB = Math.min(maxB, Math.floor(Math.min(width, height) / 2))
  let bestB = 8
  let bestOx = 0
  let bestOy = 0
  let bestJointScore = -Infinity
  let bestConfidence = 0

  for (let B = minB; B <= upperB; B++) {
    const sx = scoreAxisPeriod(edgeX, width, B)
    const sy = scoreAxisPeriod(edgeY, height, B)
    // Require both axes to explain mosaic edges well; penalize harmonics strongly
    const joint = sx.score + sy.score
    if (joint > bestJointScore) {
      bestJointScore = joint
      bestB = B
      bestOx = sx.bestOffset
      bestOy = sy.bestOffset
      bestConfidence = Math.max(0, Math.min(1, joint * 0.5 / (1 - 1 / B)))
    }
  }

  return {
    blockSize: bestB,
    offsetX: bestOx,
    offsetY: bestOy,
    confidence: clamp01(bestConfidence),
  }
}

/**
 * Average 1D ink density into full B x B mosaic blocks starting at (offsetX, offsetY).
 */
export function buildInkBlockGrid(
  ink: Float32Array,
  width: number,
  height: number,
  blockSize: number,
  offsetX: number,
  offsetY: number,
): { cols: number; rows: number; inkGrid: Float32Array; inkBounds: Rect } {
  const B = Math.max(1, Math.round(blockSize))
  const ox = ((Math.round(offsetX) % B) + B) % B
  const oy = ((Math.round(offsetY) % B) + B) % B

  const cols = Math.max(1, Math.floor((width - ox) / B))
  const rows = Math.max(1, Math.floor((height - oy) / B))
  const inkGrid = new Float32Array(rows * cols)
  const invArea = 1 / (B * B)

  let minC = cols
  let maxC = -1
  let minR = rows
  let maxR = -1

  for (let r = 0; r < rows; r++) {
    const py0 = oy + r * B
    for (let c = 0; c < cols; c++) {
      const px0 = ox + c * B
      let sum = 0
      for (let dy = 0; dy < B; dy++) {
        const rowBase = (py0 + dy) * width + px0
        for (let dx = 0; dx < B; dx++) {
          sum += ink[rowBase + dx]
        }
      }
      const val = sum * invArea
      inkGrid[r * cols + c] = val
      if (val > 0.035) {
        if (c < minC) minC = c
        if (c > maxC) maxC = c
        if (r < minR) minR = r
        if (r > maxR) maxR = r
      }
    }
  }

  // Fallback bounds if almost empty
  if (maxC < minC || maxR < minR) {
    return {
      cols,
      rows,
      inkGrid,
      inkBounds: { x: ox, y: oy, w: cols * B, h: rows * B },
    }
  }

  const inkBounds: Rect = {
    x: ox + minC * B,
    y: oy + minR * B,
    w: (maxC - minC + 1) * B,
    h: (maxR - minR + 1) * B,
  }

  return { cols, rows, inkGrid, inkBounds }
}

/**
 * Full ROI analysis pipeline: bubble colors -> 1D ink -> grid detection -> block grid.
 */
export function analyzeMosaicRoi(
  roiImageData: ImageData,
  theme: BubbleTheme = 'auto',
  manualGrid?: { blockSize: number; offsetX: number; offsetY: number },
): GridInfo {
  const { data, width, height } = roiImageData
  const { bgColor, fgColor } = detectBubbleColors(data, width, height, theme)
  const { ink, colorDeviation, unrecoverableWarning } = extractInkDensity(
    data,
    width,
    height,
    bgColor,
    fgColor,
  )

  const detected = manualGrid
    ? { ...manualGrid, confidence: 1 }
    : detectMosaicGridParams(data, width, height)

  const { cols, rows, inkGrid, inkBounds } = buildInkBlockGrid(
    ink,
    width,
    height,
    detected.blockSize,
    detected.offsetX,
    detected.offsetY,
  )

  return {
    blockSize: detected.blockSize,
    offsetX: detected.offsetX,
    offsetY: detected.offsetY,
    confidence: detected.confidence,
    cols,
    rows,
    inkGrid,
    bgColor,
    fgColor,
    unrecoverableWarning,
    colorDeviation,
    inkBounds,
  }
}

/**
 * Crop a rectangle from a source HTMLCanvasElement / ImageData.
 */
export function cropImageData(source: ImageData, rect: Rect): ImageData {
  const x0 = Math.max(0, Math.min(source.width - 1, Math.round(rect.x)))
  const y0 = Math.max(0, Math.min(source.height - 1, Math.round(rect.y)))
  const w = Math.max(1, Math.min(source.width - x0, Math.round(rect.w)))
  const h = Math.max(1, Math.min(source.height - y0, Math.round(rect.h)))
  const out = new Uint8ClampedArray(w * h * 4)

  for (let y = 0; y < h; y++) {
    const srcStart = ((y0 + y) * source.width + x0) * 4
    const dstStart = y * w * 4
    out.set(source.data.subarray(srcStart, srcStart + w * 4), dstStart)
  }

  return typeof ImageData !== 'undefined'
    ? new ImageData(out, w, h)
    : ({ data: out, width: w, height: h } as ImageData)
}

/**
 * Estimate initial text layout (fontSize, textX, baselineY, targetEndX) from ink bounds.
 */
export function estimateTextLayout(grid: GridInfo): {
  fontSize: number
  textX: number
  baselineY: number
  targetEndX: number
} {
  const { inkBounds, blockSize } = grid
  // Typical CJK/digit ink vertical span covers ~0.95 of fontSize plus up to ~0.7*B mosaic spillover
  const estFontSize = Math.max(
    14,
    Math.min(48, Math.round(inkBounds.h - blockSize * 0.45)),
  )
  // True first ink pixel lies in [inkBounds.x, inkBounds.x + B - 1]; midpoint minimizes max error to ±B/2
  const textX = Math.round(inkBounds.x + blockSize * 0.45)
  const baselineY = Math.round(inkBounds.y + inkBounds.h - blockSize * 0.45 - estFontSize * 0.08)
  const targetEndX = Math.round(inkBounds.x + inkBounds.w - blockSize * 0.45)

  return { fontSize: estFontSize, textX, baselineY, targetEndX }
}

/**
 * Measure exact unmasked reference text height/baseline from a cropped clear-text ROI.
 */
export function calibrateFromClearReference(
  refImageData: ImageData,
  theme: BubbleTheme = 'auto',
): { fontSize: number; inkHeight: number } {
  const { bgColor, fgColor } = detectBubbleColors(
    refImageData.data,
    refImageData.width,
    refImageData.height,
    theme,
  )
  const { ink } = extractInkDensity(
    refImageData.data,
    refImageData.width,
    refImageData.height,
    bgColor,
    fgColor,
  )

  let minY = refImageData.height
  let maxY = -1
  for (let y = 0; y < refImageData.height; y++) {
    let rowMax = 0
    for (let x = 0; x < refImageData.width; x++) {
      const v = ink[y * refImageData.width + x]
      if (v > rowMax) rowMax = v
    }
    if (rowMax > 0.25) {
      if (y < minY) minY = y
      if (y > maxY) maxY = y
    }
  }

  const inkHeight = maxY >= minY ? maxY - minY + 1 : 24
  // For PingFang SC / Noto Sans SC, full CJK glyph ink height is ~0.88 * fontSize
  const fontSize = Math.max(12, Math.min(64, Math.round(inkHeight / 0.88)))
  return { fontSize, inkHeight }
}
