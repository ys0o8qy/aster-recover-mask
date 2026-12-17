import type { BubbleTheme, GridInfo, MosaicSamplingMode, RGB, Rect } from './types'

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
 * Score a 1D edge energy array for a (possibly fractional!) periodicity B and phase offset.
 * Uses margin-invariant excess captured energy ratio: (E_on / E_total) - (effectiveWidth / B).
 *
 * Supports both exact sharp integer grids (radius=0) and resized/JPEG-blurred fractional grids
 * where a sharp block boundary spreads across 1-2 adjacent pixels.
 */
function scoreFractionalAxisPeriod(
  edge: Float64Array,
  len: number,
  B: number,
  blurRadius = 0,
): { bestOffset: number; score: number; capturedRatio: number } {
  let totalEnergy = 0
  for (let i = 1; i < len; i++) totalEnergy += edge[i]
  if (totalEnergy <= 1e-9) {
    return { bestOffset: 0, score: 0, capturedRatio: 0 }
  }

  // Integer fast path when B is an exact integer and blurRadius === 0
  const isInt = Math.abs(B - Math.round(B)) < 1e-4
  const stepOff = isInt && blurRadius === 0 ? 1 : 0.5
  const nOff = Math.max(2, Math.ceil(B / stepOff))
  const baselineFrac = Math.min(0.95, (1 + blurRadius * 1.4) / B)

  let bestOffset = 0
  let bestCaptured = 0

  for (let oi = 0; oi < nOff; oi++) {
    const off = oi * stepOff
    if (off >= B) break
    let onSum = 0
    let k = 0
    while (true) {
      const pos = Math.round(off + k * B)
      if (pos >= len) break
      if (pos >= 1) {
        onSum += edge[pos]
        if (blurRadius > 0) {
          // Include subtle resized-edge bleed at pos-1 and pos+1 with reduced weight
          if (pos - 1 >= 1) onSum += 0.35 * edge[pos - 1]
          if (pos + 1 < len) onSum += 0.35 * edge[pos + 1]
        }
      }
      k++
    }
    const ratio = Math.min(1, onSum / totalEnergy)
    if (ratio > bestCaptured) {
      bestCaptured = ratio
      bestOffset = off
    }
  }

  const score = bestCaptured - baselineFrac
  return { bestOffset, score, capturedRatio: bestCaptured }
}

/**
 * Detect mosaic block size B (supports BOTH exact integers AND fractional pitches like 10.42px
 * caused by screenshot resizing!) and phase offsets (offsetX, offsetY).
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

  for (let y = 0; y < height; y++) {
    const rowOff = y * width * 4
    for (let x = 1; x < width; x++) {
      const i = rowOff + x * 4
      const prev = i - 4
      edgeX[x] +=
        Math.abs(rgba[i] - rgba[prev]) +
        Math.abs(rgba[i + 1] - rgba[prev + 1]) +
        Math.abs(rgba[i + 2] - rgba[prev + 2])
    }
  }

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

  // Pass 1: Fast exact integer scan (handles unscaled screenshots with zero blur bias)
  let bestIntB = 8
  let bestIntOx = 0
  let bestIntOy = 0
  let bestIntScore = -Infinity
  let bestIntConf = 0

  for (let B = minB; B <= upperB; B++) {
    const sx = scoreFractionalAxisPeriod(edgeX, width, B, 0)
    const sy = scoreFractionalAxisPeriod(edgeY, height, B, 0)
    const joint = sx.score + sy.score
    if (joint > bestIntScore) {
      bestIntScore = joint
      bestIntB = B
      bestIntOx = sx.bestOffset
      bestIntOy = sy.bestOffset
      bestIntConf = Math.max(0, Math.min(1, (joint * 0.5) / (1 - 1 / B)))
    }
  }

  // If crisp integer grid already explains > 72% of edges cleanly, lock exact integer immediately
  if (bestIntConf >= 0.72) {
    return {
      blockSize: bestIntB,
      offsetX: Math.round(bestIntOx),
      offsetY: Math.round(bestIntOy),
      confidence: clamp01(bestIntConf),
    }
  }

  // Pass 2: Fractional pitch scan (handles resized/compressed screenshots like B = 10.42px!)
  let bestFracB = bestIntB
  let bestFracOx = bestIntOx
  let bestFracOy = bestIntOy
  let bestFracScore = -Infinity

  // Coarse 0.25px sweep
  for (let b4 = minB * 4; b4 <= upperB * 4; b4++) {
    const B = b4 * 0.25
    const sx = scoreFractionalAxisPeriod(edgeX, width, B, 1)
    const sy = scoreFractionalAxisPeriod(edgeY, height, B, 1)
    const joint = sx.score + sy.score
    if (joint > bestFracScore) {
      bestFracScore = joint
      bestFracB = B
      bestFracOx = sx.bestOffset
      bestFracOy = sy.bestOffset
    }
  }

  // Fine 0.05px refinement around best coarse fractional B
  const fineMin = Math.max(minB, bestFracB - 0.35)
  const fineMax = Math.min(upperB, bestFracB + 0.35)
  for (let b20 = Math.round(fineMin * 20); b20 <= Math.round(fineMax * 20); b20++) {
    const B = b20 * 0.05
    const sx = scoreFractionalAxisPeriod(edgeX, width, B, 1)
    const sy = scoreFractionalAxisPeriod(edgeY, height, B, 1)
    const joint = sx.score + sy.score
    if (joint > bestFracScore) {
      bestFracScore = joint
      bestFracB = B
      bestFracOx = sx.bestOffset
      bestFracOy = sy.bestOffset
    }
  }

  // Snap to exact integer if within 0.08px of an integer and integer score is close
  const nearInt = Math.round(bestFracB)
  if (Math.abs(bestFracB - nearInt) <= 0.08) {
    bestFracB = nearInt
    bestFracOx = Math.round(bestFracOx) % nearInt
    bestFracOy = Math.round(bestFracOy) % nearInt
  } else {
    bestFracB = Math.round(bestFracB * 100) / 100
  }

  const fracConf = clamp01((bestFracScore * 0.5) / Math.max(0.2, 1 - 2.4 / bestFracB))

  // Pick whichever has higher confidence (prefer exact integer on ties)
  if (bestIntConf >= fracConf - 0.03) {
    return {
      blockSize: bestIntB,
      offsetX: Math.round(bestIntOx),
      offsetY: Math.round(bestIntOy),
      confidence: clamp01(bestIntConf),
    }
  }

  return {
    blockSize: bestFracB,
    offsetX: bestFracOx,
    offsetY: bestFracOy,
    confidence: fracConf,
  }
}

/**
 * Average 1D ink density into B x B mosaic blocks starting at (offsetX, offsetY).
 * Supports fractional B (e.g. 10.42px) and avoids resized boundary-bleed pixels by sampling
 * the clean interior core of each block.
 */
export function buildInkBlockGrid(
  ink: Float32Array,
  width: number,
  height: number,
  blockSize: number,
  offsetX: number,
  offsetY: number,
): { cols: number; rows: number; inkGrid: Float32Array; inkBounds: Rect; activeInkP95: number } {
  const B = Math.max(1, blockSize)
  const ox = ((offsetX % B) + B) % B
  const oy = ((offsetY % B) + B) % B

  const cols = Math.max(1, Math.floor((width - ox) / B))
  const rows = Math.max(1, Math.floor((height - oy) / B))
  const inkGrid = new Float32Array(rows * cols)
  const activeVals: number[] = []

  // Trim 1px inset for larger/fractional blocks to avoid JPEG/resizing bleed at block edges
  const inset = B >= 6 ? 1 : 0

  let minC = cols
  let maxC = -1
  let minR = rows
  let maxR = -1

  for (let r = 0; r < rows; r++) {
    const py0 = Math.max(0, Math.round(oy + r * B) + inset)
    const py1 = Math.min(height, Math.max(py0 + 1, Math.round(oy + (r + 1) * B) - inset))
    for (let c = 0; c < cols; c++) {
      const px0 = Math.max(0, Math.round(ox + c * B) + inset)
      const px1 = Math.min(width, Math.max(px0 + 1, Math.round(ox + (c + 1) * B) - inset))
      let sum = 0
      let cnt = 0
      for (let y = py0; y < py1; y++) {
        const rowBase = y * width
        for (let x = px0; x < px1; x++) {
          sum += ink[rowBase + x]
          cnt++
        }
      }
      const val = cnt > 0 ? sum / cnt : 0
      inkGrid[r * cols + c] = val
      if (val > 0.05) {
        activeVals.push(val)
      }
      if (val > 0.04) {
        if (c < minC) minC = c
        if (c > maxC) maxC = c
        if (r < minR) minR = r
        if (r > maxR) maxR = r
      }
    }
  }

  activeVals.sort((a, b) => a - b)
  const activeInkP95 =
    activeVals.length > 0
      ? activeVals[Math.min(activeVals.length - 1, Math.floor(activeVals.length * 0.95))]
      : 0

  if (maxC < minC || maxR < minR) {
    return {
      cols,
      rows,
      inkGrid,
      inkBounds: { x: ox, y: oy, w: cols * B, h: rows * B },
      activeInkP95,
    }
  }

  const inkBounds: Rect = {
    x: ox + minC * B,
    y: oy + minR * B,
    w: (maxC - minC + 1) * B,
    h: (maxR - minR + 1) * B,
  }

  return { cols, rows, inkGrid, inkBounds, activeInkP95 }
}

/**
 * Full ROI analysis pipeline: bubble colors -> 1D ink -> fractional grid detection
 * -> block grid -> automatic point-vs-box sampling operator classification.
 */
export function analyzeMosaicRoi(
  roiImageData: ImageData,
  theme: BubbleTheme = 'auto',
  manualGrid?: { blockSize: number; offsetX: number; offsetY: number },
  samplingModePref: MosaicSamplingMode = 'auto',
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

  const { cols, rows, inkGrid, inkBounds, activeInkP95 } = buildInkBlockGrid(
    ink,
    width,
    height,
    detected.blockSize,
    detected.offsetX,
    detected.offsetY,
  )

  // Point-sampled (WeChat native) mosaics exhibit high-density solid ink blocks (p95 > 0.68),
  // whereas full-area box-averaged mosaics average thin strokes with background (p95 <= 0.65).
  const samplingMode: 'point' | 'box' =
    samplingModePref === 'auto'
      ? activeInkP95 > 0.68 && detected.blockSize >= 5
        ? 'point'
        : 'box'
      : samplingModePref

  return {
    blockSize: detected.blockSize,
    offsetX: detected.offsetX,
    offsetY: detected.offsetY,
    confidence: detected.confidence,
    samplingMode,
    sampleTapU: 0.5,
    sampleTapV: 0.5,
    activeInkP95,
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
