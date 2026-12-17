import {
  analyzeMosaicRoi,
  cropImageData,
  estimateTextLayout,
} from './imageAnalysis'
import type { BubbleTheme, GridInfo, Rect } from './types'

export interface DetectedMosaicRegion {
  id: string
  index: number
  roi: Rect
  gridInfo: GridInfo
  /** Estimated layout parameters relative to roi */
  layout: {
    fontSize: number
    textX: number
    baselineY: number
    targetEndX: number
  }
  /** Whether fontSize came from clear-text auto calibration on the same screenshot */
  fontCalibratedFromClearText: boolean
}

export interface AutoDetectionReport {
  regions: DetectedMosaicRegion[]
  /** Automatically measured fontSize from unmasked clear text lines (null if none found) */
  detectedClearFontSize: number | null
  clearLinesSampled: number
  /** Dominant mosaic block size detected globally */
  dominantBlockSize: number | null
  elapsedMs: number
}

/**
 * Compute pixel-wise L1 RGB difference between two pixel offsets in RGBA array.
 */
function rgbL1(data: Uint8ClampedArray, i1: number, i2: number): number {
  return (
    Math.abs(data[i1] - data[i2]) +
    Math.abs(data[i1 + 1] - data[i2 + 1]) +
    Math.abs(data[i1 + 2] - data[i2 + 2])
  )
}

/**
 * Step 1: Compute bounded horizontal and vertical flat run lengths across the image.
 * A pixel inside a B x B mosaic block sits inside a flat run of length B (or k*B)
 * bounded by sharp step edges, whereas crisp text has runs <= 3px and empty background
 * has runs >> 24px.
 */
function computeFlatRunLengths(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  flatTol = 20,
  jumpTol = 24,
  minB = 4,
  maxB = 22,
): {
  runW: Uint8Array
  runH: Uint8Array
  edgeMask: Uint8Array
  dominantB: number | null
} {
  const n = width * height
  const runW = new Uint8Array(n)
  const runH = new Uint8Array(n)
  const edgeMask = new Uint8Array(n)

  // Horizontal flat runs
  for (let y = 0; y < height; y++) {
    const rowPix = y * width
    let x = 0
    while (x < width) {
      let end = x + 1
      while (end < width && rgbL1(rgba, (rowPix + end) * 4, (rowPix + end - 1) * 4) <= flatTol) {
        end++
      }
      const len = end - x
      const leftJump =
        x > 0 && rgbL1(rgba, (rowPix + x) * 4, (rowPix + x - 1) * 4) >= jumpTol
      const rightJump =
        end < width && rgbL1(rgba, (rowPix + end) * 4, (rowPix + end - 1) * 4) >= jumpTol

      if (len >= minB && len <= maxB * 2 && (leftJump || rightJump)) {
        const clamped = Math.min(255, len)
        for (let k = x; k < end; k++) {
          runW[rowPix + k] = clamped
        }
        if (leftJump) edgeMask[rowPix + x] |= 1
        if (rightJump) edgeMask[rowPix + end - 1] |= 1
      }
      x = end
    }
  }

  // Vertical flat runs
  for (let x = 0; x < width; x++) {
    let y = 0
    while (y < height) {
      let end = y + 1
      while (
        end < height &&
        rgbL1(rgba, (end * width + x) * 4, ((end - 1) * width + x) * 4) <= flatTol
      ) {
        end++
      }
      const len = end - y
      const topJump =
        y > 0 && rgbL1(rgba, (y * width + x) * 4, ((y - 1) * width + x) * 4) >= jumpTol
      const botJump =
        end < height &&
        rgbL1(rgba, (end * width + x) * 4, ((end - 1) * width + x) * 4) >= jumpTol

      if (len >= minB && len <= maxB * 2 && (topJump || botJump)) {
        const clamped = Math.min(255, len)
        for (let k = y; k < end; k++) {
          runH[k * width + x] = clamped
        }
        if (topJump) edgeMask[y * width + x] |= 2
        if (botJump) edgeMask[(end - 1) * width + x] |= 2
      }
      y = end
    }
  }

  // Vote for dominant block size B from square-ish tiles (runW ≈ runH, or 2:1 adjacent same-color tiles)
  const votes = new Float64Array(maxB + 2)
  for (let i = 0; i < n; i++) {
    const rw = runW[i]
    const rh = runH[i]
    if (rw < minB || rh < minB) continue

    const lo = rw < rh ? rw : rh
    const hi = rw < rh ? rh : rw
    if (lo > maxB) continue

    if (hi - lo <= 1) {
      // Strong square tile vote
      votes[lo] += 2.0
    } else if (hi <= lo * 2 + 1 && hi >= lo * 2 - 1) {
      // Adjacent two-block flat tile vote
      votes[lo] += 0.8
    }
  }

  let bestB: number | null = null
  let bestVotes = 0
  for (let b = minB; b <= maxB; b++) {
    // Pool small ±1 jitter lightly to stay robust under JPEG artifacts, while preferring exact peak
    const score = votes[b] + 0.15 * (votes[b - 1] + votes[b + 1])
    if (score > bestVotes && votes[b] >= b * b * 3) {
      bestVotes = score
      bestB = b
    }
  }

  return { runW, runH, edgeMask, dominantB: bestB }
}

/**
 * Build a coarse binary mask (downsampled by `cell` pixels) of mosaic-active regions,
 * apply morphological closing/dilation to connect characters & words on the same line,
 * and return bounding boxes in full pixel coordinates.
 */
function extractCandidateBoxes(
  runW: Uint8Array,
  runH: Uint8Array,
  width: number,
  height: number,
  B: number,
): Rect[] {
  const cell = Math.max(2, Math.floor(B / 2))
  const gw = Math.ceil(width / cell)
  const gh = Math.ceil(height / cell)
  const rawMask = new Uint8Array(gw * gh)

  // Mark coarse cells that contain square-ish mosaic tiles compatible with B
  for (let y = 0; y < height; y++) {
    const gy = Math.floor(y / cell)
    const rowOff = y * width
    for (let x = 0; x < width; x++) {
      const rw = runW[rowOff + x]
      const rh = runH[rowOff + x]
      if (rw === 0 || rh === 0) continue

      const wMatch =
        Math.abs(rw - B) <= 1 || Math.abs(rw - 2 * B) <= 1
      const hMatch =
        Math.abs(rh - B) <= 1 || Math.abs(rh - 2 * B) <= 1

      if (wMatch && hMatch && (Math.abs(rw - B) <= 1 || Math.abs(rh - B) <= 1)) {
        rawMask[gy * gw + Math.floor(x / cell)] = 1
      }
    }
  }

  // Horizontal dilation (bridges spaces between words inside the same line)
  // and small vertical dilation (connects top/bottom rows of the same glyph)
  const dilX = Math.max(2, Math.ceil((B * 1.8) / cell))
  const dilY = Math.max(1, Math.ceil((B * 0.55) / cell))
  const tempMask = new Uint8Array(gw * gh)
  const dilated = new Uint8Array(gw * gh)

  for (let y = 0; y < gh; y++) {
    const base = y * gw
    let lastOne = -999999
    for (let x = 0; x < gw; x++) {
      if (rawMask[base + x]) lastOne = x
      if (x - lastOne <= dilX) tempMask[base + x] = 1
    }
    lastOne = 999999
    for (let x = gw - 1; x >= 0; x--) {
      if (rawMask[base + x]) lastOne = x
      if (lastOne - x <= dilX) tempMask[base + x] = 1
    }
  }

  for (let x = 0; x < gw; x++) {
    let lastOne = -999999
    for (let y = 0; y < gh; y++) {
      if (tempMask[y * gw + x]) lastOne = y
      if (y - lastOne <= dilY) dilated[y * gw + x] = 1
    }
    lastOne = 999999
    for (let y = gh - 1; y >= 0; y--) {
      if (tempMask[y * gw + x]) lastOne = y
      if (lastOne - y <= dilY) dilated[y * gw + x] = 1
    }
  }

  // Connected component labeling (4-connected BFS)
  const visited = new Uint8Array(gw * gh)
  const boxes: Rect[] = []
  const queue = new Int32Array(gw * gh)

  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      const start = y * gw + x
      if (!dilated[start] || visited[start]) continue

      let head = 0
      let tail = 0
      queue[tail++] = start
      visited[start] = 1

      let minX = x
      let maxX = x
      let minY = y
      let maxY = y
      let rawHits = 0

      while (head < tail) {
        const cur = queue[head++]
        const cx = cur % gw
        const cy = (cur - cx) / gw
        if (rawMask[cur]) rawHits++
        if (cx < minX) minX = cx
        if (cx > maxX) maxX = cx
        if (cy < minY) minY = cy
        if (cy > maxY) maxY = cy

        if (cx > 0 && dilated[cur - 1] && !visited[cur - 1]) {
          visited[cur - 1] = 1
          queue[tail++] = cur - 1
        }
        if (cx + 1 < gw && dilated[cur + 1] && !visited[cur + 1]) {
          visited[cur + 1] = 1
          queue[tail++] = cur + 1
        }
        if (cy > 0 && dilated[cur - gw] && !visited[cur - gw]) {
          visited[cur - gw] = 1
          queue[tail++] = cur - gw
        }
        if (cy + 1 < gh && dilated[cur + gw] && !visited[cur + gw]) {
          visited[cur + gw] = 1
          queue[tail++] = cur + gw
        }
      }

      // Trim dilation halo back to tight raw pixel extent + clean bubble margin
      const rawPxW = (maxX - minX + 1) * cell
      const rawPxH = (maxY - minY + 1) * cell
      if (rawHits < 4 || rawPxW < B * 2.5 || rawPxH < B * 1.5) continue

      const trimX = Math.max(0, dilX * cell - Math.round(B * 0.9))
      const trimY = Math.max(0, dilY * cell - Math.round(B * 0.8))

      const rx = Math.max(0, minX * cell + trimX)
      const ry = Math.max(0, minY * cell + trimY)
      const rx2 = Math.min(width, (maxX + 1) * cell - trimX)
      const ry2 = Math.min(height, (maxY + 1) * cell - trimY)

      if (rx2 - rx >= B * 2 && ry2 - ry >= B * 1.5) {
        boxes.push({ x: rx, y: ry, w: rx2 - rx, h: ry2 - ry })
      }
    }
  }

  return boxes
}

/**
 * Expand a tight mosaic bounding box slightly inside its uniform chat bubble background
 * so we capture clean bubble padding without spilling into the outer chat background.
 */
function expandBoxInsideBubble(
  imageData: ImageData,
  box: Rect,
  B: number,
): Rect {
  const { data, width, height } = imageData
  const maxPadX = Math.max(10, Math.round(B * 1.4))
  const maxPadY = Math.max(8, Math.round(B * 1.2))

  // Estimate dominant bubble background color from bright/mode pixels on the box perimeter
  const samples: Array<[number, number, number]> = []
  const x0 = Math.max(0, Math.round(box.x))
  const y0 = Math.max(0, Math.round(box.y))
  const x1 = Math.min(width - 1, Math.round(box.x + box.w - 1))
  const y1 = Math.min(height - 1, Math.round(box.y + box.h - 1))

  for (let x = x0; x <= x1; x += 2) {
    const iTop = (y0 * width + x) * 4
    const iBot = (y1 * width + x) * 4
    samples.push([data[iTop], data[iTop + 1], data[iTop + 2]])
    samples.push([data[iBot], data[iBot + 1], data[iBot + 2]])
  }
  for (let y = y0; y <= y1; y += 2) {
    const iL = (y * width + x0) * 4
    const iR = (y * width + x1) * 4
    samples.push([data[iL], data[iL + 1], data[iL + 2]])
    samples.push([data[iR], data[iR + 1], data[iR + 2]])
  }

  if (samples.length === 0) return box
  // Quantize to 16-level bins to find the dominant bubble color
  const bins = new Map<string, { count: number; r: number; g: number; b: number }>()
  for (const [r, g, b] of samples) {
    const key = `${r >> 4},${g >> 4},${b >> 4}`
    const cur = bins.get(key)
    if (cur) {
      cur.count++
      cur.r += r
      cur.g += g
      cur.b += b
    } else {
      bins.set(key, { count: 1, r, g, b })
    }
  }
  let bestBin = { count: 0, r: 255, g: 255, b: 255 }
  for (const v of bins.values()) {
    if (v.count > bestBin.count) bestBin = v
  }
  const bgR = bestBin.r / Math.max(1, bestBin.count)
  const bgG = bestBin.g / Math.max(1, bestBin.count)
  const bgB = bestBin.b / Math.max(1, bestBin.count)

  const matchesBg = (x: number, y: number) => {
    const idx = (y * width + x) * 4
    return (
      Math.abs(data[idx] - bgR) +
        Math.abs(data[idx + 1] - bgG) +
        Math.abs(data[idx + 2] - bgB) <
      42
    )
  }

  const lineRatioMatchesBg = (fixed: number, start: number, end: number, isRow: boolean) => {
    let ok = 0
    let total = 0
    for (let t = start; t <= end; t += 2) {
      total++
      if (isRow ? matchesBg(t, fixed) : matchesBg(fixed, t)) ok++
    }
    return total > 0 && ok / total >= 0.72
  }

  let nx0 = x0
  let nx1 = x1
  let ny0 = y0
  let ny1 = y1

  for (let step = 0; step < maxPadX && nx0 > 0; step++) {
    if (lineRatioMatchesBg(nx0 - 1, ny0, ny1, false)) nx0--
    else break
  }
  for (let step = 0; step < maxPadX && nx1 < width - 1; step++) {
    if (lineRatioMatchesBg(nx1 + 1, ny0, ny1, false)) nx1++
    else break
  }
  for (let step = 0; step < maxPadY && ny0 > 0; step++) {
    if (lineRatioMatchesBg(ny0 - 1, nx0, nx1, true)) ny0--
    else break
  }
  for (let step = 0; step < maxPadY && ny1 < height - 1; step++) {
    if (lineRatioMatchesBg(ny1 + 1, nx0, nx1, true)) ny1++
    else break
  }

  return {
    x: nx0,
    y: ny0,
    w: nx1 - nx0 + 1,
    h: ny1 - ny0 + 1,
  }
}

/**
 * Split a tall mosaic ROI into individual single-line ROIs if it contains multiple lines of text.
 */
function splitMultiLineRoi(
  roi: Rect,
  gridInfo: GridInfo,
): Rect[] {
  const { rows, cols, inkGrid, blockSize: B, offsetY } = gridInfo
  // Only split if ROI is tall enough to potentially hold >= 2 lines
  if (rows * B < 64) return [roi]

  const rowMax = new Float32Array(rows)
  for (let r = 0; r < rows; r++) {
    let m = 0
    for (let c = 0; c < cols; c++) {
      const v = inkGrid[r * cols + c]
      if (v > m) m = v
    }
    rowMax[r] = m
  }

  // Find active row bands separated by empty valleys
  const bands: Array<{ r0: number; r1: number }> = []
  let inBand = false
  let startR = 0
  for (let r = 0; r < rows; r++) {
    if (rowMax[r] > 0.045) {
      if (!inBand) {
        inBand = true
        startR = r
      }
    } else if (inBand) {
      bands.push({ r0: startR, r1: r - 1 })
      inBand = false
    }
  }
  if (inBand) bands.push({ r0: startR, r1: rows - 1 })

  if (bands.length <= 1) return [roi]

  const pad = Math.max(6, Math.round(B * 0.9))
  return bands
    .filter((b) => (b.r1 - b.r0 + 1) * B >= Math.max(14, B * 1.5))
    .map((b) => {
      const y0 = Math.max(roi.y, roi.y + offsetY + b.r0 * B - pad)
      const y1 = Math.min(roi.y + roi.h, roi.y + offsetY + (b.r1 + 1) * B + pad)
      return {
        x: roi.x,
        y: Math.round(y0),
        w: roi.w,
        h: Math.max(B * 2, Math.round(y1 - y0)),
      }
    })
}

/**
 * Automatically detect unmasked clear text lines elsewhere in the screenshot
 * (excluding detected mosaic boxes and header/avatar edges) to measure exact fontSize.
 */
export function detectClearTextFontSize(
  imageData: ImageData,
  excludeBoxes: Rect[],
): { fontSize: number | null; linesSampled: number } {
  const { data, width, height } = imageData

  const isExcluded = (x: number, y: number) => {
    for (const box of excludeBoxes) {
      if (
        x >= box.x - 8 &&
        x <= box.x + box.w + 8 &&
        y >= box.y - 8 &&
        y <= box.y + box.h + 8
      ) {
        return true
      }
    }
    return false
  }

  // Focus on chat message area (exclude top app bar and far-left/right avatar columns)
  const scanX0 = Math.round(width * 0.14)
  const scanX1 = Math.round(width * 0.86)
  const scanY0 = Math.min(Math.round(height * 0.16), 54)
  const scanY1 = height - 8
  if (scanX1 <= scanX0 + 20 || scanY1 <= scanY0 + 16) {
    return { fontSize: null, linesSampled: 0 }
  }

  // For each row y, count high-frequency crisp stroke transitions (narrow 1-3px dark-on-light or light-on-dark strokes)
  const rowCrispScore = new Int32Array(height)

  for (let y = scanY0; y < scanY1; y++) {
    let transitions = 0
    for (let x = scanX0 + 1; x < scanX1 - 1; x++) {
      if (isExcluded(x, y)) continue
      const dLeft = rgbL1(data, (y * width + x) * 4, (y * width + x - 1) * 4)
      if (dLeft > 90) {
        // Confirm it's a sharp glyph stroke, not a single long bubble border
        const dRight = rgbL1(data, (y * width + x + 1) * 4, (y * width + x) * 4)
        const dNext =
          x + 3 < scanX1 ? rgbL1(data, (y * width + x + 3) * 4, (y * width + x) * 4) : 0
        if (dRight > 40 || dNext > 60) {
          transitions++
        }
      }
    }
    rowCrispScore[y] = transitions
  }

  // Extract contiguous vertical bands of crisp text rows
  const heights: number[] = []
  let inLine = false
  let yStart = 0
  let peakTrans = 0

  for (let y = scanY0; y < scanY1; y++) {
    const score = rowCrispScore[y]
    if (score >= 6) {
      if (!inLine) {
        inLine = true
        yStart = y
        peakTrans = score
      } else if (score > peakTrans) {
        peakTrans = score
      }
    } else if (inLine) {
      const h = y - yStart
      if (h >= 12 && h <= 52 && peakTrans >= 10) {
        heights.push(h)
      }
      inLine = false
    }
  }

  if (heights.length === 0) {
    return { fontSize: null, linesSampled: 0 }
  }

  heights.sort((a, b) => a - b)
  const medianH = heights[Math.floor(heights.length / 2)]
  // Standard PingFang SC / Noto Sans SC ink height ≈ 0.88 * fontSize
  const fontSize = Math.max(14, Math.min(56, Math.round(medianH / 0.88)))
  return { fontSize, linesSampled: heights.length }
}

/**
 * Full zero-selection automatic detection pipeline:
 * 1. Scans entire screenshot for flat-tiled mosaic regions (detects dominant B).
 * 2. Extracts connected components, expands inside bubbles, splits multi-line regions.
 * 3. Validates each region with exact periodicity detection (filters out avatars/UI chrome).
 * 4. Auto-calibrates fontSize from unmasked clear text elsewhere in the screenshot.
 */
export function autoDetectMosaics(
  imageData: ImageData,
  theme: BubbleTheme = 'auto',
): AutoDetectionReport {
  const t0 = performance.now()
  const { data, width, height } = imageData

  // Step 1: Detect flat runs & dominant mosaic block size
  let { runW, runH, dominantB } = computeFlatRunLengths(data, width, height)

  // Fallback for heavily compressed JPEG screenshots where flatTol=20 is slightly tight
  if (dominantB === null) {
    const retry = computeFlatRunLengths(data, width, height, 34, 28)
    runW = retry.runW
    runH = retry.runH
    dominantB = retry.dominantB
  }

  const candidateBoxes: Rect[] = []
  if (dominantB !== null) {
    const rawBoxes = extractCandidateBoxes(runW, runH, width, height, dominantB)
    for (const raw of rawBoxes) {
      const expanded = expandBoxInsideBubble(imageData, raw, dominantB)
      candidateBoxes.push(expanded)
    }
  }

  // Fallback if the user uploaded a tightly cropped image that is ITSELF a mosaic
  if (candidateBoxes.length === 0) {
    const wholeGrid = analyzeMosaicRoi(imageData, theme)
    if (wholeGrid.confidence >= 0.45 && !wholeGrid.unrecoverableWarning) {
      dominantB = wholeGrid.blockSize
      candidateBoxes.push({ x: 0, y: 0, w: width, h: height })
    }
  }

  // Validate periodicity & split multi-line boxes
  const verifiedRois: Array<{ roi: Rect; gridInfo: GridInfo }> = []
  for (const box of candidateBoxes) {
    const cropped = cropImageData(imageData, box)
    const initialGrid = analyzeMosaicRoi(cropped, theme)
    // Reject non-mosaic UI chrome / avatars unless periodicity confidence is genuinely mosaic-like
    if (initialGrid.confidence < 0.42 && candidateBoxes.length > 1) {
      continue
    }

    const lineBoxes = splitMultiLineRoi(box, initialGrid)
    for (const lb of lineBoxes) {
      const lCrop = cropImageData(imageData, lb)
      const lGrid = analyzeMosaicRoi(lCrop, theme)
      if (lGrid.confidence < 0.35 && candidateBoxes.length > 1) continue
      verifiedRois.push({ roi: lb, gridInfo: lGrid })
    }
  }

  // Sort detected regions naturally top-to-bottom, left-to-right
  verifiedRois.sort((a, b) =>
    Math.abs(a.roi.y - b.roi.y) > 16 ? a.roi.y - b.roi.y : a.roi.x - b.roi.x,
  )

  // Step 4: Auto-calibrate font size from unmasked clear text elsewhere in the image
  const { fontSize: clearFontSize, linesSampled } = detectClearTextFontSize(
    imageData,
    verifiedRois.map((v) => v.roi),
  )

  const regions: DetectedMosaicRegion[] = verifiedRois.map((item, idx) => {
    const est = estimateTextLayout(item.gridInfo)
    const usedFontSize = clearFontSize ?? est.fontSize
    // Re-refine baselineY slightly when clearFontSize is available
    const baselineY = clearFontSize
      ? Math.round(
          item.gridInfo.inkBounds.y +
            item.gridInfo.inkBounds.h -
            item.gridInfo.blockSize * 0.35 -
            clearFontSize * 0.08,
        )
      : est.baselineY

    return {
      id: `mosaic-${idx + 1}`,
      index: idx + 1,
      roi: item.roi,
      gridInfo: item.gridInfo,
      layout: {
        fontSize: usedFontSize,
        textX: est.textX,
        baselineY,
        targetEndX: est.targetEndX,
      },
      fontCalibratedFromClearText: clearFontSize !== null,
    }
  })

  return {
    regions,
    detectedClearFontSize: clearFontSize,
    clearLinesSampled: linesSampled,
    dominantBlockSize: dominantB,
    elapsedMs: Math.round(performance.now() - t0),
  }
}
