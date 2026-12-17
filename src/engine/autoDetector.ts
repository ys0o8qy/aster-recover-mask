import {
  analyzeMosaicRoi,
  cropImageData,
  estimateTextLayout,
} from './imageAnalysis'
import type { BubbleTheme, GridInfo, MosaicSamplingMode, Rect } from './types'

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
 * Detect WeChat green bubbles (light #95EC69 or dark #3EB575) directly via color-region segmentation.
 * Handles multi-bubble and full-screen screenshots even when 100% of text is mosaicked
 * and block size B is fractional (after image scaling).
 */
function detectWeChatGreenBubbles(imageData: ImageData): Rect[] {
  const { data, width, height } = imageData
  const cell = 4
  const gw = Math.ceil(width / cell)
  const gh = Math.ceil(height / cell)
  const greenGrid = new Uint8Array(gw * gh)

  for (let gy = 0; gy < gh; gy++) {
    const py = Math.min(height - 1, gy * cell + 2)
    for (let gx = 0; gx < gw; gx++) {
      const px = Math.min(width - 1, gx * cell + 2)
      const i = (py * width + px) * 4
      const r = data[i]
      const g = data[i + 1]
      const b = data[i + 2]
      // Light WeChat green (~149,236,105 or JPEG-shifted ~160,235,165) or dark-mode green (~62,181,117)
      const isLightGreen = g > 175 && g - r >= 22 && g - b >= 14
      const isDarkGreen = g > 130 && g < 205 && g - r >= 45 && g - b >= 20
      if (isLightGreen || isDarkGreen) {
        greenGrid[gy * gw + gx] = 1
      }
    }
  }

  // Morphologically close small holes (dark mosaic blocks sitting inside a green bubble!)
  // Dilate by 4 cells (16px) then erode by 3 cells (12px)
  const dil = new Uint8Array(gw * gh)
  const closed = new Uint8Array(gw * gh)
  const rad = 3
  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      let found = 0
      for (let dy = -rad; dy <= rad && !found; dy++) {
        const ny = y + dy
        if (ny < 0 || ny >= gh) continue
        const row = ny * gw
        for (let dx = -rad; dx <= rad; dx++) {
          const nx = x + dx
          if (nx >= 0 && nx < gw && greenGrid[row + nx]) {
            found = 1
            break
          }
        }
      }
      dil[y * gw + x] = found
    }
  }

  const erodeRad = 2
  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      let all = 1
      for (let dy = -erodeRad; dy <= erodeRad && all; dy++) {
        const ny = y + dy
        if (ny < 0 || ny >= gh) {
          all = 0
          break
        }
        const row = ny * gw
        for (let dx = -erodeRad; dx <= erodeRad; dx++) {
          const nx = x + dx
          if (nx < 0 || nx >= gw || !dil[row + nx]) {
            all = 0
            break
          }
        }
      }
      closed[y * gw + x] = all
    }
  }

  // Connected components on closed green mask
  const visited = new Uint8Array(gw * gh)
  const queue = new Int32Array(gw * gh)
  const bubbles: Rect[] = []

  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      const start = y * gw + x
      if (!closed[start] || visited[start]) continue

      let head = 0
      let tail = 0
      queue[tail++] = start
      visited[start] = 1
      let minX = x
      let maxX = x
      let minY = y
      let maxY = y
      let greenHits = 0

      while (head < tail) {
        const cur = queue[head++]
        const cx = cur % gw
        const cy = (cur - cx) / gw
        if (greenGrid[cur]) greenHits++
        if (cx < minX) minX = cx
        if (cx > maxX) maxX = cx
        if (cy < minY) minY = cy
        if (cy > maxY) maxY = cy

        if (cx > 0 && closed[cur - 1] && !visited[cur - 1]) {
          visited[cur - 1] = 1
          queue[tail++] = cur - 1
        }
        if (cx + 1 < gw && closed[cur + 1] && !visited[cur + 1]) {
          visited[cur + 1] = 1
          queue[tail++] = cur + 1
        }
        if (cy > 0 && closed[cur - gw] && !visited[cur - gw]) {
          visited[cur - gw] = 1
          queue[tail++] = cur - gw
        }
        if (cy + 1 < gh && closed[cur + gw] && !visited[cur + gw]) {
          visited[cur + gw] = 1
          queue[tail++] = cur + gw
        }
      }

      const bx = minX * cell
      const by = minY * cell
      const bw = (maxX - minX + 1) * cell
      const bh = (maxY - minY + 1) * cell
      // Filter out tiny green avatars (square ~40-52px) or tiny UI icons
      const isLikelyAvatar = Math.abs(bw - bh) <= 10 && bw <= 56 && bh <= 56
      if (!isLikelyAvatar && bw >= 52 && bh >= 28 && greenHits >= 12) {
        // Inset slightly by 3px so rounded corners don't contaminate border color sampling
        const inset = 3
        bubbles.push({
          x: Math.min(width - 1, bx + inset),
          y: Math.min(height - 1, by + inset),
          w: Math.max(16, Math.min(width - bx - inset, bw - inset * 2)),
          h: Math.max(16, Math.min(height - by - inset, bh - inset * 2)),
        })
      }
    }
  }

  return bubbles
}

/**
 * Measure crisp thin-stroke ratio inside a box to distinguish real mosaicked bubbles
 * from unmasked clear-text bubbles (e.g. in side-by-side comparison screenshots).
 *
 * Key distinction:
 * - Clear text strokes (1-3px wide) reverse gradient sign within 1-2px (bg -> fg -> bg).
 * - Bilinearly scaled mosaic block edges span 2px monotonically (same sign: bg -> mid -> fg).
 */
function measureCrispTextRatio(imageData: ImageData, box: Rect): number {
  const { data, width } = imageData
  const x0 = Math.max(1, Math.round(box.x) + 4)
  const x1 = Math.min(width - 3, Math.round(box.x + box.w) - 4)
  const y0 = Math.max(1, Math.round(box.y) + 4)
  const y1 = Math.min(imageData.height - 2, Math.round(box.y + box.h) - 4)
  if (x1 <= x0 + 4 || y1 <= y0 + 4) return 0

  const luma = (x: number, y: number) => {
    const i = (y * width + x) * 4
    return 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]
  }

  let edgePixels = 0
  let thinStrokeReversals = 0
  for (let y = y0; y < y1; y += 2) {
    for (let x = x0; x < x1; x++) {
      const g0 = luma(x, y) - luma(x - 1, y)
      if (Math.abs(g0) > 22) {
        edgePixels++
        const g1 = luma(x + 1, y) - luma(x, y)
        const g2 = luma(x + 2, y) - luma(x + 1, y)
        // Sign reversal within 1-2px indicates a thin crisp glyph stroke rather than a mosaic step
        if (g0 * g1 < -250 || g0 * g2 < -250) {
          thinStrokeReversals++
        }
      }
    }
  }

  return edgePixels > 12 ? thinStrokeReversals / edgePixels : 0
}

function boxIoU(a: Rect, b: Rect): number {
  const x0 = Math.max(a.x, b.x)
  const y0 = Math.max(a.y, b.y)
  const x1 = Math.min(a.x + a.w, b.x + b.w)
  const y1 = Math.min(a.y + a.h, b.y + b.h)
  const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0)
  if (inter <= 0) return 0
  const union = a.w * a.h + b.w * b.h - inter
  return inter / Math.max(1, union)
}

function isMostlyContained(inner: Rect, outer: Rect): boolean {
  const x0 = Math.max(inner.x, outer.x)
  const y0 = Math.max(inner.y, outer.y)
  const x1 = Math.min(inner.x + inner.w, outer.x + outer.w)
  const y1 = Math.min(inner.y + inner.h, outer.y + outer.h)
  const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0)
  const innerArea = Math.max(1, inner.w * inner.h)
  return inter / innerArea > 0.72
}

/**
 * Split a tall mosaic ROI into individual single-line ROIs if it contains multiple lines of text.
 * Uses mean row ink valleys (robust even when inter-line gap < blockSize B).
 */
function splitMultiLineRoi(roi: Rect, gridInfo: GridInfo): Rect[] {
  const { rows, cols, inkGrid, blockSize: B, offsetY } = gridInfo
  // Only split if ROI is tall enough to potentially hold >= 2 lines
  if (rows * B < Math.max(60, B * 5.2)) return [roi]

  const rowMean = new Float32Array(rows)
  const rowMax = new Float32Array(rows)
  const activeMeans: number[] = []
  for (let r = 0; r < rows; r++) {
    let sum = 0
    let m = 0
    for (let c = 0; c < cols; c++) {
      const v = inkGrid[r * cols + c]
      sum += v
      if (v > m) m = v
    }
    const mean = sum / Math.max(1, cols)
    rowMean[r] = mean
    rowMax[r] = m
    if (mean > 0.02) activeMeans.push(mean)
  }

  // First try clean empty-valley split (works cleanly when inter-line gap >= B)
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

  const pad = Math.max(5, Math.round(B * 0.7))

  if (bands.length >= 2) {
    const valid = bands.filter((b) => (b.r1 - b.r0 + 1) * B >= Math.max(14, B * 1.4))
    if (valid.length >= 2) {
      return valid.map((b) => {
        const y0 = Math.max(roi.y, roi.y + offsetY + b.r0 * B - pad)
        const y1 = Math.min(roi.y + roi.h, roi.y + offsetY + (b.r1 + 1) * B + pad)
        return {
          x: roi.x,
          y: Math.round(y0),
          w: roi.w,
          h: Math.max(Math.round(B * 2), Math.round(y1 - y0)),
        }
      })
    }
  }

  // Secondary splitter for dense multi-line bubbles where inter-line gap < B:
  // look for local minima in rowMean below 45% of median active density
  if (activeMeans.length >= 5) {
    activeMeans.sort((a, b) => a - b)
    const med = activeMeans[Math.floor(activeMeans.length * 0.5)]
    const cuts: number[] = []
    for (let r = 2; r < rows - 2; r++) {
      if (
        rowMean[r] < med * 0.45 &&
        rowMean[r] <= rowMean[r - 1] &&
        rowMean[r] <= rowMean[r + 1]
      ) {
        if (cuts.length === 0 || r - cuts[cuts.length - 1] >= 2) {
          cuts.push(r)
        }
      }
    }
    if (cuts.length >= 1) {
      const segs: Rect[] = []
      let prevR = 0
      for (const cutR of [...cuts, rows]) {
        if (cutR - prevR >= 2) {
          const y0 = Math.max(roi.y, roi.y + offsetY + prevR * B - Math.round(B * 0.35))
          const y1 = Math.min(roi.y + roi.h, roi.y + offsetY + cutR * B + Math.round(B * 0.35))
          segs.push({
            x: roi.x,
            y: Math.round(y0),
            w: roi.w,
            h: Math.max(Math.round(B * 2), Math.round(y1 - y0)),
          })
        }
        prevR = cutR
      }
      if (segs.length >= 2) return segs
    }
  }

  return [roi]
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
 * Full zero-selection automatic detection pipeline (Dual-Path):
 * 1. Path A (Bubble-First): segments WeChat green bubbles directly and verifies mosaic periodicity
 *    (filtering out unmasked clear-text bubbles!). Works even under fractional scaling & zero clear text.
 * 2. Path B (Flat-Run): scans entire image for square flat mosaic tiles (catches white/dark bubbles & crops).
 * 3. Deduplicates, splits multi-line bubbles, and auto-calibrates fontSize from unmasked clear text.
 */
export function autoDetectMosaics(
  imageData: ImageData,
  theme: BubbleTheme = 'auto',
  samplingModePref: MosaicSamplingMode = 'auto',
): AutoDetectionReport {
  const t0 = performance.now()
  const { data, width, height } = imageData

  // Path A: WeChat Green Bubble-First detection
  const greenBubbles = detectWeChatGreenBubbles(imageData)
  const bubbleCandidates: Array<{ box: Rect; grid: GridInfo }> = []
  for (const bBox of greenBubbles) {
    const crispRatio = measureCrispTextRatio(imageData, bBox)
    // Skip clearly unmasked sharp-text green bubbles (like side-by-side comparison originals!)
    if (crispRatio > 0.32) continue
    const cropped = cropImageData(imageData, bBox)
    const g = analyzeMosaicRoi(cropped, theme, undefined, samplingModePref)
    if (g.confidence >= 0.24 && g.blockSize >= 4 && !g.unrecoverableWarning) {
      bubbleCandidates.push({ box: bBox, grid: g })
    }
  }

  // Path B: General flat-run mosaic detection (handles white/dark-gray bubbles and tight crops)
  let { runW, runH, dominantB } = computeFlatRunLengths(data, width, height)
  if (dominantB === null) {
    const retry = computeFlatRunLengths(data, width, height, 34, 28)
    runW = retry.runW
    runH = retry.runH
    dominantB = retry.dominantB
  }

  const candidateBoxes: Rect[] = bubbleCandidates.map((bc) => bc.box)
  if (dominantB !== null) {
    const rawBoxes = extractCandidateBoxes(runW, runH, width, height, dominantB)
    for (const raw of rawBoxes) {
      const expanded = expandBoxInsideBubble(imageData, raw, dominantB)
      const overlapsBubble = candidateBoxes.some(
        (cb) => boxIoU(cb, expanded) > 0.25 || isMostlyContained(expanded, cb),
      )
      if (!overlapsBubble) {
        candidateBoxes.push(expanded)
      }
    }
  }

  // Fallback if the user uploaded a tightly cropped image that is ITSELF a mosaic
  if (candidateBoxes.length === 0) {
    const wholeGrid = analyzeMosaicRoi(imageData, theme, undefined, samplingModePref)
    if (wholeGrid.confidence >= 0.4 && !wholeGrid.unrecoverableWarning) {
      dominantB = wholeGrid.blockSize
      candidateBoxes.push({ x: 0, y: 0, w: width, h: height })
    }
  }

  // Validate periodicity & split multi-line boxes
  const verifiedRois: Array<{ roi: Rect; gridInfo: GridInfo }> = []
  for (const box of candidateBoxes) {
    const crispRatio = measureCrispTextRatio(imageData, box)
    if (crispRatio > 0.34 && candidateBoxes.length > 1) continue

    const cropped = cropImageData(imageData, box)
    const initialGrid = analyzeMosaicRoi(cropped, theme, undefined, samplingModePref)
    if (initialGrid.confidence < 0.24 && candidateBoxes.length > 1) {
      continue
    }

    const lineBoxes = splitMultiLineRoi(box, initialGrid)
    for (const lb of lineBoxes) {
      const lCrop = cropImageData(imageData, lb)
      const lGrid = analyzeMosaicRoi(lCrop, theme, undefined, samplingModePref)
      if (lGrid.confidence < 0.22 && candidateBoxes.length > 1) continue
      verifiedRois.push({ roi: lb, gridInfo: lGrid })
    }
  }

  // Compute dominant blockSize from verified regions (more accurate when fractional!)
  if (verifiedRois.length > 0) {
    const bs = verifiedRois.map((v) => v.gridInfo.blockSize).sort((a, b) => a - b)
    dominantB = bs[Math.floor(bs.length / 2)]
  }

  // Filter out tiny non-bubble speckles (< 48px wide) whose B disagrees with the dominant mosaic grid
  const cleanedRois =
    verifiedRois.length > 1 && dominantB !== null
      ? verifiedRois.filter(
          (v) =>
            v.roi.w >= 48 ||
            Math.abs(v.gridInfo.blockSize - dominantB!) <= 1.5,
        )
      : verifiedRois

  // Sort detected regions naturally top-to-bottom, left-to-right
  cleanedRois.sort((a, b) =>
    Math.abs(a.roi.y - b.roi.y) > 16 ? a.roi.y - b.roi.y : a.roi.x - b.roi.x,
  )

  // Auto-calibrate font size from unmasked clear text elsewhere in the image
  const { fontSize: clearFontSize, linesSampled } = detectClearTextFontSize(
    imageData,
    cleanedRois.map((v) => v.roi),
  )

  // iOS WeChat cross-bubble geometry prior:
  // When no unmasked clear text is present, single-line WeChat green bubbles follow a tight
  // height-to-fontSize ratio (~0.425: e.g. 120px @3x bubble -> 51px fontSize, 115px -> 49px, 68px -> 29px).
  let iosBubbleFontSize: number | null = null
  if (clearFontSize === null && greenBubbles.length > 0) {
    const singleLineHeights = greenBubbles
      .filter((b) => b.h >= 36 && b.h <= 165 && b.w / Math.max(1, b.h) >= 1.25)
      .map((b) => b.h + 6) // restore the 3px top+bottom inset trimmed earlier
      .sort((a, b) => a - b)
    if (singleLineHeights.length > 0) {
      const medH = singleLineHeights[Math.floor(singleLineHeights.length / 2)]
      iosBubbleFontSize = Math.max(16, Math.min(58, Math.round(medH * 0.42)))
    }
  }

  const regions: DetectedMosaicRegion[] = cleanedRois.map((item, idx) => {
    const est = estimateTextLayout(item.gridInfo)
    const usedFontSize = clearFontSize ?? iosBubbleFontSize ?? est.fontSize
    const baselineY =
      clearFontSize !== null || iosBubbleFontSize !== null
        ? Math.round(
            item.gridInfo.inkBounds.y +
              item.gridInfo.inkBounds.h -
              item.gridInfo.blockSize * 0.45 -
              usedFontSize * 0.08,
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
