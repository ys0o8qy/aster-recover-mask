import { THEME_COLORS } from './imageAnalysis'
import type { BubbleTheme, RGB, SimulatedSample, SimulatorPreset } from './types'

export const DEFAULT_WECHAT_FONT =
  '-apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans SC", "Microsoft YaHei", sans-serif'

export const SIMULATOR_PRESETS: SimulatorPreset[] = [
  {
    id: 'contract-1000w',
    label: '合同金额 (Astra 同款)',
    description: '复现经典实测：微信绿底气泡，8px 马赛克，模板/中文还原“合同金额是1000万”',
    contextMessage: '上次聊的合作方案，最终敲定的数字方便再发我确认下吗？',
    secretText: '合同金额是1000万',
    suggestedMode: 'template',
    suggestedTemplate: '合同金额是####万',
    theme: 'wechat-green',
    blockSize: 8,
    fontSize: 28,
    jpegQuality: 0.92,
  },
  {
    id: 'verify-code',
    label: '6位验证码 (纯数字)',
    description: '白底气泡 8px 马赛克，纯数字模式零提示直接盲解 6 位验证码',
    contextMessage: '登录验证码发我一下，马上过期了',
    secretText: '849206',
    suggestedMode: 'digits',
    suggestedTemplate: '######',
    theme: 'wechat-white',
    blockSize: 8,
    fontSize: 30,
    jpegQuality: 0.95,
  },
  {
    id: 'phone-number',
    label: '脱敏手机号 (10px 重度)',
    description: '10px 粗马赛克下的 11 位手机号，检验强马赛克下数字还原极限',
    contextMessage: '你留个电话给对接人吧',
    secretText: '13895276688',
    suggestedMode: 'template',
    suggestedTemplate: '138########',
    theme: 'wechat-green',
    blockSize: 10,
    fontSize: 30,
    jpegQuality: 0.9,
  },
  {
    id: 'chinese-meeting',
    label: '中文短句盲解 (无模板)',
    description: '6px 马赛克中文对话，不提供模板，测试内置二元词频 + 线性叠加 Beam Search',
    contextMessage: '明天的评审会定在几点？',
    secretText: '明天下午3点开会',
    suggestedMode: 'chinese',
    suggestedTemplate: '',
    theme: 'wechat-white',
    blockSize: 6,
    fontSize: 28,
    jpegQuality: 0.95,
  },
  {
    id: 'multi-bubble-auto',
    label: '多气泡自动检出 (2处打码)',
    description: '同一截图中含 2 条不同打码消息 + 1 条明文上下文，验证零框选多目标自动定位与字号标定',
    contextMessage: '合同金额和登录验证码都发我核对一下',
    secretText: '合同金额是1000万',
    extraSecretText: '849206',
    suggestedMode: 'template',
    suggestedTemplate: '合同金额是####万',
    theme: 'wechat-green',
    blockSize: 8,
    fontSize: 28,
    jpegQuality: 0.92,
  },
  {
    id: 'wechat-id-dark',
    label: '深色模式微信号 (字母+数字)',
    description: '微信深色模式气泡 + 8px 马赛克，测试字母数字混合还原',
    contextMessage: '新号的微信号发一下',
    secretText: 'wx_a9k4m2',
    suggestedMode: 'template',
    suggestedTemplate: 'wx_??????',
    theme: 'wechat-dark-gray',
    blockSize: 8,
    fontSize: 28,
    jpegQuality: 0.92,
  },
]

function rgbCss([r, g, b]: RGB): string {
  return `rgb(${r}, ${g}, ${b})`
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
) {
  ctx.beginPath()
  ctx.moveTo(x + r, y)
  ctx.lineTo(x + w - r, y)
  ctx.quadraticCurveTo(x + w, y, x + w, y + r)
  ctx.lineTo(x + w, y + h - r)
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h)
  ctx.lineTo(x + r, y + h)
  ctx.quadraticCurveTo(x, y + h, x, y + h - r)
  ctx.lineTo(x, y + r)
  ctx.quadraticCurveTo(x, y, x + r, y)
  ctx.closePath()
}

/**
 * Apply true box-filter mosaic pixelation inside a rectangle, aligned to global (originX, originY).
 */
export function applyBoxMosaic(
  imageData: ImageData,
  rect: { x: number; y: number; w: number; h: number },
  blockSize: number,
  originX = 0,
  originY = 0,
): void {
  const { data, width, height } = imageData
  const B = Math.max(2, Math.round(blockSize))

  const xStart = Math.max(0, Math.floor(rect.x))
  const yStart = Math.max(0, Math.floor(rect.y))
  const xEnd = Math.min(width, Math.ceil(rect.x + rect.w))
  const yEnd = Math.min(height, Math.ceil(rect.y + rect.h))

  // Align loop to global mosaic grid
  const firstBx = Math.floor((xStart - originX) / B) * B + originX
  const firstBy = Math.floor((yStart - originY) / B) * B + originY

  for (let by = firstBy; by < yEnd; by += B) {
    const py0 = Math.max(yStart, by)
    const py1 = Math.min(yEnd, by + B)
    if (py1 <= py0) continue

    for (let bx = firstBx; bx < xEnd; bx += B) {
      const px0 = Math.max(xStart, bx)
      const px1 = Math.min(xEnd, bx + B)
      if (px1 <= px0) continue

      let rSum = 0
      let gSum = 0
      let bSum = 0
      let count = 0

      for (let y = py0; y < py1; y++) {
        const row = y * width * 4
        for (let x = px0; x < px1; x++) {
          const i = row + x * 4
          rSum += data[i]
          gSum += data[i + 1]
          bSum += data[i + 2]
          count++
        }
      }

      const rAvg = Math.round(rSum / count)
      const gAvg = Math.round(gSum / count)
      const bAvg = Math.round(bSum / count)

      for (let y = py0; y < py1; y++) {
        const row = y * width * 4
        for (let x = px0; x < px1; x++) {
          const i = row + x * 4
          data[i] = rAvg
          data[i + 1] = gAvg
          data[i + 2] = bAvg
          data[i + 3] = 255
        }
      }
    }
  }
}

/**
 * Apply WeChat-native point/2x2 tap mosaic pixelation inside a rectangle, aligned to (originX, originY).
 * Matches real WeChat GPU pixelation shaders where each B x B tile copies the color sampled at its center
 * rather than averaging the whole B x B block (producing solid black blocks next to solid green blocks).
 */
export function applyPointMosaic(
  imageData: ImageData,
  rect: { x: number; y: number; w: number; h: number },
  blockSize: number,
  originX = 0,
  originY = 0,
  tapU = 0.5,
  tapV = 0.5,
): void {
  const { data, width, height } = imageData
  const B = Math.max(2, Math.round(blockSize))

  const xStart = Math.max(0, Math.floor(rect.x))
  const yStart = Math.max(0, Math.floor(rect.y))
  const xEnd = Math.min(width, Math.ceil(rect.x + rect.w))
  const yEnd = Math.min(height, Math.ceil(rect.y + rect.h))

  const firstBx = Math.floor((xStart - originX) / B) * B + originX
  const firstBy = Math.floor((yStart - originY) / B) * B + originY

  // Snapshot original pixels inside ROI so reads never see already-overwritten blocks
  const orig = new Uint8ClampedArray(data)

  for (let by = firstBy; by < yEnd; by += B) {
    const py0 = Math.max(yStart, by)
    const py1 = Math.min(yEnd, by + B)
    if (py1 <= py0) continue

    for (let bx = firstBx; bx < xEnd; bx += B) {
      const px0 = Math.max(xStart, bx)
      const px1 = Math.min(xEnd, bx + B)
      if (px1 <= px0) continue

      const sx = Math.min(width - 2, Math.max(0, Math.floor(bx + tapU * B)))
      const sy = Math.min(height - 2, Math.max(0, Math.floor(by + tapV * B)))

      // 2x2 bilinear sample around (sx, sy)
      const i00 = (sy * width + sx) * 4
      const i10 = (sy * width + sx + 1) * 4
      const i01 = ((sy + 1) * width + sx) * 4
      const i11 = ((sy + 1) * width + sx + 1) * 4

      const rAvg = Math.round((orig[i00] + orig[i10] + orig[i01] + orig[i11]) * 0.25)
      const gAvg = Math.round((orig[i00 + 1] + orig[i10 + 1] + orig[i01 + 1] + orig[i11 + 1]) * 0.25)
      const bAvg = Math.round((orig[i00 + 2] + orig[i10 + 2] + orig[i01 + 2] + orig[i11 + 2]) * 0.25)

      for (let y = py0; y < py1; y++) {
        const row = y * width * 4
        for (let x = px0; x < px1; x++) {
          const i = row + x * 4
          data[i] = rAvg
          data[i + 1] = gAvg
          data[i + 2] = bAvg
          data[i + 3] = 255
        }
      }
    }
  }
}

/**
 * Generate a realistic WeChat chat screenshot with one unmasked context bubble
 * and one mosaicked secret bubble, optionally round-tripped through JPEG compression.
 */
export async function generateWeChatSample(options: {
  contextMessage: string
  secretText: string
  extraSecretText?: string
  theme: Exclude<BubbleTheme, 'auto'>
  blockSize: number
  fontSize: number
  samplingMode?: 'point' | 'box'
  fontFamily?: string
  fontWeight?: number
  gridOriginX?: number
  gridOriginY?: number
  jpegQuality?: number
}): Promise<SimulatedSample> {
  const fontFamily = options.fontFamily ?? DEFAULT_WECHAT_FONT
  const fontWeight = options.fontWeight ?? 400
  const fontSize = options.fontSize
  const B = options.blockSize
  const isDark = options.theme.startsWith('wechat-dark')
  const bubbleColors = THEME_COLORS[options.theme]
  const peerColors = isDark ? THEME_COLORS['wechat-dark-gray'] : THEME_COLORS['wechat-white']

  const hasExtra = Boolean(options.extraSecretText && options.extraSecretText.trim().length > 0)
  const canvasW = 760
  const canvasH = hasExtra ? 408 : 310
  const canvas = document.createElement('canvas')
  canvas.width = canvasW
  canvas.height = canvasH
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!

  // Chat background
  ctx.fillStyle = isDark ? '#111111' : '#EDEDED'
  ctx.fillRect(0, 0, canvasW, canvasH)

  // Subtle top bar header
  ctx.fillStyle = isDark ? '#191919' : '#E5E5E5'
  ctx.fillRect(0, 0, canvasW, 48)
  ctx.fillStyle = isDark ? '#D6D6D6' : '#181818'
  ctx.font = `500 18px ${fontFamily}`
  ctx.textBaseline = 'middle'
  ctx.fillText('微信聊天模拟样本（本地合成）', 24, 24)

  // Avatar & Bubble 1 (Context - Left, unmasked)
  const avatarSize = 48
  const row1Y = 74
  ctx.fillStyle = isDark ? '#3A3A3A' : '#CBD5E1'
  drawRoundedRect(ctx, 24, row1Y, avatarSize, avatarSize, 8)
  ctx.fill()
  ctx.fillStyle = isDark ? '#A1A1AA' : '#475569'
  ctx.font = `600 18px ${fontFamily}`
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText('对', 24 + avatarSize / 2, row1Y + avatarSize / 2)

  ctx.textAlign = 'left'
  ctx.textBaseline = 'alphabetic'
  ctx.font = `${fontWeight} ${fontSize}px ${fontFamily}`
  const ctxText = options.contextMessage.slice(0, 18)
  const ctxWidth = Math.ceil(ctx.measureText(ctxText).width)
  const padX = 20
  const padY = 16
  const bubble1X = 24 + avatarSize + 14
  const bubble1W = Math.min(canvasW - bubble1X - 40, ctxWidth + padX * 2)
  const bubbleH = Math.round(fontSize * 1.45 + padY * 2)

  ctx.fillStyle = rgbCss(peerColors.bg)
  drawRoundedRect(ctx, bubble1X, row1Y, bubble1W, bubbleH, 10)
  ctx.fill()

  ctx.fillStyle = rgbCss(peerColors.fg)
  const ctxBaselineY = Math.round(row1Y + padY + fontSize * 1.05)
  ctx.fillText(ctxText, bubble1X + padX, ctxBaselineY)

  // Avatar & Bubble 2 (Secret - Right, mosaicked)
  const row2Y = row1Y + bubbleH + 30
  ctx.fillStyle = '#07C160'
  drawRoundedRect(ctx, canvasW - 24 - avatarSize, row2Y, avatarSize, avatarSize, 8)
  ctx.fill()
  ctx.fillStyle = '#FFFFFF'
  ctx.font = `600 18px ${fontFamily}`
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText('我', canvasW - 24 - avatarSize / 2, row2Y + avatarSize / 2)

  ctx.textAlign = 'left'
  ctx.textBaseline = 'alphabetic'
  ctx.font = `${fontWeight} ${fontSize}px ${fontFamily}`
  const secretMetrics = ctx.measureText(options.secretText)
  const renderedWidth = secretMetrics.width
  const bubble2W = Math.min(canvasW - 140, Math.ceil(renderedWidth) + padX * 2 + 12)
  const bubble2X = canvasW - 24 - avatarSize - 14 - bubble2W

  ctx.fillStyle = rgbCss(bubbleColors.bg)
  drawRoundedRect(ctx, bubble2X, row2Y, bubble2W, bubbleH, 10)
  ctx.fill()

  const textAbsX = Math.round(bubble2X + padX + 4)
  const textAbsBaselineY = Math.round(row2Y + padY + fontSize * 1.05)
  ctx.fillStyle = rgbCss(bubbleColors.fg)
  ctx.fillText(options.secretText, textAbsX, textAbsBaselineY)

  // Apply box mosaic over the bubble interior (leaving clean bubble border)
  const roiPad = 10
  const roi = {
    x: Math.max(bubble2X + 4, textAbsX - roiPad),
    y: Math.max(row2Y + 4, Math.round(textAbsBaselineY - fontSize * 1.15 - 6)),
    w: Math.min(bubble2W - 8, Math.ceil(renderedWidth) + roiPad * 2 + 4),
    h: Math.min(bubbleH - 8, Math.round(fontSize * 1.55 + 12)),
  }

  const originX = options.gridOriginX ?? Math.floor(Math.random() * B)
  const originY = options.gridOriginY ?? Math.floor(Math.random() * B)

  // Optional Bubble 3 (Extra Secret - Right, also mosaicked)
  let extraRoi: { x: number; y: number; w: number; h: number } | null = null
  const secretTexts = [options.secretText]
  if (hasExtra && options.extraSecretText) {
    const extraText = options.extraSecretText.trim()
    secretTexts.push(extraText)
    const row3Y = row2Y + bubbleH + 26

    ctx.fillStyle = '#07C160'
    drawRoundedRect(ctx, canvasW - 24 - avatarSize, row3Y, avatarSize, avatarSize, 8)
    ctx.fill()
    ctx.fillStyle = '#FFFFFF'
    ctx.font = `600 18px ${fontFamily}`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText('我', canvasW - 24 - avatarSize / 2, row3Y + avatarSize / 2)

    ctx.textAlign = 'left'
    ctx.textBaseline = 'alphabetic'
    ctx.font = `${fontWeight} ${fontSize}px ${fontFamily}`
    const extraW = ctx.measureText(extraText).width
    const bubble3W = Math.min(canvasW - 140, Math.ceil(extraW) + padX * 2 + 12)
    const bubble3X = canvasW - 24 - avatarSize - 14 - bubble3W

    ctx.fillStyle = rgbCss(bubbleColors.bg)
    drawRoundedRect(ctx, bubble3X, row3Y, bubble3W, bubbleH, 10)
    ctx.fill()

    const extraAbsX = Math.round(bubble3X + padX + 4)
    const extraAbsBaseY = Math.round(row3Y + padY + fontSize * 1.05)
    ctx.fillStyle = rgbCss(bubbleColors.fg)
    ctx.fillText(extraText, extraAbsX, extraAbsBaseY)

    extraRoi = {
      x: Math.max(bubble3X + 4, extraAbsX - roiPad),
      y: Math.max(row3Y + 4, Math.round(extraAbsBaseY - fontSize * 1.15 - 6)),
      w: Math.min(bubble3W - 8, Math.ceil(extraW) + roiPad * 2 + 4),
      h: Math.min(bubbleH - 8, Math.round(fontSize * 1.55 + 12)),
    }
  }

  let imgData = ctx.getImageData(0, 0, canvasW, canvasH)
  const applyMosaic = options.samplingMode === 'point' ? applyPointMosaic : applyBoxMosaic
  applyMosaic(imgData, roi, B, originX, originY)
  if (extraRoi) {
    applyMosaic(imgData, extraRoi, B, originX, originY)
  }
  ctx.putImageData(imgData, 0, 0)

  // Optional JPEG compression artifact round-trip
  const q = options.jpegQuality ?? 1
  if (q < 0.999) {
    const dataUrl = canvas.toDataURL('image/jpeg', q)
    await new Promise<void>((resolve) => {
      const img = new Image()
      img.onload = () => {
        ctx.drawImage(img, 0, 0)
        imgData = ctx.getImageData(0, 0, canvasW, canvasH)
        resolve()
      }
      img.onerror = () => resolve()
      img.src = dataUrl
    })
  }

  return {
    width: canvasW,
    height: canvasH,
    imageData: imgData,
    roi,
    secretTexts,
    contextRoi: {
      x: bubble1X + padX - 4,
      y: row1Y + 6,
      w: Math.min(bubble1W - padX, ctxWidth + 8),
      h: bubbleH - 12,
    },
    groundTruth: {
      text: options.secretText,
      blockSize: B,
      gridOriginX: ((originX - roi.x) % B + B) % B,
      gridOriginY: ((originY - roi.y) % B + B) % B,
      fontSize,
      fontFamily,
      fontWeight,
      textX: textAbsX - roi.x,
      baselineY: textAbsBaselineY - roi.y,
      renderedWidth,
      bgColor: bubbleColors.bg,
      fgColor: bubbleColors.fg,
    },
  }
}
