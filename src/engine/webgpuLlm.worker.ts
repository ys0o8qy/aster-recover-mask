import {
  AutoModelForCausalLM,
  AutoTokenizer,
  env,
  LogitsProcessor,
  LogitsProcessorList,
  type PreTrainedModel,
  type PreTrainedTokenizer,
  type Tensor,
} from '@huggingface/transformers'
import { BakedPingFangRasterizer, parseBakedPingFang } from './bakedPingFang'
import { CHINESE_3500_MODE_CHARS } from './charsetAndLm'
import {
  buildGlyphAtlas,
  CanvasTextRasterizer,
  renderFullStringToGrid,
  type GlyphAtlas,
  type TextRasterizer,
} from './glyphAtlas'
import { compareGrids } from './solver'
import type {
  CharSlotCandidate,
  GridInfo,
  RecoveryCandidate,
  RecoveryResult,
  TextCalibration,
} from './types'
import {
  checkWebGpuSupport,
  packAtlasForGpu,
  pruneTopKCharsCpu,
  type PackedPhaseAtlas,
} from './webgpuPruner'

export type WebGpuLlmModelId =
  | 'onnx-community/Qwen2.5-0.5B-Instruct'
  | 'onnx-community/Qwen2.5-1.5B-Instruct'

export type WebGpuLlmWorkerRequest =
  | {
      type: 'load-model'
      modelId: WebGpuLlmModelId
      useMirror: boolean
    }
  | {
      type: 'solve-llm'
      runId: number
      assetBaseUrl: string
      grid: GridInfo
      calibration: TextCalibration
      contextPrompt: string
      pinnedChars: Record<number, string>
      numBeams: number
      visWeight: number
      topK: number
    }
  | {
      type: 'unload-model'
    }

export type WebGpuLlmWorkerResponse =
  | {
      type: 'model-progress'
      status: string
      file?: string
      progress?: number
      loaded?: number
      total?: number
    }
  | {
      type: 'model-ready'
      modelId: WebGpuLlmModelId
      device: 'webgpu' | 'wasm'
      dtype: string
      vocabSize: number
    }
  | {
      type: 'model-error'
      error: string
    }
  | {
      type: 'solve-progress'
      runId: number
      pct: number
      message: string
    }
  | {
      type: 'solve-result'
      runId: number
      result: RecoveryResult
    }
  | {
      type: 'solve-error'
      runId: number
      error: string
    }

let loadedModelId: WebGpuLlmModelId | null = null
let tokenizer: PreTrainedTokenizer | null = null
let model: PreTrainedModel | null = null
let tokenTextCache: string[] = []
let singleCharToTokenId = new Map<string, number>()
let eosTokenId = 151645

let rasterizer: TextRasterizer | null = null
let pingFangLoaded = false
let cachedAtlasKey = ''
let cachedAtlas: GlyphAtlas | null = null
let cachedPacked: PackedPhaseAtlas | null = null

async function getRasterizer(assetBaseUrl: string): Promise<TextRasterizer> {
  if (!pingFangLoaded) {
    pingFangLoaded = true
    const fallback = typeof OffscreenCanvas !== 'undefined' ? new CanvasTextRasterizer() : null
    rasterizer = fallback
    try {
      const base = assetBaseUrl.endsWith('/') ? assetBaseUrl : `${assetBaseUrl}/`
      const res = await fetch(`${base}assets/pingfang-glyphs.bin`)
      if (res.ok) {
        const baked = parseBakedPingFang(await res.arrayBuffer())
        rasterizer = new BakedPingFangRasterizer(baked, fallback)
      }
    } catch {
      // keep Canvas fallback
    }
  }
  if (!rasterizer) rasterizer = new CanvasTextRasterizer()
  return rasterizer
}

async function getOrBuildAtlas3500(
  grid: GridInfo,
  cal: TextCalibration,
  assetBaseUrl: string,
): Promise<{
  atlas: GlyphAtlas
  packed: PackedPhaseAtlas
}> {
  const key = [
    cal.fontFamily,
    cal.fontSize,
    cal.fontWeight,
    cal.baselineY,
    cal.inkGain,
    grid.blockSize,
    grid.offsetY,
    grid.rows,
    grid.samplingMode,
  ].join('|')

  if (cachedAtlas && cachedPacked && cachedAtlasKey === key) {
    return { atlas: cachedAtlas, packed: cachedPacked }
  }

  const rast = await getRasterizer(assetBaseUrl)
  const chars = Array.from(CHINESE_3500_MODE_CHARS)
  const atlas = buildGlyphAtlas(rast, chars, grid, cal, 0)
  const packed = packAtlasForGpu(atlas, chars)
  cachedAtlasKey = key
  cachedAtlas = atlas
  cachedPacked = packed
  return { atlas, packed }
}

/**
 * Convert row-major inkGrid to column-major obsCol.
 */
function toObsCol(grid: GridInfo): Float32Array {
  const { rows, cols, inkGrid } = grid
  const obsCol = new Float32Array(cols * rows)
  for (let c = 0; c < cols; c++) {
    for (let r = 0; r < rows; r++) {
      obsCol[c * rows + r] = inkGrid[r * cols + c]
    }
  }
  return obsCol
}

/**
 * Extract indices of the top K largest values from a float array row cleanly.
 */
function topKIndices(
  data: Float32Array | number[],
  rowOffset: number,
  vocabSize: number,
  k: number,
): number[] {
  // Fast two-pass threshold selection avoids sorting all 151,936 floats!
  let maxVal = -Infinity
  for (let i = 0; i < vocabSize; i++) {
    const v = data[rowOffset + i]
    if (v > maxVal) maxVal = v
  }
  if (!Number.isFinite(maxVal)) return []

  // Collect tokens within a generous logit window below maxVal (e.g. 14.0 nats)
  const candidates: Array<{ id: number; v: number }> = []
  let window = 12.0
  while (candidates.length < k && window <= 28.0) {
    candidates.length = 0
    const thresh = maxVal - window
    for (let i = 0; i < vocabSize; i++) {
      const v = data[rowOffset + i]
      if (v >= thresh) {
        candidates.push({ id: i, v })
      }
    }
    window += 6.0
  }

  candidates.sort((a, b) => b.v - a.v)
  return candidates.slice(0, k).map((c) => c.id)
}

/**
 * Compute prefix accumulated ink grid (column-major) & cursor X for a generated string prefix.
 */
function renderPrefixState(
  prefixText: string,
  atlas: GlyphAtlas,
  grid: GridInfo,
  startX: number,
): { curX: number; prefixCol: Float32Array } {
  const { rows, cols, offsetX, blockSize: B } = grid
  const prefixCol = new Float32Array(cols * rows)
  let curX = startX

  for (const ch of Array.from(prefixText)) {
    const entry = atlas.entries.get(ch)
    if (!entry) {
      curX += atlas.blockSize * 1.5
      continue
    }
    const relX = curX - offsetX
    const colFloat = relX / B
    const colOfX = Math.floor(colFloat)
    const frac = colFloat - colOfX
    const phase = Math.min(
      atlas.phaseBins - 1,
      Math.max(0, Math.round(frac * atlas.phaseBins) % atlas.phaseBins),
    )
    const tpl = entry.phases[phase]
    for (let tc = 0; tc < tpl.numCols; tc++) {
      const gc = colOfX + tpl.dcStart + tc
      if (gc < 0 || gc >= cols) continue
      const dstBase = gc * rows
      const srcBase = tc * rows
      for (let r = 0; r < rows; r++) {
        prefixCol[dstBase + r] = Math.min(1, prefixCol[dstBase + r] + tpl.blocks[srcBase + r])
      }
    }
    curX += entry.advance
  }

  return { curX, prefixCol }
}

/**
 * Score placing a candidate token string (1..N chars, supporting multi-char Chinese BPE tokens!)
 * at cursor `curX` on top of `prefixCol`, returning normalized visual cost + new cursor X.
 */
function scoreTokenPhysically(
  tokText: string,
  curX: number,
  prefixCol: Float32Array,
  obsCol: Float32Array,
  atlas: GlyphAtlas,
  grid: GridInfo,
): { cost: number; nextX: number; valid: boolean } {
  const chars = Array.from(tokText)
  if (chars.length === 0) return { cost: 999, nextX: curX, valid: false }

  const { rows, cols, offsetX, blockSize: B } = grid
  // Track modified columns locally so we don't clone the whole obsCol
  const touchedCols = new Map<number, Float32Array>()

  let x = curX
  let outPenalty = 0

  for (const ch of chars) {
    const entry = atlas.entries.get(ch)
    if (!entry) {
      return { cost: 999, nextX: x, valid: false }
    }
    const relX = x - offsetX
    const colFloat = relX / B
    const colOfX = Math.floor(colFloat)
    const frac = colFloat - colOfX
    const phase = Math.min(
      atlas.phaseBins - 1,
      Math.max(0, Math.round(frac * atlas.phaseBins) % atlas.phaseBins),
    )
    const tpl = entry.phases[phase]

    for (let tc = 0; tc < tpl.numCols; tc++) {
      const gc = colOfX + tpl.dcStart + tc
      const srcBase = tc * rows
      if (gc < 0 || gc >= cols) {
        for (let r = 0; r < rows; r++) {
          const v = tpl.blocks[srcBase + r]
          outPenalty += v * v
        }
        continue
      }
      let colBuf = touchedCols.get(gc)
      if (!colBuf) {
        colBuf = prefixCol.slice(gc * rows, (gc + 1) * rows)
        touchedCols.set(gc, colBuf)
      }
      for (let r = 0; r < rows; r++) {
        colBuf[r] = Math.min(1, colBuf[r] + tpl.blocks[srcBase + r])
      }
    }
    x += entry.advance
  }

  let deltaE = outPenalty
  let overshootE = 0
  for (const [gc, colBuf] of touchedCols.entries()) {
    const obsBase = gc * rows
    for (let r = 0; r < rows; r++) {
      const prev = prefixCol[obsBase + r]
      const sim = colBuf[r]
      const obs = obsCol[obsBase + r]
      const prevD = prev - obs
      const newD = sim - obs
      deltaE += newD * newD - prevD * prevD
      if (sim > obs) {
        overshootE += newD * newD
      }
    }
  }

  return {
    cost: deltaE + 0.55 * overshootE,
    nextX: x,
    valid: true,
  }
}

/**
 * Custom Transformers.js LogitsProcessor that fuses real-time pixel-level mosaic physics
 * directly into Qwen2.5's WebGPU token-by-token Beam Search!
 */
class MosaicPhysicalLogitsProcessor extends LogitsProcessor {
  private promptLen: number
  private atlas: GlyphAtlas
  private packed: PackedPhaseAtlas
  private obsCol: Float32Array
  private grid: GridInfo
  private startX: number
  private targetEndX: number
  private pinnedChars: Record<number, string>
  private visWeight: number
  private stepCount = 0
  private onStep?: (step: number) => void

  constructor(opts: {
    promptLen: number
    atlas: GlyphAtlas
    packed: PackedPhaseAtlas
    obsCol: Float32Array
    grid: GridInfo
    startX: number
    targetEndX: number
    pinnedChars: Record<number, string>
    visWeight: number
    onStep?: (step: number) => void
  }) {
    super()
    this.promptLen = opts.promptLen
    this.atlas = opts.atlas
    this.packed = opts.packed
    this.obsCol = opts.obsCol
    this.grid = opts.grid
    this.startX = opts.startX
    this.targetEndX = opts.targetEndX
    this.pinnedChars = opts.pinnedChars
    this.visWeight = opts.visWeight
    this.onStep = opts.onStep
  }

  override _call(input_ids: bigint[][], logits: Tensor): void {
    this.stepCount++
    this.onStep?.(this.stepCount)

    const batchSize = input_ids.length
    const vocabSize = logits.dims[logits.dims.length - 1]
    const data = logits.data as Float32Array
    const B = this.grid.blockSize

    for (let b = 0; b < batchSize; b++) {
      const rowOffset = b * vocabSize
      const seq = input_ids[b]

      // Reconstruct generated prefix text for this beam
      let prefixText = ''
      for (let i = this.promptLen; i < seq.length; i++) {
        const tid = Number(seq[i])
        if (tid === eosTokenId) break
        prefixText += tokenTextCache[tid] ?? ''
      }

      const { curX, prefixCol } = renderPrefixState(
        prefixText,
        this.atlas,
        this.grid,
        this.startX,
      )
      const remPx = this.targetEndX - curX
      const charIdx = Array.from(prefixText).length

      // If beam reached the right bubble ink boundary, force EOS cleanly
      if (remPx <= B * 0.65) {
        const eosVal = data[rowOffset + eosTokenId]
        data.fill(-1e9, rowOffset, rowOffset + vocabSize)
        data[rowOffset + eosTokenId] = Number.isFinite(eosVal) ? eosVal + 5 : 0
        continue
      }

      // Union of Top-220 LLM tokens + Top-35 physically best single chars from 3,755 table
      const llmTop = topKIndices(data, rowOffset, vocabSize, 220)
      const candidateSet = new Set<number>(llmTop)

      const relX = curX - this.grid.offsetX
      const colFloat = relX / B
      const colOfX = Math.floor(colFloat)
      const frac = colFloat - colOfX
      const phase = Math.min(
        this.atlas.phaseBins - 1,
        Math.max(0, Math.round(frac * this.atlas.phaseBins) % this.atlas.phaseBins),
      )

      const pinned = this.pinnedChars[charIdx]
      if (pinned) {
        candidateSet.clear()
        const pChar = Array.from(pinned)[0]
        const tid = singleCharToTokenId.get(pChar)
        if (tid !== undefined) candidateSet.add(tid)
      } else {
        const physTop = pruneTopKCharsCpu(
          this.packed,
          this.obsCol,
          prefixCol,
          this.grid.cols,
          colOfX,
          phase,
          36,
        )
        for (const item of physTop) {
          const tid = singleCharToTokenId.get(item.char)
          if (tid !== undefined) candidateSet.add(tid)
        }
      }

      const maxAllowedX = this.targetEndX + B * 1.3
      const surviving: Array<{ id: number; score: number }> = []

      for (const tid of candidateSet) {
        if (tid === eosTokenId) {
          if (remPx <= B * 1.45) {
            surviving.push({ id: tid, score: data[rowOffset + tid] })
          }
          continue
        }
        const tokText = tokenTextCache[tid]
        if (!tokText || /[\r\n\t`]/.test(tokText)) continue
        // Check pinned constraints for multi-char tokens
        if (pinned) {
          const firstCh = Array.from(tokText)[0]
          if (firstCh !== Array.from(pinned)[0]) continue
        }

        const phys = scoreTokenPhysically(
          tokText,
          curX,
          prefixCol,
          this.obsCol,
          this.atlas,
          this.grid,
        )
        if (!phys.valid || phys.nextX > maxAllowedX) continue

        // Combine LLM log-likelihood with physical residual cost
        const rawLogit = data[rowOffset + tid]
        const combined = rawLogit - this.visWeight * phys.cost
        surviving.push({ id: tid, score: combined })
      }

      // Mask entire 151k vocabulary except physically valid surviving tokens
      data.fill(-1e9, rowOffset, rowOffset + vocabSize)
      if (surviving.length === 0) {
        data[rowOffset + eosTokenId] = 0
      } else {
        for (const s of surviving) {
          data[rowOffset + s.id] = s.score
        }
      }
    }
  }
}

async function handleLoadModel(modelId: WebGpuLlmModelId, useMirror: boolean) {
  try {
    env.allowLocalModels = false
    env.useBrowserCache = true
    env.remoteHost = useMirror ? 'https://hf-mirror.com/' : 'https://huggingface.co/'

    const gpuInfo = await checkWebGpuSupport()
    const device: 'webgpu' | 'wasm' = gpuInfo.supported ? 'webgpu' : 'wasm'
    const dtype = device === 'webgpu' ? (gpuInfo.hasF16 ? 'q4f16' : 'q4') : 'q4'

    const reportProgress = (info: Record<string, unknown>) => {
      const msg: WebGpuLlmWorkerResponse = {
        type: 'model-progress',
        status: String(info.status ?? 'downloading'),
        file: typeof info.file === 'string' ? info.file : undefined,
        progress: typeof info.progress === 'number' ? info.progress : undefined,
        loaded: typeof info.loaded === 'number' ? info.loaded : undefined,
        total: typeof info.total === 'number' ? info.total : undefined,
      }
      self.postMessage(msg)
    }

    reportProgress({ status: `正在加载分词器 (${modelId})...`, progress: 2 })
    tokenizer = await AutoTokenizer.from_pretrained(modelId, {
      progress_callback: reportProgress,
    })

    reportProgress({
      status: `正在加载 ${device.toUpperCase()} 模型权重 (${dtype})...`,
      progress: 10,
    })
    model = await AutoModelForCausalLM.from_pretrained(modelId, {
      device,
      dtype,
      progress_callback: reportProgress,
    })
    loadedModelId = modelId

    // Pre-decode vocabulary strings once for O(1) lookup inside LogitsProcessor
    reportProgress({ status: '正在建立词表快速索引...', progress: 96 })
    const vocabSize = Number(
      (model.config as unknown as { vocab_size?: number })?.vocab_size ?? 151936,
    )
    tokenTextCache = new Array(vocabSize)
    singleCharToTokenId = new Map()

    for (let id = 0; id < vocabSize; id++) {
      try {
        const s = tokenizer.decode([id], { skip_special_tokens: true })
        tokenTextCache[id] = s
        const chars = Array.from(s)
        if (chars.length === 1 && !singleCharToTokenId.has(chars[0])) {
          singleCharToTokenId.set(chars[0], id)
        }
      } catch {
        tokenTextCache[id] = ''
      }
    }

    const cfgEos = (model.config as unknown as { eos_token_id?: number | number[] })?.eos_token_id
    eosTokenId = Array.isArray(cfgEos) ? cfgEos[0] : (cfgEos ?? tokenizer.eos_token_id ?? 151645)

    const ready: WebGpuLlmWorkerResponse = {
      type: 'model-ready',
      modelId,
      device,
      dtype,
      vocabSize,
    }
    self.postMessage(ready)
  } catch (err) {
    const fail: WebGpuLlmWorkerResponse = {
      type: 'model-error',
      error: err instanceof Error ? err.message : String(err),
    }
    self.postMessage(fail)
  }
}

async function handleSolveLlm(
  req: Extract<WebGpuLlmWorkerRequest, { type: 'solve-llm' }>,
) {
  const { runId, grid, calibration, contextPrompt, pinnedChars, numBeams, visWeight, topK } = req
  const t0 = performance.now()

  if (!model || !tokenizer) {
    self.postMessage({
      type: 'solve-error',
      runId,
      error: 'WebGPU 本地小模型尚未加载，请先点击“加载本地模型”。',
    } satisfies WebGpuLlmWorkerResponse)
    return
  }

  try {
    self.postMessage({
      type: 'solve-progress',
      runId,
      pct: 10,
      message: '正在预渲染 3,755 国标常用字形图集...',
    } satisfies WebGpuLlmWorkerResponse)

    const { atlas, packed } = await getOrBuildAtlas3500(grid, calibration, req.assetBaseUrl || '/')
    const obsCol = toObsCol(grid)
    const targetEndX =
      calibration.targetEndX > calibration.textX + 4
        ? calibration.targetEndX
        : grid.inkBounds.x + grid.inkBounds.w

    const estChars = Math.max(
      4,
      Math.min(28, Math.ceil((targetEndX - calibration.textX) / Math.max(8, calibration.fontSize * 0.65)) + 3),
    )

    const ctxLine = contextPrompt.trim()
      ? `上下文线索：${contextPrompt.trim()}\n`
      : ''
    const prompt =
      `<|im_start|>system\n你是中文微信聊天记录还原助手。请直接输出一条自然、口语化的微信消息原文，不要加引号、编号或任何解释。<|im_end|>\n` +
      `<|im_start|>user\n${ctxLine}请直接输出这条微信消息的原文：<|im_end|>\n<|im_start|>assistant\n`

    const inputs = tokenizer(prompt)
    const promptLen = Number(inputs.input_ids.dims[inputs.input_ids.dims.length - 1])

    self.postMessage({
      type: 'solve-progress',
      runId,
      pct: 25,
      message: `正在执行 WebGPU 受约束解码 (Beam=${numBeams})...`,
    } satisfies WebGpuLlmWorkerResponse)

    let stepsRun = 0
    const processor = new MosaicPhysicalLogitsProcessor({
      promptLen,
      atlas,
      packed,
      obsCol,
      grid,
      startX: calibration.textX,
      targetEndX,
      pinnedChars,
      visWeight,
      onStep: (step) => {
        stepsRun = step
        const pct = Math.min(88, 25 + Math.round((step / estChars) * 60))
        self.postMessage({
          type: 'solve-progress',
          runId,
          pct,
          message: `WebGPU 受约束解码中（第 ${step}/${estChars} 步）...`,
        } satisfies WebGpuLlmWorkerResponse)
      },
    })

    const processorList = new LogitsProcessorList()
    processorList.push(processor)

    const beams = Math.max(1, Math.min(6, numBeams))
    const outputs = (await model.generate({
      ...inputs,
      max_new_tokens: estChars,
      num_beams: beams,
      num_return_sequences: beams,
      do_sample: false,
      logits_processor: processorList,
    })) as Tensor

    self.postMessage({
      type: 'solve-progress',
      runId,
      pct: 92,
      message: '正在进行整句物理重渲染与残差精排...',
    } satisfies WebGpuLlmWorkerResponse)

    // Decode all returned beam sequences
    const seqLen = outputs.dims[outputs.dims.length - 1]
    const numSeqs = outputs.dims.length > 1 ? outputs.dims[0] : 1
    const rawIds = outputs.data as BigInt64Array | Int32Array
    const uniqueTexts = new Set<string>()

    for (let s = 0; s < numSeqs; s++) {
      const sliceIds: number[] = []
      for (let i = promptLen; i < seqLen; i++) {
        const id = Number(rawIds[s * seqLen + i])
        if (id === eosTokenId) break
        sliceIds.push(id)
      }
      const decoded = tokenizer.decode(sliceIds, { skip_special_tokens: true }).replace(/[\r\n]/g, '').trim()
      if (decoded.length > 0) uniqueTexts.add(decoded)
    }

    const rast = await getRasterizer(req.assetBaseUrl || '/')
    const verified: RecoveryCandidate[] = Array.from(uniqueTexts).map((text, idx) => {
      const { simGrid, renderedWidth, charSpans } = renderFullStringToGrid(
        rast,
        text,
        grid,
        calibration,
        0,
        0,
      )
      const { sse, rmse, similarity } = compareGrids(grid.inkGrid, simGrid)
      // Preserve gentle LLM beam rank tie-break alongside physical SSE
      const totalScore = -sse - idx * 0.015
      return {
        text,
        rmse,
        similarity,
        lmScore: -idx,
        totalScore,
        renderedWidth,
        alignDx: 0,
        alignDy: 0,
        simGrid,
        charSpans,
      }
    })

    verified.sort((a, b) => b.totalScore - a.totalScore)
    const topCandidates = verified.slice(0, topK)

    // Build interactive slot suggestions from returned beams
    const winner = topCandidates[0]
    const slotSuggestions: CharSlotCandidate[][] = []
    if (winner) {
      const wChars = Array.from(winner.text)
      for (let i = 0; i < wChars.length; i++) {
        const alts = new Map<string, number>()
        alts.set(wChars[i], winner.similarity)
        for (const c of topCandidates) {
          const arr = Array.from(c.text)
          if (arr.length === wChars.length && arr[i] && !alts.has(arr[i])) {
            alts.set(arr[i], c.similarity)
          }
        }
        const entries = Array.from(alts.entries()).map(([char, score]) => ({
          char,
          score,
          prob: score,
        }))
        const sumP = entries.reduce((acc, e) => acc + e.prob, 0) || 1
        slotSuggestions.push(entries.map((e) => ({ ...e, prob: e.prob / sumP })))
      }
    }

    const result: RecoveryResult = {
      candidates: topCandidates,
      slotSuggestions,
      elapsedMs: Math.round(performance.now() - t0),
      statesEvaluated: stepsRun * beams * 250,
      bestAlignDx: 0,
      bestAlignDy: 0,
      usedFontSize: calibration.fontSize,
    }

    self.postMessage({
      type: 'solve-result',
      runId,
      result,
    } satisfies WebGpuLlmWorkerResponse)
  } catch (err) {
    self.postMessage({
      type: 'solve-error',
      runId,
      error: err instanceof Error ? err.message : String(err),
    } satisfies WebGpuLlmWorkerResponse)
  }
}

self.onmessage = (event: MessageEvent<WebGpuLlmWorkerRequest>) => {
  const msg = event.data
  if (msg.type === 'load-model') {
    if (loadedModelId === msg.modelId && model && tokenizer) {
      self.postMessage({
        type: 'model-ready',
        modelId: loadedModelId,
        device: 'webgpu',
        dtype: 'cached',
        vocabSize: tokenTextCache.length,
      } satisfies WebGpuLlmWorkerResponse)
      return
    }
    void handleLoadModel(msg.modelId, msg.useMirror)
  } else if (msg.type === 'solve-llm') {
    void handleSolveLlm(msg)
  } else if (msg.type === 'unload-model') {
    model = null
    tokenizer = null
    loadedModelId = null
    tokenTextCache = []
    singleCharToTokenId.clear()
  }
}
