import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Brain,
  Cpu,
  Download,
  FlaskConical,
  Play,
  RotateCcw,
  ShieldAlert,
  SlidersHorizontal,
  Wand2,
  Zap,
} from 'lucide-react'
import { CanvasWorkspace } from './components/CanvasWorkspace'
import { ResultPanel } from './components/ResultPanel'
import {
  autoDetectMosaics,
  type AutoDetectionReport,
  type DetectedMosaicRegion,
} from './engine/autoDetector'
import { CanvasTextRasterizer } from './engine/glyphAtlas'
import {
  analyzeMosaicRoi,
  cropImageData,
  estimateTextLayout,
} from './engine/imageAnalysis'
import { solveMosaic } from './engine/solver'
import type { WorkerResponse, WorkerSolveRequest } from './engine/solver.worker'
import type {
  BubbleTheme,
  ChineseDictSize,
  GridInfo,
  MosaicSamplingMode,
  RecoveryResult,
  Rect,
  SimulatedSample,
  SimulatorPreset,
  SolverMode,
  TextCalibration,
} from './engine/types'
import type {
  WebGpuLlmModelId,
  WebGpuLlmWorkerRequest,
  WebGpuLlmWorkerResponse,
} from './engine/webgpuLlm.worker'
import { checkWebGpuSupport, type WebGpuCapabilities } from './engine/webgpuPruner'
import {
  DEFAULT_WECHAT_FONT,
  generateWeChatSample,
  SIMULATOR_PRESETS,
} from './engine/wechatSimulator'

export function App() {
  // Image & Auto-Detection state
  const [imageData, setImageData] = useState<ImageData | null>(null)
  const [detectionReport, setDetectionReport] = useState<AutoDetectionReport | null>(null)
  const [selectedRegionId, setSelectedRegionId] = useState<string | null>(null)
  const [roi, setRoi] = useState<Rect | null>(null)
  const [manualDragEnabled, setManualDragEnabled] = useState(false)
  const [activeSample, setActiveSample] = useState<SimulatedSample | null>(null)

  // Simulator controls
  const [simText, setSimText] = useState(SIMULATOR_PRESETS[0].secretText)
  const [simContext, setSimContext] = useState(SIMULATOR_PRESETS[0].contextMessage)
  const [simTheme, setSimTheme] = useState<Exclude<BubbleTheme, 'auto'>>(
    SIMULATOR_PRESETS[0].theme,
  )
  const [simBlockSize, setSimBlockSize] = useState(SIMULATOR_PRESETS[0].blockSize)
  const [simFontSize, setSimFontSize] = useState(SIMULATOR_PRESETS[0].fontSize)
  const [simJpegQ, setSimJpegQ] = useState(SIMULATOR_PRESETS[0].jpegQuality)
  const [simSampling, setSimSampling] = useState<'point' | 'box'>('point')

  // Analysis & manual grid overrides
  const [bubbleTheme, setBubbleTheme] = useState<BubbleTheme>('auto')
  const [samplingModePref, setSamplingModePref] = useState<MosaicSamplingMode>('auto')
  const [manualGrid, setManualGrid] = useState<{
    blockSize: number
    offsetX: number
    offsetY: number
  } | null>(null)

  // Calibration
  const [calibration, setCalibration] = useState<TextCalibration>({
    fontFamily: DEFAULT_WECHAT_FONT,
    fontSize: 28,
    fontWeight: 400,
    textX: 10,
    baselineY: 36,
    targetEndX: 0,
    inkGain: 1,
  })

  // Solver configuration
  const [mode, setMode] = useState<SolverMode>(SIMULATOR_PRESETS[0].suggestedMode)
  const [template, setTemplate] = useState(SIMULATOR_PRESETS[0].suggestedTemplate)
  const [customCharset, setCustomCharset] = useState('')
  const [chineseDictSize, setChineseDictSize] = useState<ChineseDictSize>('full-3755')
  const [beamWidth, setBeamWidth] = useState(48)
  const [lmWeight, setLmWeight] = useState(0.35)
  const [autoAlign, setAutoAlign] = useState(true)
  const [pinnedChars, setPinnedChars] = useState<Record<number, string>>({})

  // WebGPU & Local LLM Constrained Decoding state
  const [gpuCaps, setGpuCaps] = useState<WebGpuCapabilities | null>(null)
  const [llmModelId, setLlmModelId] = useState<WebGpuLlmModelId>(
    'onnx-community/Qwen2.5-0.5B-Instruct',
  )
  const [useHfMirror, setUseHfMirror] = useState(true)
  const [llmContextPrompt, setLlmContextPrompt] = useState('')
  const [llmVisWeight, setLlmVisWeight] = useState(9.0)
  const [llmNumBeams, setLlmNumBeams] = useState(4)
  const [llmStatus, setLlmStatus] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle')
  const [llmLoadInfo, setLlmLoadInfo] = useState<{
    status: string
    file?: string
    progress?: number
  } | null>(null)
  const [llmDeviceLabel, setLlmDeviceLabel] = useState<string | null>(null)

  // Execution state
  const [isSolving, setIsSolving] = useState(false)
  const [progress, setProgress] = useState<{ pct: number; message: string } | null>(null)
  const [result, setResult] = useState<RecoveryResult | null>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [calibrationHint, setCalibrationHint] = useState<string | null>(null)

  const workerRef = useRef<Worker | null>(null)
  const llmWorkerRef = useRef<Worker | null>(null)
  const runIdRef = useRef(0)

  // Probe browser WebGPU support on mount
  useEffect(() => {
    void checkWebGpuSupport().then(setGpuCaps)
    return () => {
      llmWorkerRef.current?.terminate()
      llmWorkerRef.current = null
    }
  }, [])

  // Lazily create WebGPU LLM worker only when the user chooses to load a local model
  const ensureLlmWorker = useCallback(() => {
    if (llmWorkerRef.current) return llmWorkerRef.current
    const worker = new Worker(new URL('./engine/webgpuLlm.worker.ts', import.meta.url), {
      type: 'module',
    })
    worker.onmessage = (ev: MessageEvent<WebGpuLlmWorkerResponse>) => {
      const msg = ev.data
      if (msg.type === 'model-progress') {
        setLlmLoadInfo({
          status: msg.status,
          file: msg.file,
          progress: msg.progress,
        })
      } else if (msg.type === 'model-ready') {
        setLlmStatus('ready')
        setLlmLoadInfo(null)
        setLlmDeviceLabel(`${msg.device.toUpperCase()} · ${msg.dtype}`)
      } else if (msg.type === 'model-error') {
        setLlmStatus('error')
        setLlmLoadInfo(null)
        setErrorMsg(`本地模型加载失败：${msg.error}`)
      } else if (msg.type === 'solve-progress') {
        if (msg.runId !== runIdRef.current) return
        setProgress({ pct: msg.pct, message: msg.message })
      } else if (msg.type === 'solve-result') {
        if (msg.runId !== runIdRef.current) return
        setResult(msg.result)
        setIsSolving(false)
        setProgress(null)
      } else if (msg.type === 'solve-error') {
        if (msg.runId !== runIdRef.current) return
        setErrorMsg(msg.error)
        setIsSolving(false)
        setProgress(null)
      }
    }
    llmWorkerRef.current = worker
    return worker
  }, [])

  const handleLoadLocalLlm = useCallback(() => {
    setErrorMsg(null)
    setLlmStatus('loading')
    setLlmLoadInfo({ status: '正在初始化 WebGPU 推理工作线程...', progress: 1 })
    const worker = ensureLlmWorker()
    const req: WebGpuLlmWorkerRequest = {
      type: 'load-model',
      modelId: llmModelId,
      useMirror: useHfMirror,
    }
    worker.postMessage(req)
  }, [ensureLlmWorker, llmModelId, useHfMirror])

  // Initialize Web Worker
  useEffect(() => {
    try {
      const worker = new Worker(new URL('./engine/solver.worker.ts', import.meta.url), {
        type: 'module',
      })
      worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
        const msg = ev.data
        if (msg.runId !== runIdRef.current) return
        if (msg.type === 'progress') {
          setProgress({ pct: msg.pct, message: msg.message })
        } else if (msg.type === 'result') {
          setResult(msg.result)
          setIsSolving(false)
          setProgress(null)
        } else if (msg.type === 'error') {
          setErrorMsg(msg.error)
          setIsSolving(false)
          setProgress(null)
        }
      }
      workerRef.current = worker
      return () => {
        worker.terminate()
        workerRef.current = null
      }
    } catch {
      workerRef.current = null
    }
  }, [])

  // Compute GridInfo whenever imageData / roi / theme / manualGrid / samplingModePref changes
  const gridInfo: GridInfo | null = useMemo(() => {
    if (!imageData || !roi) return null
    const cropped = cropImageData(imageData, roi)
    return analyzeMosaicRoi(cropped, bubbleTheme, manualGrid ?? undefined, samplingModePref)
  }, [imageData, roi, bubbleTheme, manualGrid, samplingModePref])

  // Apply a selected auto-detected region to ROI & calibration
  const applyDetectedRegion = useCallback((region: DetectedMosaicRegion) => {
    setSelectedRegionId(region.id)
    setRoi(region.roi)
    setManualGrid(null)
    setResult(null)
    setPinnedChars({})
    setCalibration((prev) => ({
      ...prev,
      fontSize: region.layout.fontSize,
      textX: region.layout.textX,
      baselineY: region.layout.baselineY,
      targetEndX: region.layout.targetEndX,
    }))
    setAutoAlign(true)
  }, [])

  // Run full zero-selection auto-detection on any ImageData
  const runAutoDetect = useCallback(
    (data: ImageData, theme: BubbleTheme = 'auto') => {
      const report = autoDetectMosaics(data, theme, samplingModePref)
      setDetectionReport(report)
      setManualDragEnabled(false)

      if (report.regions.length > 0) {
        const first = report.regions[0]
        applyDetectedRegion(first)
        const modeLabel = first.gridInfo.samplingMode === 'point' ? '微信点采样' : '块均值'
        const fontNote = report.detectedClearFontSize
          ? `，从明文自标定字号 ${report.detectedClearFontSize}px`
          : `，估算字号 ${first.layout.fontSize}px`
        setCalibrationHint(
          `全自动定位完成（${report.elapsedMs}ms）：检出 ${report.regions.length} 处马赛克（B=${report.dominantBlockSize}px · ${modeLabel}${fontNote}）。`,
        )
      } else {
        setSelectedRegionId(null)
        setRoi(null)
        setCalibrationHint(
          '未能自动检出明显的规则像素马赛克（可能是纯色涂抹、花纹码或重度模糊），可点击上方“手动补选”强制框选区域尝试。',
        )
      }
      return report
    },
    [applyDetectedRegion, samplingModePref],
  )

  // Trigger solve (runs in Web Worker; falls back cleanly to main thread if needed)
  const runSolve = useCallback(
    (overrides?: {
      grid?: GridInfo
      cal?: TextCalibration
      pins?: Record<number, string>
      mode?: SolverMode
      template?: string
    }) => {
      const targetGrid = overrides?.grid ?? gridInfo
      if (!targetGrid) return
      const targetCal = overrides?.cal ?? calibration
      const activePins = overrides?.pins ?? pinnedChars
      const activeMode = overrides?.mode ?? mode
      const activeTemplate = overrides?.template ?? template

      setErrorMsg(null)
      setIsSolving(true)
      setProgress({ pct: 5, message: '启动本地求解器...' })

      const runId = ++runIdRef.current

      // Route to WebGPU Local LLM Constrained Decoder when in 'webgpu-llm' mode
      if (activeMode === 'webgpu-llm') {
        if (llmStatus !== 'ready' || !llmWorkerRef.current) {
          setErrorMsg('请先点击上方“加载本地 WebGPU 模型”完成初始化（下载后永久缓存在浏览器本地）。')
          setIsSolving(false)
          setProgress(null)
          return
        }
        const req: WebGpuLlmWorkerRequest = {
          type: 'solve-llm',
          runId,
          grid: targetGrid,
          calibration: targetCal,
          contextPrompt: llmContextPrompt,
          pinnedChars: activePins,
          numBeams: llmNumBeams,
          visWeight: llmVisWeight,
          topK: 10,
        }
        llmWorkerRef.current.postMessage(req)
        return
      }

      const config = {
        mode: activeMode,
        template: activeTemplate,
        customCharset,
        chineseDictSize,
        pinnedChars: activePins,
        beamWidth,
        lmWeight,
        autoAlign,
        topK: 15,
      }

      if (workerRef.current && typeof OffscreenCanvas !== 'undefined') {
        const req: WorkerSolveRequest = {
          type: 'solve',
          runId,
          grid: targetGrid,
          calibration: targetCal,
          config,
        }
        workerRef.current.postMessage(req)
      } else {
        setTimeout(() => {
          try {
            const rast = new CanvasTextRasterizer()
            const res = solveMosaic(rast, targetGrid, targetCal, config)
            if (runId === runIdRef.current) {
              setResult(res)
              setIsSolving(false)
              setProgress(null)
            }
          } catch (err) {
            if (runId === runIdRef.current) {
              setErrorMsg(err instanceof Error ? err.message : String(err))
              setIsSolving(false)
              setProgress(null)
            }
          }
        }, 20)
      }
    },
    [
      gridInfo,
      calibration,
      pinnedChars,
      mode,
      template,
      customCharset,
      chineseDictSize,
      beamWidth,
      lmWeight,
      autoAlign,
      llmStatus,
      llmContextPrompt,
      llmNumBeams,
      llmVisWeight,
    ],
  )

  // Load a simulator sample — ALWAYS uses true zero-selection autoDetectMosaics!
  const loadSample = useCallback(
    async (opts: {
      contextMessage: string
      secretText: string
      extraSecretText?: string
      theme: Exclude<BubbleTheme, 'auto'>
      blockSize: number
      fontSize: number
      jpegQuality: number
      suggestedMode?: SolverMode
      suggestedTemplate?: string
      autoRunSolve?: boolean
    }) => {
      setErrorMsg(null)
      setResult(null)
      setPinnedChars({})
      setManualGrid(null)

      const sample = await generateWeChatSample({
        contextMessage: opts.contextMessage,
        secretText: opts.secretText,
        extraSecretText: opts.extraSecretText,
        theme: opts.theme,
        blockSize: opts.blockSize,
        fontSize: opts.fontSize,
        samplingMode: simSampling,
        jpegQuality: opts.jpegQuality,
      })

      setActiveSample(sample)
      setImageData(sample.imageData)
      setBubbleTheme('auto')

      const nextMode = opts.suggestedMode ?? mode
      const nextTemplate = opts.suggestedTemplate ?? template
      if (opts.suggestedMode) setMode(opts.suggestedMode)
      if (opts.suggestedTemplate !== undefined) setTemplate(opts.suggestedTemplate)

      const report = runAutoDetect(sample.imageData, 'auto')
      if (opts.autoRunSolve && report.regions.length > 0) {
        const first = report.regions[0]
        const nextCal: TextCalibration = {
          fontFamily: DEFAULT_WECHAT_FONT,
          fontSize: first.layout.fontSize,
          fontWeight: 400,
          textX: first.layout.textX,
          baselineY: first.layout.baselineY,
          targetEndX: first.layout.targetEndX,
          inkGain: 1,
        }
        runSolve({
          grid: first.gridInfo,
          cal: nextCal,
          pins: {},
          mode: nextMode,
          template: nextTemplate,
        })
      }
    },
    [mode, template, simSampling, runAutoDetect, runSolve],
  )

  // Generate default Astra-like sample on initial mount & auto-detect without manual selection
  useEffect(() => {
    const first = SIMULATOR_PRESETS[0]
    void loadSample({
      contextMessage: first.contextMessage,
      secretText: first.secretText,
      theme: first.theme,
      blockSize: first.blockSize,
      fontSize: first.fontSize,
      jpegQuality: first.jpegQuality,
      suggestedMode: first.suggestedMode,
      suggestedTemplate: first.suggestedTemplate,
      autoRunSolve: true,
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Handle uploaded or pasted image file -> instant zero-selection auto-detect!
  const loadImageFile = useCallback(
    (file: File) => {
      const url = URL.createObjectURL(file)
      const img = new Image()
      img.onload = () => {
        const canvas = document.createElement('canvas')
        canvas.width = img.naturalWidth
        canvas.height = img.naturalHeight
        const ctx = canvas.getContext('2d', { willReadFrequently: true })!
        ctx.drawImage(img, 0, 0)
        const data = ctx.getImageData(0, 0, canvas.width, canvas.height)
        URL.revokeObjectURL(url)

        setActiveSample(null)
        setImageData(data)
        setResult(null)
        setPinnedChars({})
        setManualGrid(null)
        setErrorMsg(null)
        setBubbleTheme('auto')

        runAutoDetect(data, 'auto')
      }
      img.src = url
    },
    [runAutoDetect],
  )

  // Global Cmd+V / Ctrl+V paste support
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items
      if (!items) return
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          const file = item.getAsFile()
          if (file) {
            loadImageFile(file)
            break
          }
        }
      }
    }
    window.addEventListener('paste', onPaste)
    return () => window.removeEventListener('paste', onPaste)
  }, [loadImageFile])

  // Optional manual fallback drag handler
  const handleManualRoiChange = (newRoi: Rect) => {
    setSelectedRegionId(null)
    setRoi(newRoi)
    setManualGrid(null)
    setResult(null)
    setPinnedChars({})
    if (imageData) {
      const cropped = cropImageData(imageData, newRoi)
      const g = analyzeMosaicRoi(cropped, bubbleTheme)
      const est = estimateTextLayout(g)
      setCalibration((prev) => ({
        ...prev,
        fontSize: detectionReport?.detectedClearFontSize ?? est.fontSize,
        textX: est.textX,
        baselineY: est.baselineY,
        targetEndX: est.targetEndX,
      }))
    }
  }

  const handleSelectRegion = (region: DetectedMosaicRegion) => {
    applyDetectedRegion(region)
    // For multi-bubble preset, auto-switch mode if region #2 is pure digits
    if (activeSample && activeSample.secretTexts.length >= region.index) {
      const targetTruth = activeSample.secretTexts[region.index - 1]
      if (/^\d+$/.test(targetTruth)) {
        setMode('digits')
      }
    }
  }

  const handlePinChar = (idx: number, char: string | null) => {
    const next = { ...pinnedChars }
    if (char === null) {
      delete next[idx]
    } else {
      next[idx] = char
    }
    setPinnedChars(next)
    runSolve({ pins: next })
  }

  const applyPreset = (preset: SimulatorPreset) => {
    setSimText(preset.secretText)
    setSimContext(preset.contextMessage)
    setSimTheme(preset.theme)
    setSimBlockSize(preset.blockSize)
    setSimFontSize(preset.fontSize)
    setSimJpegQ(preset.jpegQuality)
    void loadSample({
      contextMessage: preset.contextMessage,
      secretText: preset.secretText,
      extraSecretText: preset.extraSecretText,
      theme: preset.theme,
      blockSize: preset.blockSize,
      fontSize: preset.fontSize,
      jpegQuality: preset.jpegQuality,
      suggestedMode: preset.suggestedMode,
      suggestedTemplate: preset.suggestedTemplate,
      autoRunSolve: true,
    })
  }

  // Match ground truth text to currently selected auto-detected region index
  const activeGroundTruthText = useMemo(() => {
    if (!activeSample) return null
    const reg = detectionReport?.regions.find((r) => r.id === selectedRegionId)
    if (reg && activeSample.secretTexts[reg.index - 1]) {
      return activeSample.secretTexts[reg.index - 1]
    }
    return activeSample.groundTruth.text
  }, [activeSample, detectionReport, selectedRegionId])

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      {/* Header */}
      <header className="border-b border-zinc-800/80 bg-zinc-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-emerald-500/15 ring-1 ring-emerald-500/40">
              <Cpu className="h-5 w-5 text-emerald-400" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-zinc-50">
                  MaskScope
                </h1>
                <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-medium text-emerald-300 ring-1 ring-emerald-500/30">
                  无需框选 · 纯前端零大模型
                </span>
              </div>
              <p className="text-xs text-zinc-400">
                传图即自动定位马赛克与明文字号：全图平坦块周期检测 + Box Filter 线性叠加 + Beam Search
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 rounded-lg border border-zinc-800 bg-zinc-900/70 px-3 py-1.5 text-[11px] text-zinc-400">
            <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-amber-400" />
            <span>100% 浏览器本地计算 · 图片绝不上传服务器 · 仅用于隐私打码风险自查</span>
          </div>
        </div>
      </header>

      {/* Main 2-column Forensic Workbench */}
      <main className="mx-auto grid max-w-7xl grid-cols-1 gap-5 px-4 py-5 lg:grid-cols-12">
        {/* Left 7 cols: Image Canvas + Simulator Bench */}
        <section className="flex flex-col gap-4 lg:col-span-7">
          <CanvasWorkspace
            imageData={imageData}
            detectionReport={detectionReport}
            selectedRegionId={selectedRegionId}
            roi={roi}
            gridInfo={gridInfo}
            manualDragEnabled={manualDragEnabled}
            onToggleManualDrag={() => setManualDragEnabled((v) => !v)}
            onSelectDetectedRegion={handleSelectRegion}
            onRedetect={() => {
              if (imageData) runAutoDetect(imageData, bubbleTheme)
            }}
            onRoiChange={handleManualRoiChange}
            onImageUpload={loadImageFile}
          />

          {/* Built-in WeChat Mosaic Simulator Bench */}
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-3.5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <FlaskConical className="h-4 w-4 text-emerald-400" />
                <h2 className="text-xs font-semibold text-zinc-200">
                  内置微信打码测试台（所有样本均走真实全自动无框选检测）
                </h2>
              </div>
            </div>

            {/* Preset Pills */}
            <div className="mb-3 flex flex-wrap gap-1.5">
              {SIMULATOR_PRESETS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => applyPreset(p)}
                  title={p.description}
                  className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-300 transition hover:border-emerald-500/40 hover:bg-emerald-500/10 hover:text-emerald-200"
                >
                  {p.label}
                </button>
              ))}
            </div>

            {/* Custom Simulator Form */}
            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-12">
              <div className="sm:col-span-5">
                <label className="mb-1 block text-[11px] text-zinc-400">打码原文</label>
                <input
                  type="text"
                  value={simText}
                  onChange={(e) => setSimText(e.target.value)}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100 outline-none focus:border-emerald-500"
                  placeholder="输入任意测试文字..."
                />
              </div>

              <div className="sm:col-span-3">
                <label className="mb-1 block text-[11px] text-zinc-400">气泡配色</label>
                <select
                  value={simTheme}
                  onChange={(e) => setSimTheme(e.target.value as Exclude<BubbleTheme, 'auto'>)}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-xs text-zinc-100 outline-none focus:border-emerald-500"
                >
                  <option value="wechat-green">微信绿底</option>
                  <option value="wechat-white">微信白底</option>
                  <option value="wechat-dark-gray">深色灰底</option>
                  <option value="wechat-dark-green">深色绿底</option>
                </select>
              </div>

              <div className="sm:col-span-2">
                <label className="mb-1 block text-[11px] text-zinc-400">
                  马赛克 {simBlockSize}px
                </label>
                <input
                  type="range"
                  min={4}
                  max={14}
                  step={1}
                  value={simBlockSize}
                  onChange={(e) => setSimBlockSize(Number(e.target.value))}
                  className="mt-1.5 w-full accent-emerald-500"
                />
              </div>

              <div className="flex items-end sm:col-span-2">
                <button
                  type="button"
                  onClick={() =>
                    void loadSample({
                      contextMessage: simContext,
                      secretText: simText,
                      theme: simTheme,
                      blockSize: simBlockSize,
                      fontSize: simFontSize,
                      jpegQuality: simJpegQ,
                      autoRunSolve: false,
                    })
                  }
                  className="inline-flex w-full items-center justify-center gap-1 rounded-lg bg-zinc-800 px-2.5 py-1.5 text-xs font-medium text-zinc-100 ring-1 ring-zinc-700 transition hover:bg-zinc-700"
                >
                  <Wand2 className="h-3.5 w-3.5 text-emerald-400" />
                  生成并检测
                </button>
              </div>
            </div>

            <div className="mt-2 flex flex-wrap items-center gap-4 text-[11px] text-zinc-500">
              <span>
                字号：
                <input
                  type="number"
                  min={16}
                  max={44}
                  value={simFontSize}
                  onChange={(e) => setSimFontSize(Number(e.target.value))}
                  className="ml-1 w-12 rounded border border-zinc-800 bg-zinc-950 px-1.5 py-0.5 font-mono text-zinc-300"
                />{' '}
                px
              </span>
              <span>
                马赛克算子：
                <select
                  value={simSampling}
                  onChange={(e) => setSimSampling(e.target.value as 'point' | 'box')}
                  className="ml-1 rounded border border-zinc-800 bg-zinc-950 px-1.5 py-0.5 font-mono text-zinc-300"
                >
                  <option value="point">微信原生点采样 (2×2)</option>
                  <option value="box">传统块均值 (Box)</option>
                </select>
              </span>
              <span>
                JPEG 压缩质量：
                <select
                  value={simJpegQ}
                  onChange={(e) => setSimJpegQ(Number(e.target.value))}
                  className="ml-1 rounded border border-zinc-800 bg-zinc-950 px-1.5 py-0.5 font-mono text-zinc-300"
                >
                  <option value={1}>1.0 (无损 PNG)</option>
                  <option value={0.95}>0.95 (高清截图)</option>
                  <option value={0.85}>0.85 (微信常规转发)</option>
                  <option value={0.7}>0.70 (重度压缩)</option>
                </select>
              </span>
            </div>
          </div>
        </section>

        {/* Right 5 cols: Controls + Live Results */}
        <section className="flex flex-col gap-4 lg:col-span-5">
          {/* Solver Controls Card */}
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-3.5">
            {/* Mode Tabs */}
            <div className="mb-3 grid grid-cols-5 gap-1 rounded-lg bg-zinc-950 p-1">
              {(
                [
                  { id: 'template', label: '模板填空' },
                  { id: 'digits', label: '纯数字' },
                  { id: 'alphanumeric', label: '字母数字' },
                  { id: 'chinese', label: '中文3755' },
                  { id: 'webgpu-llm', label: 'WebGPU AI' },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setMode(tab.id)}
                  className={`rounded-md py-1.5 text-[11px] font-medium transition ${
                    mode === tab.id
                      ? tab.id === 'webgpu-llm'
                        ? 'bg-violet-500/20 text-violet-200 ring-1 ring-violet-500/40'
                        : 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40'
                      : 'text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            {mode === 'template' && (
              <div className="mb-3">
                <label className="mb-1 flex items-center justify-between text-[11px] text-zinc-400">
                  <span>还原模板</span>
                  <span className="font-mono text-[10px] text-zinc-500">
                    #=数字 ?=字母数字 a=小写 A=大写
                  </span>
                </label>
                <input
                  type="text"
                  value={template}
                  onChange={(e) => setTemplate(e.target.value)}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-sm text-zinc-100 outline-none focus:border-emerald-500"
                  placeholder="例：合同金额是####万 或 138########"
                />
              </div>
            )}

            {mode === 'chinese' && (
              <div className="mb-3 space-y-2 rounded-lg border border-zinc-800 bg-zinc-950/70 px-2.5 py-2 text-[11px] text-zinc-400">
                <div className="flex items-center justify-between gap-2">
                  <span>汉字候选库（预剪枝加速）</span>
                  <div className="flex rounded-md bg-zinc-900 p-0.5">
                    <button
                      type="button"
                      onClick={() => setChineseDictSize('fast-650')}
                      className={`rounded px-2 py-0.5 text-[10px] transition ${
                        chineseDictSize === 'fast-650'
                          ? 'bg-emerald-500/20 text-emerald-300'
                          : 'text-zinc-400 hover:text-zinc-200'
                      }`}
                    >
                      高频 650 字
                    </button>
                    <button
                      type="button"
                      onClick={() => setChineseDictSize('full-3755')}
                      className={`rounded px-2 py-0.5 text-[10px] transition ${
                        chineseDictSize === 'full-3755'
                          ? 'bg-emerald-500/20 text-emerald-300'
                          : 'text-zinc-400 hover:text-zinc-200'
                      }`}
                    >
                      国标全量 3755 字
                    </button>
                  </div>
                </div>
                <div>
                  <div className="flex items-center justify-between">
                    <span>内置二元词频权重（防碰撞）</span>
                    <span className="font-mono text-emerald-300">{lmWeight.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={lmWeight}
                    onChange={(e) => setLmWeight(Number(e.target.value))}
                    className="mt-1 w-full accent-emerald-500"
                  />
                </div>
              </div>
            )}

            {mode === 'webgpu-llm' && (
              <div className="mb-3 space-y-2.5 rounded-lg border border-violet-500/30 bg-violet-950/15 p-2.5 text-[11px]">
                <div className="flex flex-wrap items-center justify-between gap-1.5">
                  <span className="inline-flex items-center gap-1.5 font-semibold text-violet-200">
                    <Brain className="h-3.5 w-3.5 text-violet-400" />
                    WebGPU 本地小模型受约束解码
                  </span>
                  <span
                    className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[10px] ${
                      gpuCaps?.supported
                        ? 'bg-emerald-500/15 text-emerald-300'
                        : 'bg-amber-500/15 text-amber-300'
                    }`}
                  >
                    <Zap className="h-2.5 w-2.5" />
                    {gpuCaps
                      ? gpuCaps.supported
                        ? `WebGPU${gpuCaps.hasF16 ? '·FP16' : ''} 就绪`
                        : '无 WebGPU (将回退 WASM)'
                      : '检测 GPU...'}
                  </span>
                </div>

                <div className="grid grid-cols-12 gap-2">
                  <div className="col-span-7">
                    <label className="text-zinc-400">本地模型（按需下载并缓存浏览器）</label>
                    <select
                      value={llmModelId}
                      disabled={llmStatus === 'loading'}
                      onChange={(e) => {
                        setLlmModelId(e.target.value as WebGpuLlmModelId)
                        setLlmStatus('idle')
                      }}
                      className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-950 px-1.5 py-1 text-zinc-100"
                    >
                      <option value="onnx-community/Qwen2.5-0.5B-Instruct">
                        Qwen2.5-0.5B (约350MB·极速)
                      </option>
                      <option value="onnx-community/Qwen2.5-1.5B-Instruct">
                        Qwen2.5-1.5B (约950MB·更强语义)
                      </option>
                    </select>
                  </div>

                  <div className="col-span-5 flex flex-col justify-end">
                    <button
                      type="button"
                      disabled={llmStatus === 'loading'}
                      onClick={handleLoadLocalLlm}
                      className={`inline-flex w-full items-center justify-center gap-1 rounded-lg px-2 py-1.5 font-medium transition ${
                        llmStatus === 'ready'
                          ? 'bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/40'
                          : 'bg-violet-500 text-zinc-950 hover:bg-violet-400 disabled:opacity-50'
                      }`}
                    >
                      <Download className="h-3.5 w-3.5" />
                      {llmStatus === 'ready'
                        ? `已就绪 (${llmDeviceLabel})`
                        : llmStatus === 'loading'
                          ? '加载中...'
                          : '加载本地模型'}
                    </button>
                  </div>
                </div>

                {llmStatus === 'loading' && llmLoadInfo && (
                  <div className="space-y-1 rounded bg-zinc-950/80 p-2">
                    <div className="flex items-center justify-between text-[10px] text-zinc-300">
                      <span className="truncate">{llmLoadInfo.file ?? llmLoadInfo.status}</span>
                      {typeof llmLoadInfo.progress === 'number' && (
                        <span className="font-mono text-violet-300">
                          {Math.round(llmLoadInfo.progress)}%
                        </span>
                      )}
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                      <div
                        className="h-full rounded-full bg-violet-400 transition-all duration-150"
                        style={{ width: `${Math.min(100, llmLoadInfo.progress ?? 5)}%` }}
                      />
                    </div>
                  </div>
                )}

                <div>
                  <label className="text-zinc-400">上下文线索（可选，大幅提升专业长文语义命中）</label>
                  <input
                    type="text"
                    value={llmContextPrompt}
                    onChange={(e) => setLlmContextPrompt(e.target.value)}
                    placeholder="例：正在讨论相机端到端虚化与深度图预测网络..."
                    className="mt-0.5 w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs text-zinc-100 outline-none focus:border-violet-400"
                  />
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] text-zinc-400">
                  <label className="inline-flex cursor-pointer items-center gap-1">
                    <input
                      type="checkbox"
                      checked={useHfMirror}
                      onChange={(e) => setUseHfMirror(e.target.checked)}
                      className="accent-violet-500"
                    />
                    使用国内镜像 (hf-mirror)
                  </label>
                  <div className="flex items-center gap-2">
                    <span>
                      物理约束 {llmVisWeight.toFixed(0)}
                      <input
                        type="range"
                        min={2}
                        max={20}
                        step={1}
                        value={llmVisWeight}
                        onChange={(e) => setLlmVisWeight(Number(e.target.value))}
                        className="ml-1 w-14 align-middle accent-violet-500"
                      />
                    </span>
                    <span>
                      Beam
                      <select
                        value={llmNumBeams}
                        onChange={(e) => setLlmNumBeams(Number(e.target.value))}
                        className="ml-1 rounded border border-zinc-800 bg-zinc-950 px-1 py-0.5 font-mono text-zinc-200"
                      >
                        <option value={2}>2</option>
                        <option value={4}>4</option>
                        <option value={6}>6</option>
                      </select>
                    </span>
                  </div>
                </div>
              </div>
            )}

            {/* Calibration Fine-Tuning (collapsed by default since auto-detection handles it!) */}
            <details className="mb-3 rounded-lg border border-zinc-800 bg-zinc-950/60">
              <summary className="flex cursor-pointer items-center justify-between px-2.5 py-2 text-xs font-medium text-zinc-300">
                <span className="inline-flex items-center gap-1.5">
                  <SlidersHorizontal className="h-3.5 w-3.5 text-zinc-400" />
                  高级标定参数（已自动识别，按需微调）
                </span>
                <span className="font-mono text-[11px] text-zinc-500">
                  {calibration.fontSize}px · B={gridInfo?.blockSize ?? '-'}
                </span>
              </summary>

              <div className="grid grid-cols-3 gap-2 border-t border-zinc-800/80 p-2.5 text-[11px]">
                <div>
                  <label className="text-zinc-500">气泡底色</label>
                  <select
                    value={bubbleTheme}
                    onChange={(e) => setBubbleTheme(e.target.value as BubbleTheme)}
                    className="mt-0.5 w-full rounded border border-zinc-800 bg-zinc-900 px-1.5 py-1 text-zinc-200"
                  >
                    <option value="auto">自动识别</option>
                    <option value="wechat-green">微信绿</option>
                    <option value="wechat-white">微信白</option>
                    <option value="wechat-dark-gray">深色灰</option>
                    <option value="wechat-dark-green">深色绿</option>
                  </select>
                </div>

                <div>
                  <label className="text-zinc-500">字号 (px)</label>
                  <input
                    type="number"
                    min={12}
                    max={64}
                    value={calibration.fontSize}
                    onChange={(e) =>
                      setCalibration((p) => ({ ...p, fontSize: Number(e.target.value) || 24 }))
                    }
                    className="mt-0.5 w-full rounded border border-zinc-800 bg-zinc-900 px-1.5 py-1 font-mono text-zinc-200"
                  />
                </div>

                <div>
                  <label className="text-zinc-500">Beam 宽度</label>
                  <input
                    type="number"
                    min={8}
                    max={200}
                    step={8}
                    value={beamWidth}
                    onChange={(e) => setBeamWidth(Math.max(8, Number(e.target.value) || 48))}
                    className="mt-0.5 w-full rounded border border-zinc-800 bg-zinc-900 px-1.5 py-1 font-mono text-zinc-200"
                  />
                </div>

                <div>
                  <label className="text-zinc-500">采样算子</label>
                  <select
                    value={samplingModePref}
                    onChange={(e) => setSamplingModePref(e.target.value as MosaicSamplingMode)}
                    className="mt-0.5 w-full rounded border border-zinc-800 bg-zinc-900 px-1.5 py-1 text-zinc-200"
                  >
                    <option value="auto">自动判别</option>
                    <option value="point">微信点采样</option>
                    <option value="box">块均值 Box</option>
                  </select>
                </div>

                <div>
                  <label className="text-zinc-500">块大小 B</label>
                  <input
                    type="number"
                    min={2}
                    max={24}
                    value={manualGrid?.blockSize ?? gridInfo?.blockSize ?? 8}
                    onChange={(e) => {
                      const B = Math.max(2, Number(e.target.value) || 8)
                      setManualGrid({
                        blockSize: B,
                        offsetX: (manualGrid?.offsetX ?? gridInfo?.offsetX ?? 0) % B,
                        offsetY: (manualGrid?.offsetY ?? gridInfo?.offsetY ?? 0) % B,
                      })
                    }}
                    className="mt-0.5 w-full rounded border border-zinc-800 bg-zinc-900 px-1.5 py-1 font-mono text-zinc-200"
                  />
                </div>

                <div>
                  <label className="text-zinc-500">起点 X / 基线 Y</label>
                  <div className="mt-0.5 flex gap-1">
                    <input
                      type="number"
                      value={calibration.textX}
                      onChange={(e) =>
                        setCalibration((p) => ({ ...p, textX: Number(e.target.value) || 0 }))
                      }
                      className="w-1/2 rounded border border-zinc-800 bg-zinc-900 px-1 py-1 font-mono text-zinc-200"
                    />
                    <input
                      type="number"
                      value={calibration.baselineY}
                      onChange={(e) =>
                        setCalibration((p) => ({ ...p, baselineY: Number(e.target.value) || 0 }))
                      }
                      className="w-1/2 rounded border border-zinc-800 bg-zinc-900 px-1 py-1 font-mono text-zinc-200"
                    />
                  </div>
                </div>

                <div className="flex flex-col justify-end">
                  <label className="inline-flex cursor-pointer items-center gap-1.5 text-zinc-300">
                    <input
                      type="checkbox"
                      checked={autoAlign}
                      onChange={(e) => setAutoAlign(e.target.checked)}
                      className="accent-emerald-500"
                    />
                    自动相位对齐
                  </label>
                  {manualGrid && (
                    <button
                      type="button"
                      onClick={() => setManualGrid(null)}
                      className="mt-1 inline-flex items-center gap-0.5 text-[10px] text-emerald-400 hover:underline"
                    >
                      <RotateCcw className="h-2.5 w-2.5" /> 恢复自动网格
                    </button>
                  )}
                </div>

                <div className="col-span-3">
                  <label className="text-zinc-500">自定义候选字符集（留空使用模式默认）</label>
                  <input
                    type="text"
                    value={customCharset}
                    onChange={(e) => setCustomCharset(e.target.value)}
                    placeholder="如仅猜特定词库，可直接填入候选字..."
                    className="mt-0.5 w-full rounded border border-zinc-800 bg-zinc-900 px-2 py-1 font-mono text-zinc-200 outline-none focus:border-emerald-500"
                  />
                </div>
              </div>
            </details>

            {calibrationHint && (
              <div className="mb-3 rounded-lg border border-sky-500/30 bg-sky-500/10 px-2.5 py-1.5 text-[11px] text-sky-200">
                {calibrationHint}
              </div>
            )}

            {errorMsg && (
              <div className="mb-3 rounded-lg border border-rose-500/40 bg-rose-500/10 px-2.5 py-1.5 text-xs text-rose-200">
                {errorMsg}
              </div>
            )}

            {/* Primary Solve Button */}
            <button
              type="button"
              disabled={isSolving || !gridInfo || (mode === 'webgpu-llm' && llmStatus !== 'ready')}
              onClick={() => runSolve()}
              className={`inline-flex w-full items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-sm font-semibold text-zinc-950 shadow-lg transition disabled:cursor-not-allowed disabled:opacity-50 ${
                mode === 'webgpu-llm'
                  ? 'bg-violet-400 shadow-violet-500/20 hover:bg-violet-300'
                  : 'bg-emerald-500 shadow-emerald-500/20 hover:bg-emerald-400'
              }`}
            >
              <Play className="h-4 w-4 fill-current" />
              {isSolving
                ? progress?.message ?? '求解中...'
                : mode === 'webgpu-llm'
                  ? '开始 WebGPU 受约束解码'
                  : '开始本地还原（零大模型）'}
            </button>

            {isSolving && progress && (
              <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                <div
                  className="h-full rounded-full bg-emerald-400 transition-all duration-150"
                  style={{ width: `${progress.pct}%` }}
                />
              </div>
            )}
          </div>

          {/* Results & Forensic Residual View */}
          <ResultPanel
            gridInfo={gridInfo}
            result={result}
            pinnedChars={pinnedChars}
            groundTruthText={activeGroundTruthText}
            onPinChar={handlePinChar}
            onClearPins={() => {
              setPinnedChars({})
              runSolve({ pins: {} })
            }}
          />
        </section>
      </main>
    </div>
  )
}

export default App
