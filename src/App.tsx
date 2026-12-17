import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowLeft,
  Brain,
  Cpu,
  Download,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Upload,
  Wand2,
  Zap,
} from 'lucide-react'
import { CanvasWorkspace } from './components/CanvasWorkspace'
import { LandingView } from './components/LandingView'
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

type SimpleTab = 'digits-template' | 'chinese' | 'webgpu-llm'

export function App() {
  // Core image & auto-detection state (null imageData => clean LandingView)
  const [imageData, setImageData] = useState<ImageData | null>(null)
  const [detectionReport, setDetectionReport] = useState<AutoDetectionReport | null>(null)
  const [selectedRegionId, setSelectedRegionId] = useState<string | null>(null)
  const [roi, setRoi] = useState<Rect | null>(null)
  const [manualDragEnabled, setManualDragEnabled] = useState(false)
  const [activeSample, setActiveSample] = useState<SimulatedSample | null>(null)

  // Simple 3-tab mode state
  const [simpleTab, setSimpleTab] = useState<SimpleTab>('digits-template')
  const [allowLetters, setAllowLetters] = useState(false)
  const [template, setTemplate] = useState('')
  const [chineseDictSize, setChineseDictSize] = useState<ChineseDictSize>('full-3755')

  // Expert/advanced calibration controls (tucked inside collapsed drawer)
  const [bubbleTheme, setBubbleTheme] = useState<BubbleTheme>('auto')
  const [samplingModePref, setSamplingModePref] = useState<MosaicSamplingMode>('auto')
  const [manualGrid, setManualGrid] = useState<{
    blockSize: number
    offsetX: number
    offsetY: number
  } | null>(null)
  const [calibration, setCalibration] = useState<TextCalibration>({
    fontFamily: DEFAULT_WECHAT_FONT,
    fontSize: 28,
    fontWeight: 400,
    textX: 10,
    baselineY: 36,
    targetEndX: 0,
    inkGain: 1,
  })
  const [beamWidth, setBeamWidth] = useState(48)
  const [lmWeight, setLmWeight] = useState(0.35)
  const [autoAlign, setAutoAlign] = useState(true)
  const [pinnedChars, setPinnedChars] = useState<Record<number, string>>({})

  // Custom simulator state (inside advanced drawer)
  const [simText, setSimText] = useState(SIMULATOR_PRESETS[0].secretText)
  const [simBlockSize, setSimBlockSize] = useState(8)
  const [simTheme, setSimTheme] = useState<Exclude<BubbleTheme, 'auto'>>('wechat-green')
  const [simSampling, setSimSampling] = useState<'point' | 'box'>('point')

  // WebGPU local LLM state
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

  const workerRef = useRef<Worker | null>(null)
  const llmWorkerRef = useRef<Worker | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const runIdRef = useRef(0)

  // Probe WebGPU on mount & init physics solver worker
  useEffect(() => {
    void checkWebGpuSupport().then(setGpuCaps)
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
        llmWorkerRef.current?.terminate()
        llmWorkerRef.current = null
      }
    } catch {
      workerRef.current = null
    }
  }, [])

  // Lazily instantiate WebGPU LLM worker only when user clicks Load Model
  const ensureLlmWorker = useCallback(() => {
    if (llmWorkerRef.current) return llmWorkerRef.current
    const worker = new Worker(new URL('./engine/webgpuLlm.worker.ts', import.meta.url), {
      type: 'module',
    })
    worker.onmessage = (ev: MessageEvent<WebGpuLlmWorkerResponse>) => {
      const msg = ev.data
      if (msg.type === 'model-progress') {
        setLlmLoadInfo({ status: msg.status, file: msg.file, progress: msg.progress })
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
    setLlmLoadInfo({ status: '正在初始化 WebGPU 推理引擎...', progress: 2 })
    const worker = ensureLlmWorker()
    const req: WebGpuLlmWorkerRequest = {
      type: 'load-model',
      modelId: llmModelId,
      useMirror: useHfMirror,
    }
    worker.postMessage(req)
  }, [ensureLlmWorker, llmModelId, useHfMirror])

  // Derive active SolverMode from the 3 clean user tabs
  const resolvedSolverMode: SolverMode = useMemo(() => {
    if (simpleTab === 'webgpu-llm') return 'webgpu-llm'
    if (simpleTab === 'chinese') return 'chinese'
    if (template.trim().length > 0) return 'template'
    return allowLetters ? 'alphanumeric' : 'digits'
  }, [simpleTab, template, allowLetters])

  // Compute GridInfo whenever imageData / roi / theme / manualGrid / samplingModePref changes
  const gridInfo: GridInfo | null = useMemo(() => {
    if (!imageData || !roi) return null
    const cropped = cropImageData(imageData, roi)
    return analyzeMosaicRoi(cropped, bubbleTheme, manualGrid ?? undefined, samplingModePref)
  }, [imageData, roi, bubbleTheme, manualGrid, samplingModePref])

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

  const runAutoDetect = useCallback(
    (data: ImageData, theme: BubbleTheme = 'auto') => {
      const report = autoDetectMosaics(data, theme, samplingModePref)
      setDetectionReport(report)
      setManualDragEnabled(false)
      if (report.regions.length > 0) {
        applyDetectedRegion(report.regions[0])
      } else {
        setSelectedRegionId(null)
        setRoi(null)
      }
      return report
    },
    [applyDetectedRegion, samplingModePref],
  )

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
      const activeMode = overrides?.mode ?? resolvedSolverMode
      const activeTemplate = overrides?.template ?? template

      setErrorMsg(null)
      setIsSolving(true)
      setProgress({ pct: 8, message: '正在比对像素特征...' })

      const runId = ++runIdRef.current

      if (activeMode === 'webgpu-llm') {
        if (llmStatus !== 'ready' || !llmWorkerRef.current) {
          setErrorMsg('请先点击上方“加载本地模型”按钮完成初始化。')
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
        chineseDictSize,
        pinnedChars: activePins,
        beamWidth,
        lmWeight,
        autoAlign,
        topK: 10,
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
      resolvedSolverMode,
      template,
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

  // Load any uploaded or pasted real screenshot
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
        setTemplate('')

        runAutoDetect(data, 'auto')
      }
      img.src = url
    },
    [runAutoDetect],
  )

  // Global Cmd+V / Ctrl+V paste works from BOTH landing page and workspace!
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

  // Launch a built-in demo preset and auto-solve immediately so user sees instant results
  const handleTryPreset = useCallback(
    async (preset: SimulatorPreset) => {
      setErrorMsg(null)
      setResult(null)
      setPinnedChars({})
      setManualGrid(null)

      const sample = await generateWeChatSample({
        contextMessage: preset.contextMessage,
        secretText: preset.secretText,
        extraSecretText: preset.extraSecretText,
        theme: preset.theme,
        blockSize: preset.blockSize,
        fontSize: preset.fontSize,
        samplingMode: simSampling,
        jpegQuality: preset.jpegQuality,
      })

      setActiveSample(sample)
      setImageData(sample.imageData)
      setBubbleTheme('auto')
      setSimText(preset.secretText)
      setSimBlockSize(preset.blockSize)
      setSimTheme(preset.theme)

      const nextTab: SimpleTab =
        preset.suggestedMode === 'chinese' ? 'chinese' : 'digits-template'
      setSimpleTab(nextTab)
      setAllowLetters(preset.suggestedMode === 'alphanumeric')
      const nextTpl =
        preset.suggestedMode === 'template' ? preset.suggestedTemplate : ''
      setTemplate(nextTpl)

      const report = runAutoDetect(sample.imageData, 'auto')
      if (report.regions.length > 0) {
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
          mode: preset.suggestedMode,
          template: nextTpl,
        })
      }
    },
    [simSampling, runAutoDetect, runSolve],
  )

  const handleManualRoiChange = (newRoi: Rect) => {
    setSelectedRegionId(null)
    setRoi(newRoi)
    setManualGrid(null)
    setResult(null)
    setPinnedChars({})
    if (imageData) {
      const cropped = cropImageData(imageData, newRoi)
      const g = analyzeMosaicRoi(cropped, bubbleTheme, undefined, samplingModePref)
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
    if (activeSample && activeSample.secretTexts.length >= region.index) {
      const truth = activeSample.secretTexts[region.index - 1]
      if (/^\d+$/.test(truth)) {
        setSimpleTab('digits-template')
        setTemplate('')
        setAllowLetters(false)
      }
    }
  }

  const handlePinChar = (idx: number, char: string | null) => {
    const next = { ...pinnedChars }
    if (char === null) delete next[idx]
    else next[idx] = char
    setPinnedChars(next)
    runSolve({ pins: next })
  }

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
      {/* Minimal Header */}
      <header className="border-b border-zinc-800/80 bg-zinc-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-3 px-4 py-3">
          <button
            type="button"
            onClick={() => {
              setImageData(null)
              setResult(null)
              setErrorMsg(null)
            }}
            className="flex items-center gap-2.5 text-left"
          >
            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-emerald-500/15 ring-1 ring-emerald-500/40">
              <Cpu className="h-4 w-4 text-emerald-400" />
            </div>
            <div>
              <span className="text-sm font-bold tracking-tight text-zinc-50">MaskScope</span>
              <span className="ml-2 hidden text-xs text-zinc-500 sm:inline">
                纯浏览器本地微信马赛克文字还原
              </span>
            </div>
          </button>

          <div className="flex items-center gap-2">
            {gpuCaps?.supported && (
              <span className="hidden items-center gap-1 rounded-full bg-zinc-900 px-2.5 py-1 font-mono text-[11px] text-emerald-300 ring-1 ring-zinc-800 sm:inline-flex">
                <Zap className="h-3 w-3" />
                WebGPU 就绪
              </span>
            )}
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0]
                if (f) loadImageFile(f)
                e.target.value = ''
              }}
            />
            {imageData && (
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-200 ring-1 ring-emerald-500/40 transition hover:bg-emerald-500/25"
              >
                <Upload className="h-3.5 w-3.5" />
                换一张图 / ⌘V
              </button>
            )}
          </div>
        </div>
      </header>

      {/* State 1: Clean Landing View with Upload Entry + 3-Step Visual Example */}
      {!imageData ? (
        <LandingView
          onImageUpload={loadImageFile}
          onTryPreset={(p) => void handleTryPreset(p)}
        />
      ) : (
        /* State 2: Focused Two-Column Recovery View */
        <main className="mx-auto max-w-6xl px-4 py-5">
          {/* Minimal Back & Sample Switcher Bar */}
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <button
              type="button"
              onClick={() => {
                setImageData(null)
                setResult(null)
                setErrorMsg(null)
              }}
              className="inline-flex items-center gap-1.5 text-xs text-zinc-400 transition hover:text-zinc-100"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              返回首页 / 查看操作说明
            </button>

            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[11px] text-zinc-500">切换示例：</span>
              {SIMULATOR_PRESETS.slice(0, 4).map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => void handleTryPreset(p)}
                  className="rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-300 transition hover:border-emerald-500/40 hover:text-emerald-200"
                >
                  {p.label.split(' ')[0]}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
            {/* Left 7 cols: Clean Screenshot Stage */}
            <section className="lg:col-span-7">
              <CanvasWorkspace
                imageData={imageData}
                detectionReport={detectionReport}
                selectedRegionId={selectedRegionId}
                roi={roi}
                gridInfo={gridInfo}
                manualDragEnabled={manualDragEnabled}
                onToggleManualDrag={() => setManualDragEnabled((v) => !v)}
                onSelectDetectedRegion={handleSelectRegion}
                onRoiChange={handleManualRoiChange}
              />
            </section>

            {/* Right 5 cols: Simple 3-Mode Action Card + Results */}
            <section className="flex flex-col gap-4 lg:col-span-5">
              <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-4">
                <div className="mb-2.5 text-xs font-semibold text-zinc-300">
                  选择被打码的内容类型
                </div>

                {/* 3 Plain-Language Modes */}
                <div className="mb-3.5 grid grid-cols-3 gap-1.5 rounded-xl bg-zinc-950 p-1">
                  <button
                    type="button"
                    onClick={() => setSimpleTab('digits-template')}
                    className={`rounded-lg py-2 text-xs font-medium transition ${
                      simpleTab === 'digits-template'
                        ? 'bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/40'
                        : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    数字 / 模板
                  </button>
                  <button
                    type="button"
                    onClick={() => setSimpleTab('chinese')}
                    className={`rounded-lg py-2 text-xs font-medium transition ${
                      simpleTab === 'chinese'
                        ? 'bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/40'
                        : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    中文（纯本地）
                  </button>
                  <button
                    type="button"
                    onClick={() => setSimpleTab('webgpu-llm')}
                    className={`rounded-lg py-2 text-xs font-medium transition ${
                      simpleTab === 'webgpu-llm'
                        ? 'bg-violet-500/20 text-violet-200 ring-1 ring-violet-500/40'
                        : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    本地 AI 增强
                  </button>
                </div>

                {/* Contextual Minimal Input for Each Mode */}
                {simpleTab === 'digits-template' && (
                  <div className="mb-3.5 space-y-2">
                    <div>
                      <label className="mb-1 flex items-center justify-between text-[11px] text-zinc-400">
                        <span>已知文字模板（选填，留空则纯数字盲解）</span>
                        <span className="font-mono text-[10px] text-zinc-500">#数字 ?任意</span>
                      </label>
                      <input
                        type="text"
                        value={template}
                        onChange={(e) => setTemplate(e.target.value)}
                        placeholder="留空=纯数字；或填如 合同金额是####万"
                        className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3 py-2 font-mono text-sm text-zinc-100 outline-none focus:border-emerald-500"
                      />
                    </div>
                    {template.trim().length === 0 && (
                      <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-zinc-400">
                        <input
                          type="checkbox"
                          checked={allowLetters}
                          onChange={(e) => setAllowLetters(e.target.checked)}
                          className="accent-emerald-500"
                        />
                        包含英文字母与符号（用于微信号 / 账号）
                      </label>
                    )}
                  </div>
                )}

                {simpleTab === 'chinese' && (
                  <div className="mb-3.5 flex items-center justify-between rounded-xl bg-zinc-950/70 px-3 py-2.5 text-xs text-zinc-400">
                    <span>使用国标 3755 常用字表纯本地比对</span>
                    <button
                      type="button"
                      onClick={() =>
                        setChineseDictSize((v) =>
                          v === 'full-3755' ? 'fast-650' : 'full-3755',
                        )
                      }
                      className="rounded-md bg-zinc-800 px-2 py-0.5 font-mono text-[11px] text-emerald-300 hover:bg-zinc-700"
                    >
                      {chineseDictSize === 'full-3755' ? '3755字' : '650高频'}
                    </button>
                  </div>
                )}

                {simpleTab === 'webgpu-llm' && (
                  <div className="mb-3.5 space-y-2.5 rounded-xl border border-violet-500/30 bg-violet-950/15 p-3 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1.5 font-medium text-violet-200">
                        <Brain className="h-4 w-4 text-violet-400" />
                        浏览器本地 Qwen2.5 语义还原
                      </span>
                      <button
                        type="button"
                        disabled={llmStatus === 'loading'}
                        onClick={handleLoadLocalLlm}
                        className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                          llmStatus === 'ready'
                            ? 'bg-emerald-500/20 text-emerald-200'
                            : 'bg-violet-500 text-zinc-950 hover:bg-violet-400 disabled:opacity-50'
                        }`}
                      >
                        <Download className="h-3 w-3" />
                        {llmStatus === 'ready'
                          ? `已就绪 (${llmDeviceLabel})`
                          : llmStatus === 'loading'
                            ? '下载中...'
                            : '加载本地模型 (~350MB)'}
                      </button>
                    </div>

                    {llmStatus === 'loading' && llmLoadInfo && (
                      <div className="space-y-1">
                        <div className="flex justify-between text-[10px] text-zinc-400">
                          <span className="truncate">{llmLoadInfo.file ?? llmLoadInfo.status}</span>
                          {typeof llmLoadInfo.progress === 'number' && (
                            <span className="font-mono text-violet-300">
                              {Math.round(llmLoadInfo.progress)}%
                            </span>
                          )}
                        </div>
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                          <div
                            className="h-full rounded-full bg-violet-400 transition-all"
                            style={{ width: `${Math.min(100, llmLoadInfo.progress ?? 5)}%` }}
                          />
                        </div>
                      </div>
                    )}

                    <input
                      type="text"
                      value={llmContextPrompt}
                      onChange={(e) => setLlmContextPrompt(e.target.value)}
                      placeholder="可选：输入一句聊天话题背景，大幅提升长文准确度..."
                      className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 outline-none focus:border-violet-400"
                    />
                  </div>
                )}

                {errorMsg && (
                  <div className="mb-3 rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
                    {errorMsg}
                  </div>
                )}

                {/* Single Clear Primary CTA */}
                <button
                  type="button"
                  disabled={
                    isSolving ||
                    !gridInfo ||
                    (simpleTab === 'webgpu-llm' && llmStatus !== 'ready')
                  }
                  onClick={() => runSolve()}
                  className={`inline-flex w-full items-center justify-center gap-2 rounded-xl px-4 py-3 text-sm font-semibold text-zinc-950 shadow-lg transition disabled:cursor-not-allowed disabled:opacity-50 ${
                    simpleTab === 'webgpu-llm'
                      ? 'bg-violet-400 shadow-violet-500/20 hover:bg-violet-300'
                      : 'bg-emerald-500 shadow-emerald-500/20 hover:bg-emerald-400'
                  }`}
                >
                  <Play className="h-4 w-4 fill-current" />
                  {isSolving
                    ? progress?.message ?? '正在还原...'
                    : simpleTab === 'webgpu-llm'
                      ? '开始本地 AI 还原'
                      : '开始还原'}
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

              {/* Clean Results Panel */}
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
          </div>

          {/* Single Collapsed Advanced Drawer for Power Users (Zero Main-Screen Clutter) */}
          <details className="mt-6 rounded-2xl border border-zinc-800/80 bg-zinc-900/30">
            <summary className="flex cursor-pointer items-center justify-between px-4 py-3 text-xs font-medium text-zinc-400 hover:text-zinc-200">
              <span className="inline-flex items-center gap-2">
                <SlidersHorizontal className="h-3.5 w-3.5" />
                高级设置与自定义模拟样本（通常无需修改）
              </span>
              <span className="font-mono text-[11px] text-zinc-500">
                字号 {calibration.fontSize}px · 块宽 {gridInfo?.blockSize ?? '-'}px
              </span>
            </summary>

            <div className="grid grid-cols-1 gap-5 border-t border-zinc-800/80 p-4 lg:grid-cols-2">
              {/* Expert Calibration Parameters */}
              <div className="space-y-2.5">
                <h3 className="text-xs font-semibold text-zinc-300">物理标定与解码微调</h3>
                <div className="grid grid-cols-3 gap-2 text-[11px]">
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
                      className="mt-0.5 w-full rounded border border-zinc-800 bg-zinc-950 px-2 py-1 font-mono text-zinc-200"
                    />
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
                      className="mt-0.5 w-full rounded border border-zinc-800 bg-zinc-950 px-2 py-1 font-mono text-zinc-200"
                    />
                  </div>
                  <div>
                    <label className="text-zinc-500">采样算子</label>
                    <select
                      value={samplingModePref}
                      onChange={(e) => setSamplingModePref(e.target.value as MosaicSamplingMode)}
                      className="mt-0.5 w-full rounded border border-zinc-800 bg-zinc-950 px-1.5 py-1 text-zinc-200"
                    >
                      <option value="auto">自动判别</option>
                      <option value="point">微信点采样</option>
                      <option value="box">块均值 Box</option>
                    </select>
                  </div>
                  <div>
                    <label className="text-zinc-500">气泡配色</label>
                    <select
                      value={bubbleTheme}
                      onChange={(e) => setBubbleTheme(e.target.value as BubbleTheme)}
                      className="mt-0.5 w-full rounded border border-zinc-800 bg-zinc-950 px-1.5 py-1 text-zinc-200"
                    >
                      <option value="auto">自动</option>
                      <option value="wechat-green">微信绿</option>
                      <option value="wechat-white">微信白</option>
                      <option value="wechat-dark-gray">深色灰</option>
                      <option value="wechat-dark-green">深色绿</option>
                    </select>
                  </div>
                  <div>
                    <label className="text-zinc-500">Beam 宽度</label>
                    <input
                      type="number"
                      min={8}
                      max={160}
                      step={8}
                      value={beamWidth}
                      onChange={(e) => setBeamWidth(Math.max(8, Number(e.target.value) || 48))}
                      className="mt-0.5 w-full rounded border border-zinc-800 bg-zinc-950 px-2 py-1 font-mono text-zinc-200"
                    />
                  </div>
                  <div>
                    <label className="text-zinc-500">本地 AI 模型</label>
                    <select
                      value={llmModelId}
                      onChange={(e) => {
                        setLlmModelId(e.target.value as WebGpuLlmModelId)
                        setLlmStatus('idle')
                      }}
                      className="mt-0.5 w-full rounded border border-zinc-800 bg-zinc-950 px-1.5 py-1 text-zinc-200"
                    >
                      <option value="onnx-community/Qwen2.5-0.5B-Instruct">Qwen2.5-0.5B</option>
                      <option value="onnx-community/Qwen2.5-1.5B-Instruct">Qwen2.5-1.5B</option>
                    </select>
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-4 pt-1 text-[11px] text-zinc-400">
                  <label className="inline-flex cursor-pointer items-center gap-1">
                    <input
                      type="checkbox"
                      checked={autoAlign}
                      onChange={(e) => setAutoAlign(e.target.checked)}
                      className="accent-emerald-500"
                    />
                    自动相位对齐
                  </label>
                  <label className="inline-flex cursor-pointer items-center gap-1">
                    <input
                      type="checkbox"
                      checked={useHfMirror}
                      onChange={(e) => setUseHfMirror(e.target.checked)}
                      className="accent-violet-500"
                    />
                    AI 模型使用国内镜像 (hf-mirror)
                  </label>
                  <label className="inline-flex items-center gap-1">
                    语言权重
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={lmWeight}
                      onChange={(e) => setLmWeight(Number(e.target.value))}
                      className="w-16 accent-emerald-500"
                    />
                  </label>
                  <label className="inline-flex items-center gap-1">
                    AI 物理约束 {llmVisWeight}
                    <input
                      type="range"
                      min={2}
                      max={20}
                      step={1}
                      value={llmVisWeight}
                      onChange={(e) => setLlmVisWeight(Number(e.target.value))}
                      className="w-14 accent-violet-500"
                    />
                  </label>
                  <label className="inline-flex items-center gap-1">
                    AI Beam
                    <select
                      value={llmNumBeams}
                      onChange={(e) => setLlmNumBeams(Number(e.target.value))}
                      className="rounded border border-zinc-800 bg-zinc-950 px-1 py-0.5 font-mono text-zinc-200"
                    >
                      <option value={2}>2</option>
                      <option value={4}>4</option>
                      <option value={6}>6</option>
                    </select>
                  </label>
                  {manualGrid && (
                    <button
                      type="button"
                      onClick={() => setManualGrid(null)}
                      className="inline-flex items-center gap-1 text-emerald-400 hover:underline"
                    >
                      <RotateCcw className="h-3 w-3" /> 恢复自动网格
                    </button>
                  )}
                </div>
              </div>

              {/* Custom Mosaic Sample Generator */}
              <div className="space-y-2.5">
                <h3 className="text-xs font-semibold text-zinc-300">自定义微信打码样本生成</h3>
                <div className="grid grid-cols-12 gap-2 text-[11px]">
                  <input
                    type="text"
                    value={simText}
                    onChange={(e) => setSimText(e.target.value)}
                    placeholder="输入自定义原文..."
                    className="col-span-5 rounded border border-zinc-800 bg-zinc-950 px-2 py-1.5 font-mono text-zinc-100"
                  />
                  <select
                    value={simTheme}
                    onChange={(e) => setSimTheme(e.target.value as Exclude<BubbleTheme, 'auto'>)}
                    className="col-span-3 rounded border border-zinc-800 bg-zinc-950 px-1.5 py-1.5 text-zinc-200"
                  >
                    <option value="wechat-green">微信绿</option>
                    <option value="wechat-white">微信白</option>
                    <option value="wechat-dark-gray">深色灰</option>
                    <option value="wechat-dark-green">深色绿</option>
                  </select>
                  <select
                    value={simSampling}
                    onChange={(e) => setSimSampling(e.target.value as 'point' | 'box')}
                    className="col-span-2 rounded border border-zinc-800 bg-zinc-950 px-1 py-1.5 text-zinc-200"
                  >
                    <option value="point">点采样</option>
                    <option value="box">块均值</option>
                  </select>
                  <button
                    type="button"
                    onClick={() =>
                      void handleTryPreset({
                        id: 'custom',
                        label: '自定义',
                        description: '',
                        contextMessage: '这是一条用于对比测试的明文消息',
                        secretText: simText || '849206',
                        suggestedMode: /^\d+$/.test(simText) ? 'digits' : 'chinese',
                        suggestedTemplate: '',
                        theme: simTheme,
                        blockSize: simBlockSize,
                        fontSize: 28,
                        jpegQuality: 0.92,
                      })
                    }
                    className="col-span-2 inline-flex items-center justify-center gap-1 rounded bg-zinc-800 px-2 py-1.5 font-medium text-zinc-100 hover:bg-zinc-700"
                  >
                    <Wand2 className="h-3 w-3 text-emerald-400" />
                    生成
                  </button>
                </div>
                <div className="flex items-center gap-3 text-[11px] text-zinc-500">
                  <span>马赛克块宽 {simBlockSize}px</span>
                  <input
                    type="range"
                    min={4}
                    max={14}
                    step={1}
                    value={simBlockSize}
                    onChange={(e) => setSimBlockSize(Number(e.target.value))}
                    className="w-32 accent-emerald-500"
                  />
                </div>
              </div>
            </div>
          </details>
        </main>
      )}
    </div>
  )
}

export default App
