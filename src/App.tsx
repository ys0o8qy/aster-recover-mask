import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ArrowLeft, Brain, Cpu, Play, Upload, Zap } from 'lucide-react'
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
import type { GridInfo, RecoveryResult, Rect, TextCalibration } from './engine/types'
import type {
  WebGpuLlmWorkerRequest,
  WebGpuLlmWorkerResponse,
} from './engine/webgpuLlm.worker'
import { checkWebGpuSupport, type WebGpuCapabilities } from './engine/webgpuPruner'
import { DEFAULT_WECHAT_FONT, generateWeChatSample } from './engine/wechatSimulator'

const DEFAULT_LLM_MODEL = 'onnx-community/Qwen2.5-0.5B-Instruct' as const

export function App() {
  // Core image & auto-detection state
  const [imageData, setImageData] = useState<ImageData | null>(null)
  const [detectionReport, setDetectionReport] = useState<AutoDetectionReport | null>(null)
  const [selectedRegionId, setSelectedRegionId] = useState<string | null>(null)
  const [roi, setRoi] = useState<Rect | null>(null)
  const [manualDragEnabled, setManualDragEnabled] = useState(false)

  const [calibration, setCalibration] = useState<TextCalibration>({
    fontFamily: DEFAULT_WECHAT_FONT,
    fontSize: 28,
    fontWeight: 400,
    textX: 10,
    baselineY: 36,
    targetEndX: 0,
    inkGain: 1,
  })
  const [pinnedChars, setPinnedChars] = useState<Record<number, string>>({})

  // Optional WebGPU local AI enhancement (auto-loads on click!)
  const [gpuCaps, setGpuCaps] = useState<WebGpuCapabilities | null>(null)
  const [useWebGpuAi, setUseWebGpuAi] = useState(false)
  const [contextHint, setContextHint] = useState('')
  const [llmStatus, setLlmStatus] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle')
  const [llmLoadProgress, setLlmLoadProgress] = useState<{
    status: string
    pct?: number
  } | null>(null)

  // Execution state
  const [isSolving, setIsSolving] = useState(false)
  const [progress, setProgress] = useState<{ pct: number; message: string } | null>(null)
  const [result, setResult] = useState<RecoveryResult | null>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  const workerRef = useRef<Worker | null>(null)
  const llmWorkerRef = useRef<Worker | null>(null)
  const pendingLlmSolveRef = useRef<(() => void) | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const runIdRef = useRef(0)

  // Probe WebGPU & start local physics worker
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

  // Lazily create WebGPU LLM worker when user enables local AI
  const ensureLlmWorker = useCallback(() => {
    if (llmWorkerRef.current) return llmWorkerRef.current
    const worker = new Worker(new URL('./engine/webgpuLlm.worker.ts', import.meta.url), {
      type: 'module',
    })
    worker.onmessage = (ev: MessageEvent<WebGpuLlmWorkerResponse>) => {
      const msg = ev.data
      if (msg.type === 'model-progress') {
        setLlmLoadProgress({
          status: msg.file ? `下载本地模型：${msg.file}` : msg.status,
          pct: msg.progress,
        })
      } else if (msg.type === 'model-ready') {
        setLlmStatus('ready')
        setLlmLoadProgress(null)
        // Automatically resume the solve that triggered model loading!
        const pending = pendingLlmSolveRef.current
        pendingLlmSolveRef.current = null
        pending?.()
      } else if (msg.type === 'model-error') {
        setLlmStatus('error')
        setLlmLoadProgress(null)
        pendingLlmSolveRef.current = null
        setIsSolving(false)
        setProgress(null)
        setErrorMsg(`本地 AI 模型加载失败：${msg.error}`)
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

  const gridInfo: GridInfo | null = useMemo(() => {
    if (!imageData || !roi) return null
    const cropped = cropImageData(imageData, roi)
    return analyzeMosaicRoi(cropped, 'auto', undefined, 'auto')
  }, [imageData, roi])

  const applyDetectedRegion = useCallback((region: DetectedMosaicRegion) => {
    setSelectedRegionId(region.id)
    setRoi(region.roi)
    setResult(null)
    setErrorMsg(null)
    setPinnedChars({})
    setCalibration((prev) => ({
      ...prev,
      fontSize: region.layout.fontSize,
      textX: region.layout.textX,
      baselineY: region.layout.baselineY,
      targetEndX: region.layout.targetEndX,
    }))
  }, [])

  const runAutoDetect = useCallback(
    (data: ImageData) => {
      const report = autoDetectMosaics(data, 'auto', 'auto')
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
    [applyDetectedRegion],
  )

  const dispatchLlmSolve = useCallback(
    (targetGrid: GridInfo, targetCal: TextCalibration, activePins: Record<number, string>) => {
      const worker = ensureLlmWorker()
      const runId = ++runIdRef.current
      setIsSolving(true)
      setProgress({ pct: 10, message: '正在执行 WebGPU 本地受约束还原...' })
      const req: WebGpuLlmWorkerRequest = {
        type: 'solve-llm',
        runId,
        assetBaseUrl: import.meta.env.BASE_URL,
        grid: targetGrid,
        calibration: targetCal,
        contextPrompt: contextHint,
        pinnedChars: activePins,
        numBeams: 4,
        visWeight: 9.0,
        topK: 8,
      }
      worker.postMessage(req)
    },
    [ensureLlmWorker, contextHint],
  )

  const runSolve = useCallback(
    (overrides?: {
      grid?: GridInfo
      cal?: TextCalibration
      pins?: Record<number, string>
      forcePhysics?: boolean
    }) => {
      const targetGrid = overrides?.grid ?? gridInfo
      if (!targetGrid) {
        setErrorMsg('未检测到可还原的像素马赛克区域。如果图中确有马赛克，可点击「定位不准？手动补选」后再试。')
        return
      }
      const targetCal = overrides?.cal ?? calibration
      const activePins = overrides?.pins ?? pinnedChars
      setErrorMsg(null)

      // If WebGPU local AI is enabled, auto-load model on first click and seamlessly start solving!
      if (useWebGpuAi && !overrides?.forcePhysics) {
        if (llmStatus === 'ready') {
          dispatchLlmSolve(targetGrid, targetCal, activePins)
        } else {
          setIsSolving(true)
          setLlmStatus('loading')
          setLlmLoadProgress({ status: '首次启用本地 AI，正在下载模型 (~350MB)...', pct: 2 })
          pendingLlmSolveRef.current = () => dispatchLlmSolve(targetGrid, targetCal, activePins)
          const worker = ensureLlmWorker()
          const loadReq: WebGpuLlmWorkerRequest = {
            type: 'load-model',
            modelId: DEFAULT_LLM_MODEL,
            useMirror: true,
          }
          worker.postMessage(loadReq)
        }
        return
      }

      // Default: zero-LLM local 3,755 Chinese + alphanumeric physical solver
      setIsSolving(true)
      setProgress({ pct: 8, message: '正在比对 3755 常用字像素特征...' })
      const runId = ++runIdRef.current

      const config = {
        mode: 'chinese' as const,
        template: '',
        chineseDictSize: 'full-3755' as const,
        pinnedChars: activePins,
        beamWidth: 48,
        lmWeight: 0.35,
        autoAlign: true,
        topK: 8,
      }

      if (workerRef.current && typeof OffscreenCanvas !== 'undefined') {
        const req: WorkerSolveRequest = {
          type: 'solve',
          runId,
          assetBaseUrl: import.meta.env.BASE_URL,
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
    [gridInfo, calibration, pinnedChars, useWebGpuAi, llmStatus, dispatchLlmSolve, ensureLlmWorker],
  )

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

        setImageData(data)
        setResult(null)
        setPinnedChars({})
        setErrorMsg(null)
        runAutoDetect(data)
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

  // Single example image so new users can test in 1 click
  const handleTryExample = useCallback(async () => {
    setErrorMsg(null)
    setResult(null)
    setPinnedChars({})

    const sample = await generateWeChatSample({
      contextMessage: '明天的评审会定在几点？',
      secretText: '明天下午3点开会',
      theme: 'wechat-green',
      blockSize: 6,
      fontSize: 28,
      samplingMode: 'box',
      jpegQuality: 0.95,
    })

    setImageData(sample.imageData)
    const report = runAutoDetect(sample.imageData)
    if (report.regions.length > 0) {
      const first = report.regions[0]
      runSolve({
        grid: first.gridInfo,
        cal: {
          fontFamily: DEFAULT_WECHAT_FONT,
          fontSize: first.layout.fontSize,
          fontWeight: 400,
          textX: first.layout.textX,
          baselineY: first.layout.baselineY,
          targetEndX: first.layout.targetEndX,
          inkGain: 1,
        },
        pins: {},
        forcePhysics: true,
      })
    }
  }, [runAutoDetect, runSolve])

  const handleManualRoiChange = (newRoi: Rect) => {
    setSelectedRegionId(null)
    setRoi(newRoi)
    setResult(null)
    setErrorMsg(null)
    setPinnedChars({})
    if (imageData) {
      const cropped = cropImageData(imageData, newRoi)
      const g = analyzeMosaicRoi(cropped, 'auto', undefined, 'auto')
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

  const handlePinChar = (idx: number, char: string | null) => {
    const next = { ...pinnedChars }
    if (char === null) delete next[idx]
    else next[idx] = char
    setPinnedChars(next)
    runSolve({ pins: next })
  }

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      {/* Minimal Header */}
      <header className="border-b border-zinc-800/80 bg-zinc-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-5xl items-center justify-between gap-3 px-4 py-3">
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
            <span className="text-sm font-bold tracking-tight text-zinc-50">MaskScope</span>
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

      {/* State 1: Minimal Upload Entry & Visual Example */}
      {!imageData ? (
        <LandingView
          onImageUpload={loadImageFile}
          onTryExample={() => void handleTryExample()}
        />
      ) : (
        /* State 2: Pure Direct Image -> Recover View */
        <main className="mx-auto max-w-5xl px-4 py-5">
          <div className="mb-4">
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
              返回重新上传
            </button>
          </div>

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
            {/* Left: Screenshot with Auto-Detected Clickable Bubbles */}
            <section className="lg:col-span-7">
              <CanvasWorkspace
                imageData={imageData}
                detectionReport={detectionReport}
                selectedRegionId={selectedRegionId}
                roi={roi}
                gridInfo={gridInfo}
                manualDragEnabled={manualDragEnabled}
                onToggleManualDrag={() => setManualDragEnabled((v) => !v)}
                onSelectDetectedRegion={applyDetectedRegion}
                onRoiChange={handleManualRoiChange}
              />
            </section>

            {/* Right: One Action Button + Optional Local AI Toggle + Result */}
            <section className="flex flex-col gap-4 lg:col-span-5">
              <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-4">
                <button
                  type="button"
                  disabled={isSolving}
                  onClick={() => runSolve()}
                  className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-500 px-4 py-3 text-sm font-semibold text-zinc-950 shadow-lg shadow-emerald-500/20 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-60"
                >
                  <Play className="h-4 w-4 fill-current" />
                  {isSolving
                    ? llmLoadProgress?.status ?? progress?.message ?? '正在尝试还原...'
                    : '开始还原'}
                </button>

                {isSolving && (llmLoadProgress || progress) && (
                  <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                    <div
                      className="h-full rounded-full bg-emerald-400 transition-all duration-150"
                      style={{
                        width: `${Math.min(100, llmLoadProgress?.pct ?? progress?.pct ?? 10)}%`,
                      }}
                    />
                  </div>
                )}

                {/* Minimal Optional WebGPU Local AI Switch */}
                <div className="mt-3.5 border-t border-zinc-800/80 pt-3">
                  <label className="flex cursor-pointer items-center justify-between gap-2 text-xs text-zinc-300">
                    <span className="inline-flex items-center gap-1.5">
                      <Brain className="h-3.5 w-3.5 text-violet-400" />
                      启用 WebGPU 本地 AI 语义增强
                    </span>
                    <input
                      type="checkbox"
                      checked={useWebGpuAi}
                      onChange={(e) => setUseWebGpuAi(e.target.checked)}
                      className="h-4 w-4 accent-violet-500"
                    />
                  </label>

                  {useWebGpuAi && (
                    <div className="mt-2 space-y-1.5">
                      <input
                        type="text"
                        value={contextHint}
                        onChange={(e) => setContextHint(e.target.value)}
                        placeholder="可选：填一句聊天上下文（留空直接猜）"
                        className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 outline-none focus:border-violet-400"
                      />
                      <p className="text-[11px] text-zinc-500">
                        {llmStatus === 'ready'
                          ? '本地模型已就绪，点击「开始还原」即可直接推理。'
                          : '首次点「开始还原」会自动在浏览器下载 Qwen2.5 小模型 (~350MB) 并缓存。'}
                      </p>
                    </div>
                  )}
                </div>

                {errorMsg && (
                  <div className="mt-3 rounded-xl border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
                    {errorMsg}
                  </div>
                )}
              </div>

              <ResultPanel
                gridInfo={gridInfo}
                result={result}
                pinnedChars={pinnedChars}
                onPinChar={handlePinChar}
                onClearPins={() => {
                  setPinnedChars({})
                  runSolve({ pins: {} })
                }}
              />
            </section>
          </div>
        </main>
      )}
    </div>
  )
}

export default App
