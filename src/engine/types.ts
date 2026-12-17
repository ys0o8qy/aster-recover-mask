export type RGB = [number, number, number]

export type BubbleTheme =
  | 'auto'
  | 'wechat-green'
  | 'wechat-white'
  | 'wechat-dark-gray'
  | 'wechat-dark-green'

export type MosaicSamplingMode = 'auto' | 'point' | 'box'

export type SolverMode =
  | 'template'
  | 'digits'
  | 'alphanumeric'
  | 'chinese'
  | 'webgpu-llm'

export type ChineseDictSize = 'fast-650' | 'full-3755'

export interface Rect {
  x: number
  y: number
  w: number
  h: number
}

export interface GridInfo {
  /** Block size in pixels (may be fractional, e.g. 10.42px after screenshot scaling) */
  blockSize: number
  /** Grid line x offset within ROI (0 <= offsetX < blockSize) */
  offsetX: number
  /** Grid line y offset within ROI (0 <= offsetY < blockSize) */
  offsetY: number
  /** Confidence of detected periodicity in [0, 1] */
  confidence: number
  /** Detected or overridden mosaic sampling operator ('point' = WeChat native point/2x2 tap, 'box' = area mean) */
  samplingMode: 'point' | 'box'
  /** Normalized tap position inside each block for 'point' mode (default 0.5, 0.5) */
  sampleTapU: number
  sampleTapV: number
  /** 95th percentile of active block ink density (used to classify point vs box) */
  activeInkP95: number
  /** Number of full block columns inside ROI */
  cols: number
  /** Number of full block rows inside ROI */
  rows: number
  /** Observed 1D ink density grid (length = rows * cols), values in [0, 1] */
  inkGrid: Float32Array
  /** Background RGB estimated for the bubble */
  bgColor: RGB
  /** Foreground text RGB estimated for the bubble */
  fgColor: RGB
  /** Whether the ROI looks like an unrecoverable solid/pattern redaction */
  unrecoverableWarning: string | null
  /** Average orthogonal color deviation from bg->fg axis (0..1) */
  colorDeviation: number
  /** Estimated ink bounding box in ROI pixel coordinates */
  inkBounds: Rect
}

export interface TextCalibration {
  fontFamily: string
  fontSize: number
  fontWeight: number
  /** Text start X relative to ROI left edge (px) */
  textX: number
  /** Text baseline Y relative to ROI top edge (px) */
  baselineY: number
  /** Target text end X relative to ROI left edge (px); 0 means auto from ink bounds */
  targetEndX: number
  /** Optional contrast/gain multiplier for cross-OS font weight tolerance */
  inkGain: number
}

export interface SolverConfig {
  mode: SolverMode
  /** Template string for template mode: ? = charset, # = digit, a = lower, A = upper, literal = fixed */
  template: string
  /** Custom charset override (optional) */
  customCharset?: string
  /** Chinese dictionary tier: fast-650 or full-3755 (GB2312 Level-1) */
  chineseDictSize?: ChineseDictSize
  /** Pinned character overrides by index (0-based) for interactive human-in-the-loop locking */
  pinnedChars: Record<number, string>
  /** Beam width for search */
  beamWidth: number
  /** Language model weight (used in Chinese & WebGPU LLM modes) */
  lmWeight: number
  /** Whether to sweep small (dx, dy) sub-block alignment offsets automatically */
  autoAlign: boolean
  /** Max candidates returned */
  topK: number
}

export interface CharSlotCandidate {
  char: string
  score: number
  prob: number
}

export interface RecoveryCandidate {
  text: string
  /** Exact full-string re-rendered RMSE over active columns (lower is better) */
  rmse: number
  /** Normalized correlation / similarity score in [0, 1] (higher is better) */
  similarity: number
  /** Language model log score */
  lmScore: number
  /** Combined ranking score */
  totalScore: number
  /** Actual rendered pixel width */
  renderedWidth: number
  /** Best alignment offset (dx, dy) applied */
  alignDx: number
  alignDy: number
  /** Simulated ink grid (length = rows * cols) for visual comparison & residual heatmap */
  simGrid: Float32Array
  /** Per-character bounding X spans in ROI coordinates */
  charSpans: Array<{ char: string; x0: number; x1: number }>
}

export interface RecoveryResult {
  candidates: RecoveryCandidate[]
  /** Per-position alternative character suggestions for interactive pinning */
  slotSuggestions: CharSlotCandidate[][]
  elapsedMs: number
  statesEvaluated: number
  bestAlignDx: number
  bestAlignDy: number
  usedFontSize: number
}

export interface SimulatorPreset {
  id: string
  label: string
  description: string
  contextMessage: string
  secretText: string
  /** Optional second mosaicked bubble to demonstrate multi-region zero-selection detection */
  extraSecretText?: string
  suggestedMode: SolverMode
  suggestedTemplate: string
  theme: Exclude<BubbleTheme, 'auto'>
  blockSize: number
  fontSize: number
  jpegQuality: number
}

export interface SimulatedSample {
  width: number
  height: number
  imageData: ImageData
  /** Ground truth ROI around the primary mosaicked bubble text */
  roi: Rect
  /** All ground truth secret texts in top-to-bottom order */
  secretTexts: string[]
  /** Ground truth unmasked context text ROI (for reference) */
  contextRoi?: Rect
  /** Exact ground truth parameters */
  groundTruth: {
    text: string
    blockSize: number
    gridOriginX: number
    gridOriginY: number
    fontSize: number
    fontFamily: string
    fontWeight: number
    /** Relative to roi.x, roi.y */
    textX: number
    baselineY: number
    renderedWidth: number
    bgColor: RGB
    fgColor: RGB
  }
}
