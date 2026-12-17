import type { GlyphAtlas } from './glyphAtlas'

export interface WebGpuCapabilities {
  supported: boolean
  hasF16: boolean
  adapterLabel: string
  reason?: string
}

/**
 * Probe browser WebGPU availability and shader-f16 support safely (works in Main Thread & Workers).
 */
export async function checkWebGpuSupport(): Promise<WebGpuCapabilities> {
  if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
    return {
      supported: false,
      hasF16: false,
      adapterLabel: '不支持 WebGPU',
      reason: '当前浏览器未启用 WebGPU（建议使用最新版 Chrome / Edge / Safari 桌面端）',
    }
  }

  try {
    const gpu = (navigator as Navigator & { gpu: GPU }).gpu
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter) {
      return {
        supported: false,
        hasF16: false,
        adapterLabel: '无可用 GPU 适配器',
        reason: '未找到可用的 WebGPU 硬件适配器',
      }
    }
    const hasF16 = adapter.features.has('shader-f16')
    const info = (adapter as GPUAdapter & { info?: { vendor?: string; architecture?: string; description?: string } }).info
    const label =
      info?.description ||
      [info?.vendor, info?.architecture].filter(Boolean).join(' ') ||
      'WebGPU Ready'
    return {
      supported: true,
      hasF16,
      adapterLabel: label,
    }
  } catch (err) {
    return {
      supported: false,
      hasF16: false,
      adapterLabel: 'WebGPU 初始化失败',
      reason: err instanceof Error ? err.message : String(err),
    }
  }
}

export interface PackedPhaseAtlas {
  chars: string[]
  numChars: number
  phaseBins: number
  maxCols: number
  rows: number
  /** Flat array: index = (((phase * numChars) + charIdx) * maxCols + c) * rows + r */
  data: Float32Array
  /** Per-(phase, charIdx) dcStart offset: index = phase * numChars + charIdx */
  dcStarts: Int32Array
  /** Per-(phase, charIdx) active numCols: index = phase * numChars + charIdx */
  numColsArr: Int32Array
}

/**
 * Pack a GlyphAtlas into contiguous TypedArrays suitable for both WebGPU storage buffers
 * and ultra-fast SIMD-friendly CPU fallback pruning across 3,755+ characters.
 */
export function packAtlasForGpu(atlas: GlyphAtlas, chars: string[]): PackedPhaseAtlas {
  const validChars = chars.filter((c) => atlas.entries.has(c))
  const numChars = validChars.length
  const phaseBins = atlas.phaseBins
  const rows = atlas.rows

  let maxCols = 1
  for (const ch of validChars) {
    const entry = atlas.entries.get(ch)!
    for (let p = 0; p < phaseBins; p++) {
      if (entry.phases[p].numCols > maxCols) maxCols = entry.phases[p].numCols
    }
  }

  const stride = maxCols * rows
  const data = new Float32Array(phaseBins * numChars * stride)
  const dcStarts = new Int32Array(phaseBins * numChars)
  const numColsArr = new Int32Array(phaseBins * numChars)

  for (let p = 0; p < phaseBins; p++) {
    for (let ci = 0; ci < numChars; ci++) {
      const tpl = atlas.entries.get(validChars[ci])!.phases[p]
      const metaIdx = p * numChars + ci
      dcStarts[metaIdx] = tpl.dcStart
      numColsArr[metaIdx] = tpl.numCols
      if (tpl.numCols > 0) {
        data.set(tpl.blocks, metaIdx * stride)
      }
    }
  }

  return {
    chars: validChars,
    numChars,
    phaseBins,
    maxCols,
    rows,
    data,
    dcStarts,
    numColsArr,
  }
}

/**
 * Fast CPU fallback scoring all characters in `packed` at horizontal block `(colOfX, phase)`
 * against column-major observed grid `obsCol` + existing left-overlap `prefixCol`.
 * Lower cost = better physical fit.
 */
export function pruneTopKCharsCpu(
  packed: PackedPhaseAtlas,
  obsCol: Float32Array,
  prefixCol: Float32Array | null,
  totalCols: number,
  colOfX: number,
  phase: number,
  topK: number,
): Array<{ char: string; cost: number }> {
  const { chars, numChars, maxCols, rows, data, dcStarts, numColsArr } = packed
  const stride = maxCols * rows
  const phaseMetaBase = phase * numChars
  const scored: Array<{ char: string; cost: number }> = new Array(numChars)

  for (let ci = 0; ci < numChars; ci++) {
    const metaIdx = phaseMetaBase + ci
    const dcStart = dcStarts[metaIdx]
    const nCols = numColsArr[metaIdx]
    const dataBase = metaIdx * stride

    let deltaE = 0
    let overshootE = 0

    for (let tc = 0; tc < nCols; tc++) {
      const gc = colOfX + dcStart + tc
      const tplBase = dataBase + tc * rows
      if (gc < 0 || gc >= totalCols) {
        for (let r = 0; r < rows; r++) {
          const v = data[tplBase + r]
          deltaE += v * v
        }
        continue
      }
      const obsBase = gc * rows
      for (let r = 0; r < rows; r++) {
        const prev = prefixCol ? prefixCol[obsBase + r] : 0
        const sim = Math.min(1, prev + data[tplBase + r])
        const obs = obsCol[obsBase + r]
        const prevDiff = prev - obs
        const newDiff = sim - obs
        deltaE += newDiff * newDiff - prevDiff * prevDiff
        if (sim > obs) {
          overshootE += newDiff * newDiff
        }
      }
    }

    scored[ci] = { char: chars[ci], cost: deltaE + 0.45 * overshootE }
  }

  scored.sort((a, b) => a.cost - b.cost)
  return scored.slice(0, topK)
}

const PRUNER_WGSL = /* wgsl */ `
struct Params {
  numChars: u32,
  maxCols: u32,
  rows: u32,
  totalCols: u32,
  colOfX: i32,
  phase: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> atlasData: array<f32>;
@group(0) @binding(2) var<storage, read> dcStarts: array<i32>;
@group(0) @binding(3) var<storage, read> numColsArr: array<u32>;
@group(0) @binding(4) var<storage, read> obsCol: array<f32>;
@group(0) @binding(5) var<storage, read> prefixCol: array<f32>;
@group(0) @binding(6) var<storage, read_write> outCosts: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ci = gid.x;
  if (ci >= params.numChars) {
    return;
  }

  let metaIdx = params.phase * params.numChars + ci;
  let dcStart = dcStarts[metaIdx];
  let nCols = numColsArr[metaIdx];
  let stride = params.maxCols * params.rows;
  let dataBase = metaIdx * stride;

  var deltaE: f32 = 0.0;
  var overshootE: f32 = 0.0;

  for (var tc: u32 = 0u; tc < nCols; tc = tc + 1u) {
    let gc = params.colOfX + dcStart + i32(tc);
    let tplBase = dataBase + tc * params.rows;

    if (gc < 0 || u32(gc) >= params.totalCols) {
      for (var r: u32 = 0u; r < params.rows; r = r + 1u) {
        let v = atlasData[tplBase + r];
        deltaE = deltaE + v * v;
      }
      continue;
    }

    let obsBase = u32(gc) * params.rows;
    for (var r: u32 = 0u; r < params.rows; r = r + 1u) {
      let prev = prefixCol[obsBase + r];
      let sim = min(1.0, prev + atlasData[tplBase + r]);
      let obs = obsCol[obsBase + r];
      let prevDiff = prev - obs;
      let newDiff = sim - obs;
      deltaE = deltaE + (newDiff * newDiff - prevDiff * prevDiff);
      if (sim > obs) {
        overshootE = overshootE + newDiff * newDiff;
      }
    }
  }

  outCosts[ci] = deltaE + 0.45 * overshootE;
}
`

/**
 * WebGPU Compute Shader physical pruner: evaluates 3,755+ Chinese glyph templates in parallel
 * on the GPU in < 1ms, falling back seamlessly to CPU if WebGPU is unavailable.
 */
export class WebGpuPhysicalPruner {
  private device: GPUDevice | null = null
  private pipeline: GPUComputePipeline | null = null
  private packed: PackedPhaseAtlas | null = null

  private atlasBuf: GPUBuffer | null = null
  private dcBuf: GPUBuffer | null = null
  private nColsBuf: GPUBuffer | null = null
  private obsBuf: GPUBuffer | null = null
  private prefixBuf: GPUBuffer | null = null
  private outBuf: GPUBuffer | null = null
  private readBuf: GPUBuffer | null = null
  private paramBuf: GPUBuffer | null = null
  private bindGroup: GPUBindGroup | null = null
  private obsLen = 0

  async init(): Promise<boolean> {
    if (this.device && this.pipeline) return true
    if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
      return false
    }
    try {
      const gpu = (navigator as Navigator & { gpu: GPU }).gpu
      const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' })
      if (!adapter) return false
      const device = await adapter.requestDevice()
      const module = device.createShaderModule({ code: PRUNER_WGSL })
      const pipeline = device.createComputePipeline({
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      })
      this.device = device
      this.pipeline = pipeline
      return true
    } catch {
      return false
    }
  }

  uploadAtlasAndGrid(packed: PackedPhaseAtlas, obsCol: Float32Array): void {
    this.packed = packed
    this.obsLen = obsCol.length
    if (!this.device || !this.pipeline) return

    this.releaseBuffers()
    const d = this.device
    const GPUBufUsage = GPUBufferUsage

    const createStorage = (arr: Float32Array | Int32Array | Uint32Array) => {
      const byteLen = Math.max(4, Math.ceil(arr.byteLength / 4) * 4)
      const buf = d.createBuffer({
        size: byteLen,
        usage: GPUBufUsage.STORAGE | GPUBufUsage.COPY_DST,
      })
      d.queue.writeBuffer(buf, 0, arr.buffer, arr.byteOffset, arr.byteLength)
      return buf
    }

    this.atlasBuf = createStorage(packed.data)
    this.dcBuf = createStorage(packed.dcStarts)
    this.nColsBuf = createStorage(new Uint32Array(packed.numColsArr))
    this.obsBuf = createStorage(obsCol)
    this.prefixBuf = createStorage(new Float32Array(obsCol.length))

    const outBytes = Math.max(4, packed.numChars * 4)
    this.outBuf = d.createBuffer({
      size: outBytes,
      usage: GPUBufUsage.STORAGE | GPUBufUsage.COPY_SRC,
    })
    this.readBuf = d.createBuffer({
      size: outBytes,
      usage: GPUBufUsage.MAP_READ | GPUBufUsage.COPY_DST,
    })
    this.paramBuf = d.createBuffer({
      size: 32,
      usage: GPUBufUsage.UNIFORM | GPUBufUsage.COPY_DST,
    })

    this.bindGroup = d.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.paramBuf } },
        { binding: 1, resource: { buffer: this.atlasBuf } },
        { binding: 2, resource: { buffer: this.dcBuf } },
        { binding: 3, resource: { buffer: this.nColsBuf } },
        { binding: 4, resource: { buffer: this.obsBuf } },
        { binding: 5, resource: { buffer: this.prefixBuf } },
        { binding: 6, resource: { buffer: this.outBuf } },
      ],
    })
  }

  async pruneTopK(
    obsCol: Float32Array,
    prefixCol: Float32Array | null,
    totalCols: number,
    colOfX: number,
    phase: number,
    topK: number,
  ): Promise<Array<{ char: string; cost: number }>> {
    if (!this.packed) return []
    const packed = this.packed

    if (!this.device || !this.pipeline || !this.bindGroup || !this.paramBuf || !this.prefixBuf || !this.outBuf || !this.readBuf) {
      return pruneTopKCharsCpu(packed, obsCol, prefixCol, totalCols, colOfX, phase, topK)
    }

    const d = this.device
    const zeros = prefixCol ?? new Float32Array(this.obsLen)
    d.queue.writeBuffer(this.prefixBuf, 0, zeros.buffer, zeros.byteOffset, zeros.byteLength)

    const paramArr = new ArrayBuffer(32)
    const u32 = new Uint32Array(paramArr)
    const i32 = new Int32Array(paramArr)
    u32[0] = packed.numChars
    u32[1] = packed.maxCols
    u32[2] = packed.rows
    u32[3] = totalCols
    i32[4] = colOfX
    u32[5] = phase
    d.queue.writeBuffer(this.paramBuf, 0, paramArr)

    const encoder = d.createCommandEncoder()
    const pass = encoder.beginComputePass()
    pass.setPipeline(this.pipeline)
    pass.setBindGroup(0, this.bindGroup)
    pass.dispatchWorkgroups(Math.ceil(packed.numChars / 64))
    pass.end()

    encoder.copyBufferToBuffer(this.outBuf, 0, this.readBuf, 0, packed.numChars * 4)
    d.queue.submit([encoder.finish()])

    await this.readBuf.mapAsync(GPUMapMode.READ)
    const copy = new Float32Array(this.readBuf.getMappedRange().slice(0))
    this.readBuf.unmap()

    const scored: Array<{ char: string; cost: number }> = new Array(packed.numChars)
    for (let i = 0; i < packed.numChars; i++) {
      scored[i] = { char: packed.chars[i], cost: copy[i] }
    }
    scored.sort((a, b) => a.cost - b.cost)
    return scored.slice(0, topK)
  }

  private releaseBuffers() {
    this.atlasBuf?.destroy()
    this.dcBuf?.destroy()
    this.nColsBuf?.destroy()
    this.obsBuf?.destroy()
    this.prefixBuf?.destroy()
    this.outBuf?.destroy()
    this.readBuf?.destroy()
    this.paramBuf?.destroy()
    this.bindGroup = null
  }

  destroy() {
    this.releaseBuffers()
    this.device?.destroy()
    this.device = null
    this.pipeline = null
  }
}
