import { CHINESE_3500_CHARS } from './chinese3500'
import type { ChineseDictSize, SolverMode } from './types'

export const DIGITS_CHARS = '0123456789'
export const MONEY_CHARS = '0123456789.,万亿元块%:- '
export const LOWER_CHARS = 'abcdefghijklmnopqrstuvwxyz'
export const UPPER_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
export const ALPHANUM_CHARS =
  '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_-.'

/**
 * Curated high-frequency Chinese characters ordered roughly by everyday WeChat chat frequency.
 * Kept compact (~620 chars) for sub-second browser canvas pre-rendering & WASM/JS beam search in MVP v1.
 */
export const COMMON_CHINESE_CHARS =
  '的一是不了在人有我他这个们中来上大为和国地到以说时要就出会可也你对生能而子那得于着下自之年过发后作里用道行所然家种事成方多经么去法学如都同现当没动面起看定天分还进好小部其些主样理心她本前开但因只从想实日军者意无力它与长把机十民第公此已工使情明性知全三又关点正业外将两高间由问很最重并物手应战向头文体政美相见被利什二等产或新己制身果加西斯月话合回特代内信表化老给世位次度门任常先海通教儿原东声提立及比员解水名真论处走义各入几口认条平系气题活尔更别打女变四神总何电数安少报才结反受目太量再感建务做接必场件计管期市直德资命山金指克许统区保至队形社便空决治展马科司五基眼书非则听白却界达光放强即像难且权思王象完设式色路记南品住告类求据程北边死张该交规万取拉格望觉术领共确传师观清今切院让识候带导争运笑飞风步改收根干造言联持组每济车亲极林服快办议往元英士证近失转夫令准布始怎呢存未远叫台单影具罗字爱击流备兵连调深商算质团红集百需价花党华城石级整乐浪京选写低号钱满约客谈买卖票合同额款付账卡码验证密微聊群发消息图截图屏晚早午周点钟分秒半约饭吃喝玩睡班司项目报价预算确认收到谢拜托烦请帮忙急待复回复查核审改删加减乘除零壹贰叁肆伍陆柒捌玖拾佰仟亿千百块毛角折税费率息贷借还欠赚亏涨跌股票基金币货单订物流递址省市区县街楼室层栋户姓氏联系电话邮寄箱账号名登注册录绑解冻封禁风险安全隐私保护打码糊还原测试演示效果'

// Deduplicated compact Chinese (~650 chars) + digits + common chat punctuation
export const CHINESE_MODE_CHARS = Array.from(
  new Set((DIGITS_CHARS + '，。？！：；、,.?!:;- ' + COMMON_CHINESE_CHARS).split('')),
).join('')

// Full GB2312 Level-1 (3,755 Chinese chars) + digits + English + common chat punctuation
export const CHINESE_3500_MODE_CHARS = Array.from(
  new Set(
    (
      DIGITS_CHARS +
      '，。？！：；、,.?!:;- ' +
      LOWER_CHARS +
      UPPER_CHARS +
      CHINESE_3500_CHARS
    ).split(''),
  ),
).join('')

/**
 * High-frequency everyday Chinese chat bigrams & phrases (used as lightweight log-prob LM prior).
 */
const COMMON_PHRASES = [
  '合同金额', '金额是', '合同是', '报价是', '价格是', '费用是', '一共是', '总共是',
  '1000万', '100万', '500万', '200万', '50万', '10万', '1万', '万元', '人民币',
  '验证码', '密码是', '账号是', '手机号', '微信号', '电话号', '银行卡', '身份证',
  '明天下午', '明天上午', '明天晚上', '今天下午', '今天上午', '今天晚上', '后天下午',
  '下午3点', '上午10点', '下午2点', '晚上8点', '3点开会', '点开会', '点钟', '开会',
  '一起吃饭', '晚上一起', '什么时候', '怎么回事', '多少钱', '方便吗', '发我一下',
  '看一下', '确认一下', '等一下', '聊一下', '问一下', '查一下', '核对一下', '处理一下',
  '项目报价', '项目进度', '合作方案', '最终确认', '已经收到', '已经发了', '没有问题',
  '没问题', '可以的', '好的呢', '谢谢你', '不好意思', '麻烦你', '拜托了', '辛苦了',
  '马上就好', '大概多少', '差不多', '左右吧', '不是的', '应该是', '可能是', '必须是',
  '微信聊天', '聊天记录', '打码截图', '马赛克', '安全测试', '公司地址', '收货地址',
  '转账给你', '已经转了', '收款码', '支付宝', '信用卡', '订单号', '快递单', '运单号',
  '登录密码', '支付密码', '开机密码', '无线密码', '房间号', '验证码是', '口令是',
  '周末一起', '明天见', '回头聊', '先这样', '有空吗', '在吗', '你在哪', '回家了',
  '加班中', '刚下班', '在路上', '马上到', '迟到了', '别忘了', '记得发', '抓紧时间',
]

export class CompactLanguageModel {
  private unigramLogP = new Map<string, number>()
  private bigramLogP = new Map<string, number>()
  private defaultUniLogP = -8.2
  private defaultBiLogP = -4.5

  constructor() {
    // 1. Unigram log-probs from frequency order across full 3,755 GB2312 Level-1 table
    const chars = Array.from(new Set(CHINESE_3500_CHARS.split('')))
    const n = chars.length
    for (let i = 0; i < n; i++) {
      // Zipf-like smooth log probability in [-2.8, -9.8]
      const rank = i + 1
      this.unigramLogP.set(chars[i], -2.8 - 0.85 * Math.log(rank))
    }
    for (const d of DIGITS_CHARS) {
      this.unigramLogP.set(d, -3.3)
    }
    for (const p of '，。？！：:,.?!- ') {
      this.unigramLogP.set(p, -4.4)
    }

    // 2. Bigram boosts from everyday chat phrases
    const pairCounts = new Map<string, number>()
    for (const phrase of COMMON_PHRASES) {
      const arr = Array.from(phrase)
      for (let i = 0; i < arr.length - 1; i++) {
        const pair = arr[i] + arr[i + 1]
        pairCounts.set(pair, (pairCounts.get(pair) ?? 0) + 1)
      }
    }
    for (const [pair, count] of pairCounts.entries()) {
      // Strong positive log-likelihood boost relative to backoff
      this.bigramLogP.set(pair, -0.6 + Math.min(0.4, 0.15 * Math.log(count + 1)))
    }
  }

  /**
   * Conditional log-probability score log P(curr | prev)
   */
  scoreTransition(prev: string | null, curr: string): number {
    const uni = this.unigramLogP.get(curr) ?? this.defaultUniLogP
    if (!prev) return uni

    const key = prev + curr
    const bi = this.bigramLogP.get(key)
    if (bi !== undefined) {
      return bi
    }

    // Structural transitions (digits -> digits, digits -> units, ascii -> ascii)
    const prevIsDigit = prev >= '0' && prev <= '9'
    const currIsDigit = curr >= '0' && curr <= '9'
    if (prevIsDigit && currIsDigit) {
      return -1.1
    }
    if (prevIsDigit && '万亿元块点号月日年%.,:'.includes(curr)) {
      return -1.3
    }
    if (prev === '.' && currIsDigit) {
      return -1.4
    }
    const prevIsAlpha = /[a-zA-Z_]/.test(prev)
    const currIsAlpha = /[a-zA-Z0-9_]/.test(curr)
    if (prevIsAlpha && currIsAlpha) {
      return -1.5
    }

    // Smooth backoff to unigram
    return 0.45 * uni + 0.55 * this.defaultBiLogP
  }

  scoreSequence(text: string): number {
    const arr = Array.from(text)
    let sum = 0
    for (let i = 0; i < arr.length; i++) {
      sum += this.scoreTransition(i > 0 ? arr[i - 1] : null, arr[i])
    }
    return sum
  }
}

export const defaultLanguageModel = new CompactLanguageModel()

export function getCharsetForMode(
  mode: SolverMode,
  customCharset?: string,
  chineseDictSize: ChineseDictSize = 'fast-650',
): string[] {
  const raw =
    customCharset && customCharset.trim().length > 0
      ? customCharset
      : mode === 'digits'
        ? DIGITS_CHARS
        : mode === 'alphanumeric'
          ? ALPHANUM_CHARS
          : mode === 'chinese' || mode === 'webgpu-llm'
            ? chineseDictSize === 'full-3755'
              ? CHINESE_3500_MODE_CHARS
              : CHINESE_MODE_CHARS
            : ALPHANUM_CHARS

  return Array.from(new Set(Array.from(raw)))
}

export interface TemplateSlot {
  /** Allowed characters for this position */
  candidates: string[]
  /** Whether this slot is a fixed anchor literal */
  isFixed: boolean
}

/**
 * Parse a template string into per-position candidate sets.
 * Wildcards:
 *   # -> digits 0-9
 *   ? -> active mode charset (or digits+alphanum+common Chinese depending on mode)
 *   a -> lowercase a-z
 *   A -> uppercase A-Z
 *   any other char -> literal fixed character
 */
export function parseTemplateSlots(
  template: string,
  wildcardCharset: string[],
  pinnedChars: Record<number, string>,
): TemplateSlot[] {
  const chars = Array.from(template)
  const digits = Array.from(DIGITS_CHARS)
  const lower = Array.from(LOWER_CHARS)
  const upper = Array.from(UPPER_CHARS)

  return chars.map((ch, idx) => {
    const pinned = pinnedChars[idx]
    if (pinned && pinned.length > 0) {
      return { candidates: [Array.from(pinned)[0]], isFixed: true }
    }
    if (ch === '#') return { candidates: digits, isFixed: false }
    if (ch === '?') return { candidates: wildcardCharset, isFixed: false }
    if (ch === 'a') return { candidates: lower, isFixed: false }
    if (ch === 'A') return { candidates: upper, isFixed: false }
    return { candidates: [ch], isFixed: true }
  })
}
