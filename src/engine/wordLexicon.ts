import { CHINESE_3500_CHARS } from './chinese3500'

const BASE36 = '0123456789abcdefghijklmnopqrstuvwxyz'

function isCjk(ch: string): boolean {
  const c = ch.charCodeAt(0)
  return c >= 0x4e00 && c <= 0x9fff
}

/**
 * Word-level Chinese language model backed by 45,000 real corpus words + 40,000 weighted bigrams.
 * Dramatically eliminates non-word rare-character gibberish during Beam Search with O(1) lookup.
 */
export class WordLexiconLm {
  readonly wordCount: number
  readonly bigramCount: number
  private words = new Map<string, number>()
  private bigrams = new Map<string, number>()
  private unigramLogP = new Map<string, number>()

  constructor(words: Map<string, number>, bigrams: Map<string, number>) {
    this.words = words
    this.bigrams = bigrams
    this.wordCount = words.size
    this.bigramCount = bigrams.size

    const chars = Array.from(new Set(CHINESE_3500_CHARS.split('')))
    for (let i = 0; i < chars.length; i++) {
      // Smooth Zipf unigram log-prior in [-2.6, -9.6]
      this.unigramLogP.set(chars[i], -2.6 - 0.85 * Math.log(i + 1))
    }
  }

  /**
   * Score adding `curr` after `prefixTail` (last up to 3 characters).
   * Combines real corpus bigram log-prob with 2/3/4-char dictionary word completion bonuses.
   */
  scoreStep(prefixTail: string, curr: string): number {
    const uni = this.unigramLogP.get(curr) ?? (/[0-9]/.test(curr) ? -3.1 : -5.5)
    const tailChars = Array.from(prefixTail)
    const prev = tailChars.length > 0 ? tailChars[tailChars.length - 1] : null

    if (!prev) {
      return uni
    }

    // 1. Structural ASCII / digit transitions
    const prevDigit = prev >= '0' && prev <= '9'
    const currDigit = curr >= '0' && curr <= '9'
    if (prevDigit && currDigit) return -0.8
    if (prevDigit && '万亿元块点号月日年%.,:'.includes(curr)) return -1.0
    if (/[a-zA-Z_]/.test(prev) && /[a-zA-Z0-9_]/.test(curr)) return -1.2

    // 2. Real corpus bigram score
    const bgScore = this.bigrams.get(prev + curr)
    let score =
      bgScore !== undefined
        ? -2.8 + bgScore * 2.5 // range [-2.8, -0.3]
        : isCjk(prev) && isCjk(curr)
          ? 0.45 * uni - 4.4 // penalize unseen CJK-CJK random pairs
          : 0.55 * uni - 2.2

    // 3. Real Chinese dictionary word completion bonus (2, 3, and 4-char words)
    const suffix2 = prev + curr
    const w2 = this.words.get(suffix2)
    if (w2 !== undefined) {
      score += 1.4 + w2 * 2.2
    }

    if (tailChars.length >= 2) {
      const suffix3 = tailChars[tailChars.length - 2] + suffix2
      const w3 = this.words.get(suffix3)
      if (w3 !== undefined) {
        score += 2.6 + w3 * 2.6
      }
    }

    if (tailChars.length >= 3) {
      const suffix4 = tailChars[tailChars.length - 3] + tailChars[tailChars.length - 2] + suffix2
      const w4 = this.words.get(suffix4)
      if (w4 !== undefined) {
        score += 3.4 + w4 * 3.0
      }
    }

    return score
  }

  /**
   * Score a complete candidate sentence (used during final exact re-ranking).
   */
  scoreSequence(text: string): number {
    const arr = Array.from(text)
    let sum = 0
    for (let i = 0; i < arr.length; i++) {
      const tail = arr.slice(Math.max(0, i - 3), i).join('')
      sum += this.scoreStep(tail, arr[i])
    }
    return sum
  }

  hasWord(word: string): boolean {
    return this.words.has(word)
  }
}

/**
 * Parse compact ZHL1 text produced by scripts/build_lexicon.py (< 15ms for 45k words + 40k bigrams).
 */
export function parseWordLexicon(rawText: string): WordLexiconLm {
  const lines = rawText.trim().split('\n')
  if (lines.length < 3 || !lines[0].startsWith('ZHL1')) {
    throw new Error('Invalid ZHL1 Chinese lexicon format')
  }

  const words = new Map<string, number>()
  const bigrams = new Map<string, number>()

  for (const tok of lines[1].split(' ')) {
    if (tok.length < 3) continue
    const scoreChar = tok[tok.length - 1]
    const s = BASE36.indexOf(scoreChar)
    if (s <= 0) continue
    words.set(tok.slice(0, -1), s / 35)
  }

  for (const tok of lines[2].split(' ')) {
    if (tok.length < 3) continue
    const scoreChar = tok[tok.length - 1]
    const s = BASE36.indexOf(scoreChar)
    if (s <= 0) continue
    bigrams.set(tok.slice(0, -1), s / 35)
  }

  return new WordLexiconLm(words, bigrams)
}
