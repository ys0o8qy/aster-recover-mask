#!/usr/bin/env python3
"""
Build compact Chinese Word Lexicon (Top 45,000 real words) + Weighted Bigram table (Top 40,000 pairs)
from MIT-licensed jieba/dict.txt for pure-frontend Word-Aware Lattice Beam Search.
"""
import math
import os
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DICT_PATH = "/Users/nspzoow/.gemini/antigravity-cli/brain/6141bdc4-674d-4609-99a0-4684c67deb2a/scratch/jieba_dict.txt"
CH3500_PATH = os.path.join(ROOT, "src/engine/chinese3500.ts")
OUT_PATH = os.path.join(ROOT, "public/assets/zh-lexicon.txt")

# Load allowed 3,755 GB2312 Level-1 Chinese characters
with open(CH3500_PATH, "r", encoding="utf-8") as f:
    ts = f.read()
allowed = set(re.findall(r"[\u4e00-\u9fff]", "".join(re.findall(r"'([^']+)'", ts))))

words = {}
bigrams = defaultdict(float)

with open(DICT_PATH, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        w = parts[0]
        try:
            freq = int(parts[1])
        except ValueError:
            continue
        if freq < 3:
            continue
        if not all(c in allowed for c in w):
            continue
        if 2 <= len(w) <= 4:
            words[w] = max(words.get(w, 0), freq)
        # Accumulate weighted adjacent bigrams from every real Chinese word
        if len(w) >= 2:
            for i in range(len(w) - 1):
                bigrams[w[i] + w[i + 1]] += freq

# Inject everyday WeChat colloquial words & modern tech terms with realistic frequency boost
CHAT_BOOST_WORDS = [
    ("不清楚", 45000), ("不知道", 80000), ("没问题", 75000), ("不好意思", 60000),
    ("发我一下", 25000), ("看一下", 55000), ("确认一下", 30000), ("等一下", 45000),
    ("消融一下", 12000), ("端到端", 20000), ("深度图", 15000), ("微信号", 45000),
    ("手机号", 55000), ("验证码", 60000), ("合同金额", 25000), ("马赛克", 30000),
    ("聊天记录", 35000), ("下午", 90000), ("明天", 110000), ("开会", 70000),
    ("一起吃饭", 20000), ("收到", 85000), ("好的", 120000), ("谢谢", 120000),
    ("虚化", 18000), ("散景", 10000), ("消融", 15000), ("迁移", 30000),
    ("拆解", 20000), ("建模", 25000), ("预测", 45000), ("爆炸", 35000),
    ("消防通道", 15000), ("鞋架", 12000), ("监控", 40000), ("邻居", 40000),
]
for w, f in CHAT_BOOST_WORDS:
    if all(c in allowed for c in w):
        words[w] = max(words.get(w, 0), f)
        for i in range(len(w) - 1):
            bigrams[w[i] + w[i + 1]] += f

# Select Top 45,000 words and Top 40,000 bigrams
top_words = sorted(words.items(), key=lambda kv: kv[1], reverse=True)[:45000]
top_bigrams = sorted(bigrams.items(), key=lambda kv: kv[1], reverse=True)[:40000]

max_wf = math.log(top_words[0][1] + 1)
max_bf = math.log(top_bigrams[0][1] + 1)

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
with open(OUT_PATH, "w", encoding="utf-8") as out:
    # Header: ZHL1 <wordCount> <bigramCount>
    out.write(f"ZHL1 {len(top_words)} {len(top_bigrams)}\n")
    # Compact bucketed format: word + single base-36 score char (0..9a..z -> 0..35)
    b36 = "0123456789abcdefghijklmnopqrstuvwxyz"
    w_tokens = []
    for w, freq in top_words:
        score = int(round((math.log(freq + 1) / max_wf) * 35))
        score = max(1, min(35, score))
        w_tokens.append(f"{w}{b36[score]}")
    out.write(" ".join(w_tokens) + "\n")

    b_tokens = []
    for bg, freq in top_bigrams:
        score = int(round((math.log(freq + 1) / max_bf) * 35))
        score = max(1, min(35, score))
        b_tokens.append(f"{bg}{b36[score]}")
    out.write(" ".join(b_tokens) + "\n")

raw_size = os.path.getsize(OUT_PATH)
print(f"Wrote {OUT_PATH}: {len(top_words)} words, {len(top_bigrams)} bigrams, raw={raw_size} bytes")
