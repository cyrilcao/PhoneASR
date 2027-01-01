#!/usr/bin/env python3
"""
阶段 0 / 阶段 3 量化评测脚本：计算 CER（字错率）与领域关键词召回率。

输入格式示例 (pairs.tsv，每行: 参考文本<TAB>模型识别文本):
    国航981下高度到FL120使用ILS进近	国航981下高度到FL120使用ILS进近

用法:
    python tools/eval_asr_metrics.py --pairs eval_pairs.tsv --terms app/src/main/assets/asr/hotwords.txt
"""

import argparse
import re

PUNCT_AND_SPACE_RE = re.compile(r"[\s,，。\.!！\?？、;；:：\"'“”‘’\(\)（）\[\]【】]+")


def normalize_for_cer(text):
    return PUNCT_AND_SPACE_RE.sub("", text).upper()


def edit_distance(a, b):
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ca = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ca == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def load_terms(path):
    terms = []
    if not path:
        return terms
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            phrase = s.rsplit(":", 1)[0].strip() if ":" in s else s
            norm = normalize_for_cer(phrase)
            if norm and norm not in terms:
                terms.append(norm)
    return terms


def main():
    parser = argparse.ArgumentParser(description="Evaluate CER and domain term recall")
    parser.add_argument("--pairs", required=True, help="TSV file with <ref>\\t<hyp> per line")
    parser.add_argument("--terms", default="", help="Optional hotwords/terms file for recall calculation")
    args = parser.parse_args()

    terms = load_terms(args.terms)
    total_chars = 0
    total_edits = 0
    term_ref_hits = 0
    term_hyp_hits = 0
    sample_count = 0

    with open(args.pairs, "r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                print("[WARN] Line {} skipped (expected ref<TAB>hyp)".format(lineno))
                continue
            ref_raw, hyp_raw = parts[0], parts[1]
            ref = normalize_for_cer(ref_raw)
            hyp = normalize_for_cer(hyp_raw)

            edits = edit_distance(ref, hyp)
            total_edits += edits
            total_chars += len(ref)
            sample_count += 1

            for t in terms:
                c_ref = ref.count(t)
                if c_ref > 0:
                    term_ref_hits += c_ref
                    term_hyp_hits += min(c_ref, hyp.count(t))

    cer = (total_edits / float(total_chars) * 100.0) if total_chars > 0 else 0.0
    print("Samples Evaluated : {}".format(sample_count))
    print("Total Ref Chars   : {}".format(total_chars))
    print("Total Edit Dist   : {}".format(total_edits))
    print("CER               : {:.2f}%".format(cer))
    if terms:
        recall = (term_hyp_hits / float(term_ref_hits) * 100.0) if term_ref_hits > 0 else 0.0
        print("Domain Term Hits  : {}/{} (Recall: {:.2f}%)".format(term_hyp_hits, term_ref_hits, recall))


if __name__ == "__main__":
    main()
