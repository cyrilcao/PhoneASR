#!/usr/bin/env python3
"""
阶段 3 工具：预处理民航/机务混合文本语料，输出供 KenLM (lmplz) 训练的 corpus.txt。
默认将中文按单字空格拆开，连续大写英文缩写作为整体或按字母拆开（--split-ascii）。

示例:
    python tools/prepare_kenlm_corpus.py --input raw_atc.txt --output corpus.txt
    lmplz -o 3 --prune 0 1 2 < corpus.txt > domain_3gram.arpa
    build_binary domain_3gram.arpa app/src/main/assets/asr/domain_3gram.bin
"""

import argparse
import re

ASCII_WORD_RE = re.compile(r"[A-Za-z0-9]+")


def is_cjk(ch):
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0xF900 <= code <= 0xFAFF
    )


def tokenize_line(line, split_ascii=False):
    tokens = []
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch.isspace():
            i += 1
            continue
        if is_cjk(ch):
            tokens.append(ch)
            i += 1
        elif ch.isascii() and ch.isalnum():
            m = ASCII_WORD_RE.match(line, i)
            word = m.group(0).upper()
            if split_ascii:
                tokens.extend(list(word))
            else:
                tokens.append(word)
            i = m.end()
        else:
            # 跳过标点符号，KenLM 声学解码融合文本一般不含标点
            i += 1
    return " ".join(tokens)


def main():
    parser = argparse.ArgumentParser(description="Prepare corpus.txt for KenLM 3-gram training")
    parser.add_argument("--input", required=True, help="Raw domain text file (one sentence per line)")
    parser.add_argument("--output", required=True, help="Output tokenized corpus.txt")
    parser.add_argument("--split-ascii", action="store_true", help="Split ASCII words into single chars (e.g., FL -> F L)")
    args = parser.parse_args()

    kept = 0
    with open(args.input, "r", encoding="utf-8") as fin, open(args.output, "w", encoding="utf-8") as fout:
        for raw in fin:
            tok = tokenize_line(raw.strip(), split_ascii=args.split_ascii)
            if tok:
                fout.write(tok + "\n")
                kept += 1

    print("[+] Done. Wrote {} sentences to {}".format(kept, args.output))


if __name__ == "__main__":
    main()
