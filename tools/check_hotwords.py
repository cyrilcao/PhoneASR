#!/usr/bin/env python3
"""
阶段 0 / 阶段 3 工具：校验 hotwords.txt 与当前声学模型 tokens.txt 的词表映射兼容性。
用法:
    python tools/check_hotwords.py
    python tools/check_hotwords.py --hotwords path/to/hotwords.txt --tokens path/to/tokens.txt
"""

import argparse
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TOKENS = os.path.join(BASE_DIR, "app", "src", "main", "assets", "asr", "tokens.txt")
DEFAULT_HOTWORDS = os.path.join(BASE_DIR, "app", "src", "main", "assets", "asr", "hotwords.txt")


def load_tokens(path):
    vocab = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                vocab[parts[0]] = int(parts[1])
    return vocab


def find_bpe_segments(word, vocab):
    """贪心检查英文词在 tokens.txt 中是否存在带 ▁ 的 BPE 子词路径（仅作 Stage 0 诊断参考）"""
    n = len(word)
    segments = []
    idx = 0
    while idx < n:
        matched = None
        for end in range(n, idx, -1):
            piece = word[idx:end]
            candidate = ("\u2581" + piece) if idx == 0 else piece
            if candidate in vocab:
                matched = candidate
                break
        if matched is None:
            for end in range(n, idx, -1):
                piece = word[idx:end]
                if piece in vocab:
                    matched = piece
                    break
        if matched is None:
            return None
        segments.append(matched)
        idx += len(matched.lstrip("\u2581"))
    return segments


def main():
    parser = argparse.ArgumentParser(description="Validate hotwords.txt against tokens.txt")
    parser.add_argument("--tokens", default=DEFAULT_TOKENS, help="Path to tokens.txt")
    parser.add_argument("--hotwords", default=DEFAULT_HOTWORDS, help="Path to hotwords.txt")
    args = parser.parse_args()

    if not os.path.exists(args.tokens):
        print("[-] tokens.txt not found:", args.tokens)
        sys.exit(1)
    if not os.path.exists(args.hotwords):
        print("[-] hotwords.txt not found:", args.hotwords)
        sys.exit(1)

    vocab = load_tokens(args.tokens)
    print("[*] Loaded tokens.txt: {} tokens".format(len(vocab)))

    seen = {}
    valid_count = 0
    oov_count = 0
    warning_count = 0

    with open(args.hotwords, "r", encoding="utf-8") as f:
        for lineno, raw_line in enumerate(f, 1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            weight = None
            phrase = line
            if ":" in line:
                left, right = line.rsplit(":", 1)
                try:
                    weight = float(right.strip())
                    phrase = left.strip()
                except ValueError:
                    phrase = line

            norm_phrase = " ".join(phrase.upper().split())
            if norm_phrase in seen:
                print("[WARN] Line {}: duplicate hotword '{}' (first at line {})".format(lineno, norm_phrase, seen[norm_phrase]))
                warning_count += 1
            seen[norm_phrase] = lineno

            if weight is not None and (weight < 0.5 or weight > 4.0):
                print("[WARN] Line {}: '{}' weight {} outside recommended [0.5, 4.0]".format(lineno, norm_phrase, weight))
                warning_count += 1

            missing = [ch for ch in norm_phrase if not ch.isspace() and ch not in vocab]
            if missing:
                print("[OOV ] Line {}: '{}' -> missing token(s) in tokens.txt: {}".format(lineno, phrase, ", ".join(missing)))
                oov_count += 1
                continue

            valid_count += 1
            # 诊断纯 ASCII 英文缩写的 BPE 子词分布
            if all(ord(c) < 128 for c in norm_phrase.replace(" ", "")):
                bpe_seg = find_bpe_segments(norm_phrase.replace(" ", ""), vocab)
                print("[OK  ] Line {}: '{}' (w={}) | cjkchar=({}) | bpe_guess={}".format(
                    lineno,
                    norm_phrase,
                    weight,
                    " ".join(norm_phrase.replace(" ", "")),
                    " ".join(bpe_seg) if bpe_seg else "N/A"
                ))
            else:
                print("[OK  ] Line {}: '{}' (w={})".format(lineno, norm_phrase, weight))

    print("\nSummary: valid={}, oov_skipped={}, warnings={}".format(valid_count, oov_count, warning_count))


if __name__ == "__main__":
    main()
