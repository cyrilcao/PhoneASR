#!/usr/bin/env python3
"""
Sherpa-onnx 预训练 Zipformer 中文流式 INT8 模型下载脚本 (支持断点续传)
"""

import os
import sys
import tarfile
import urllib.request
import shutil

URL = "https://ghfast.top/https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2"
ARCHIVE_NAME = "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2"
TARGET_DIR = os.path.join(os.path.dirname(__file__), "app", "src", "main", "assets", "asr")
EXPECTED_TOTAL_SIZE = 511274346

FILE_MAPPING = {
    "encoder-epoch-99-avg-1.int8.onnx": "encoder.int8.onnx",
    "decoder-epoch-99-avg-1.onnx": "decoder.onnx",
    "joiner-epoch-99-avg-1.int8.onnx": "joiner.int8.onnx",
    "tokens.txt": "tokens.txt"
}

def download_with_resume(url, archive_path):
    existing_size = os.path.getsize(archive_path) if os.path.exists(archive_path) else 0

    if existing_size >= EXPECTED_TOTAL_SIZE:
        print(f"[+] 压缩包已完整下载 ({existing_size / (1024*1024):.1f} MB)")
        return

    headers = {"User-Agent": "Mozilla/5.0"}
    mode = 'wb'
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"
        mode = 'ab'
        print(f"[*] 发现已下载 {existing_size / (1024*1024):.1f} MB，正在执行断点续传剩余 {(EXPECTED_TOTAL_SIZE - existing_size) / (1024*1024):.1f} MB ...")
    else:
        print(f"[*] 开始全量下载: {EXPECTED_TOTAL_SIZE / (1024*1024):.1f} MB ...")

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as response, open(archive_path, mode) as out_file:
        downloaded = existing_size
        block_size = 65536
        last_percent = -1
        while True:
            buffer = response.read(block_size)
            if not buffer:
                break
            downloaded += len(buffer)
            out_file.write(buffer)
            percent = int(downloaded * 100.0 / EXPECTED_TOTAL_SIZE)
            if percent != last_percent and percent % 2 == 0:
                last_percent = percent
                sys.stdout.write(f"\r下载进度: {downloaded / (1024*1024):.1f}MB / {EXPECTED_TOTAL_SIZE / (1024*1024):.1f}MB ({percent}%)")
                sys.stdout.flush()

    print(f"\n[+] 下载完成，文件总大小: {os.path.getsize(archive_path) / (1024*1024):.1f} MB")

def main():
    os.makedirs(TARGET_DIR, exist_ok=True)
    archive_path = os.path.join(os.path.dirname(__file__), ARCHIVE_NAME)

    download_with_resume(URL, archive_path)

    print("[*] 正在解压并提取声学模型到 assets/asr/ ...")
    with tarfile.open(archive_path, "r:bz2") as tar:
        for member in tar.getmembers():
            base_name = os.path.basename(member.name)
            if base_name in FILE_MAPPING:
                target_filename = FILE_MAPPING[base_name]
                dest_path = os.path.join(TARGET_DIR, target_filename)
                print(f"  -> 正在提取: {base_name} => {target_filename}")
                file_obj = tar.extractfile(member)
                if file_obj:
                    with open(dest_path, "wb") as f_out:
                        shutil.copyfileobj(file_obj, f_out)

    print("\n[+] 验证 assets/asr/ 中的模型文件：")
    for dst in FILE_MAPPING.values():
        dest_path = os.path.join(TARGET_DIR, dst)
        if os.path.exists(dest_path):
            size = os.path.getsize(dest_path)
            print(f"    - {dst}: {size / (1024*1024):.2f} MB")
        else:
            print(f"    - {dst}: 缺失!")

    print("\n[+] 离线模型部署完毕！")

if __name__ == "__main__":
    main()
