#!/usr/bin/env python3
"""
Sherpa-onnx 模型下载与自动部署脚本
支持：
1. 流式声学识别模型 (Zipformer INT8)
2. 标点符号恢复模型 (CT-Transformer INT8)
3. 说话人识别/声纹模型 (3D-Speaker ERes2Net)
"""

import os
import sys
import tarfile
import urllib.request
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TARGET_DIR = os.path.join(BASE_DIR, "app", "src", "main", "assets", "asr")

PUNCT_ARCHIVE = "sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12-int8.tar.bz2"
SPEAKER_ONNX = "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"

DOWNLOADS = [
    {
        "name": "标点恢复模型 (CT-Transformer INT8)",
        "type": "archive",
        "archive_name": PUNCT_ARCHIVE,
        "urls": [
            f"https://gh-proxy.com/https://github.com/k2-fsa/sherpa-onnx/releases/download/punctuation-models/{PUNCT_ARCHIVE}",
            f"https://github.com/k2-fsa/sherpa-onnx/releases/download/punctuation-models/{PUNCT_ARCHIVE}"
        ],
        "extract_mapping": {
            "model.int8.onnx": "punct_model.int8.onnx"
        },
        "target_files": ["punct_model.int8.onnx"]
    },
    {
        "name": "说话人识别模型 (3D-Speaker ERes2Net)",
        "type": "single",
        "dest_name": "speaker.onnx",
        "urls": [
            f"https://gh-proxy.com/https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/{SPEAKER_ONNX}",
            f"https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/{SPEAKER_ONNX}"
        ],
        "target_files": ["speaker.onnx"]
    }
]

def download_file(urls, dest_path):
    temp_path = dest_path + ".tmp"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    for url in urls:
        try:
            print(f"[*] 正在从以下地址下载:\n    {url}")
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as response, open(temp_path, "wb") as out_file:
                total_size = int(response.info().get("Content-Length", -1))
                downloaded = 0
                block_size = 65536
                last_pct = -1
                while True:
                    buf = response.read(block_size)
                    if not buf:
                        break
                    downloaded += len(buf)
                    out_file.write(buf)
                    if total_size > 0:
                        pct = int(downloaded * 100.0 / total_size)
                        if pct != last_pct and pct % 5 == 0:
                            last_pct = pct
                            sys.stdout.write(f"\r    进度: {downloaded/(1024*1024):.1f}MB / {total_size/(1024*1024):.1f}MB ({pct}%)")
                            sys.stdout.flush()
            if os.path.exists(dest_path):
                os.remove(dest_path)
            os.rename(temp_path, dest_path)
            print("\n[+] 下载完成!")
            return True
        except Exception as e:
            print(f"\n[-] 失败 ({e})，尝试备用源...")
            if os.path.exists(temp_path):
                try: os.remove(temp_path)
                except: pass
    return False

def main():
    os.makedirs(TARGET_DIR, exist_ok=True)
    print(f"[*] 模型目标目录: {TARGET_DIR}")

    for item in DOWNLOADS:
        print(f"\n======================================")
        print(f"[*] 检查任务: {item['name']}")
        all_exist = all(os.path.exists(os.path.join(TARGET_DIR, f)) for f in item["target_files"])
        if all_exist:
            print(f"[+] 该模块已存在，跳过下载。")
            continue

        if item["type"] == "archive":
            archive_path = os.path.join(BASE_DIR, item["archive_name"])
            if not os.path.exists(archive_path) or os.path.getsize(archive_path) < 1000000:
                ok = download_file(item["urls"], archive_path)
                if not ok:
                    print(f"[-] {item['name']} 下载失败，跳过。")
                    continue
            print("[*] 正在解压并提取...")
            with tarfile.open(archive_path, "r:bz2") as tar:
                for member in tar.getmembers():
                    base_name = os.path.basename(member.name)
                    if base_name in item["extract_mapping"]:
                        target_filename = item["extract_mapping"][base_name]
                        dest_path = os.path.join(TARGET_DIR, target_filename)
                        print(f"    提取: {base_name} => {target_filename}")
                        f_in = tar.extractfile(member)
                        if f_in:
                            with open(dest_path, "wb") as f_out:
                                shutil.copyfileobj(f_in, f_out)
            # 清理压缩包
            try:
                os.remove(archive_path)
            except:
                pass

        elif item["type"] == "single":
            dest_path = os.path.join(TARGET_DIR, item["dest_name"])
            ok = download_file(item["urls"], dest_path)
            if not ok:
                print(f"[-] {item['name']} 下载失败，跳过。")
                continue

    print(f"\n======================================")
    print("[+] 当前 assets/asr/ 目录文件清单：")
    for f in os.listdir(TARGET_DIR):
        p = os.path.join(TARGET_DIR, f)
        if os.path.isfile(p):
            print(f"    - {f} ({os.path.getsize(p)/(1024*1024):.2f} MB)")

if __name__ == "__main__":
    main()
