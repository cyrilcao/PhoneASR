# PhoneASR - Android 端侧离线语音识别引擎

基于 **sherpa-onnx** 与 **流式 Zipformer (INT8)**，结合 **动态热词注入 (模式 1)**、**浅层语言模型 Shallow Fusion (模式 2)**、**CT-Transformer 离线标点恢复** 与 **3D-Speaker 说话人声纹识别** 构建的高性能 Android 原生离线 ASR 应用。

---

## 1. 架构特性

* **离线全链路**：ASR、标点、声纹全部端侧本地推理，无需云端依赖。
* **三段式异步流水线**：
  1. **采集层**（`AudioRecordManager` + `PcmFramePool`）：16kHz PCM 单声道采集，复用固定容量对象池并通过有界 `Channel` 投递，杜绝每 100ms 频繁分配数组与背压阻塞。
  2. **ASR 单线程消费层**（`AsrDecodeThread`）：严格单线程顺序操作 `OnlineStream`，实时更新转写文本（UI 150ms 节流刷新）并记录首字/P95 延迟与 RTF。
  3. **句末串行后处理层**（`AsrPostProcessThread`）：句末通过独立单消费者队列串行执行 **CT-Transformer 标点恢复** + **ERes2Net 声纹识别**，按 `utteranceId` 原地回填对话，不阻塞实时解码。
* **声纹质量门控与候选确认**：
  * 句内采用定长环形缓冲 `SentenceAudioRingBuffer`（1.0s 下限、4.0s 上限、过滤句尾静音）。
  * 过滤低音量与低有效语音占比片段；未知声音先进入候选池，连续确认 2 段后晋升为正式 `说话人 N`；每人样本上限 6 条，防止特征漂移。
* **热词规范化与原子模型部署**：
  * `HotwordNormalizer` 基于 `tokens.txt` 校验并过滤 OOV 词条，统一英文大小写、去重并钳位权重到 `[0.5, 4.0]`。
  * `AsrModelCopier` 采用 `.tmp` 临时文件写入、落盘校验后原子重命名，配合 `.meta`（大小 + SHA-256）防止损坏或半截文件。
* **工程实验与评测闭环**：
  * App 内置 **场景切句预设切换**（听写/平衡/会议/高噪）、**实验调参面板**（线程数 1~4、LM Scale 0.1~0.5、模块开关）与 **本地 WAV 流式回放评测**。
  * 仓库配套 `tools/` Python 脚本，支持 PC 端热词词表校验、KenLM 语料预处理和 CER/领域词召回率评测。

---

## 2. 目录结构

```
PhoneASR/
├── app/
│   ├── src/main/
│   │   ├── assets/asr/               # 离线模型与配置资源
│   │   │   ├── encoder.int8.onnx     # Zipformer Encoder (INT8)
│   │   │   ├── decoder.onnx          # Zipformer Decoder
│   │   │   ├── joiner.int8.onnx      # Zipformer Joiner (INT8)
│   │   │   ├── tokens.txt            # 建模单元字典
│   │   │   ├── punct_model.int8.onnx # (可选) CT-Transformer 标点模型
│   │   │   ├── speaker.onnx          # (可选) 3D-Speaker 声纹模型
│   │   │   ├── domain_3gram.bin      # (可选) 3-gram KenLM 语言模型
│   │   │   └── hotwords.txt          # 静态/默认动态热词
│   │   ├── java/com/example/asr/
│   │   │   ├── audio/
│   │   │   │   ├── AudioRecordManager.kt   # 16kHz PCM 采集与有界通道
│   │   │   │   ├── PcmFramePool.kt         # 固定容量帧对象池与句内声纹环形缓冲
│   │   │   │   └── WavFileReader.kt        # WAV 文件解析与 16kHz 单声道适配
│   │   │   ├── engine/
│   │   │   │   ├── AsrMetrics.kt           # 首字/端到端 P95 延迟与 RTF 埋点
│   │   │   │   ├── AsrModelCopier.kt       # 原子拷贝与 SHA-256 完整性校验
│   │   │   │   ├── DeviceProfile.kt        # 设备档位与端点切句预设
│   │   │   │   ├── HotwordNormalizer.kt    # 热词去重、权重钳位与词表校验
│   │   │   │   ├── PunctuationManager.kt   # CT-Transformer 标点恢复
│   │   │   │   ├── SherpaOnnxManager.kt    # sherpa-onnx 识别器生命周期与推理
│   │   │   │   └── SpeakerManager.kt       # 声纹门控、候选确认与受控更新
│   │   │   └── ui/
│   │   │       ├── MainActivity.kt         # 权限、参数面板、WAV 评测与指标展示
│   │   │       └── AsrViewModel.kt         # 三段式异步流水线与 session 隔离
│   │   └── res/layout/activity_main.xml
│   ├── src/test/java/com/example/asr/      # 核心逻辑 JVM 单元测试
│   └── build.gradle.kts
├── tools/
│   ├── check_hotwords.py             # 热词与 tokens.txt OOV 校验脚本
│   ├── prepare_kenlm_corpus.py       # KenLM 语料分词预处理脚本
│   └── eval_asr_metrics.py           # CER 与领域词召回率统计脚本
├── download_model.py                 # 声学模型下载脚本
├── download_extra_models.py          # 标点与声纹模型下载脚本
└── ASR_OPTIMIZATION_PLAN.md          # 分阶段优化方案与验收指标
```

---

## 3. 快速上手与模型准备

1. **下载基础声学模型**：
   ```bash
   python download_model.py
   ```
2. **下载标点与说话人声纹模型**：
   ```bash
   python download_extra_models.py
   ```
3. **Android Studio 编译运行**：
   - 使用 Android Studio 打开 `d:\PhoneASR`，执行 **Sync Project with Gradle Files**；
   - 可先运行 `app/src/test` 单元测试验证核心模块；
   - 连接 Android 8.0+ 真机点击 **Run 'app'**。

---

## 4. 评测与调优工具 (`tools/`)

### 4.1 校验热词与词表兼容性
```bash
python tools/check_hotwords.py
```
检查每条热词是否符合格式、权重是否在 `[0.5, 4.0]`，并标记 `tokens.txt` 中不存在的 OOV 字符（例如不含在词表中的阿拉伯数字）。

### 4.2 训练领域 3-gram 语言模型 (KenLM)
```bash
python tools/prepare_kenlm_corpus.py --input raw_domain.txt --output corpus.txt
lmplz -o 3 --prune 0 1 2 < corpus.txt > domain_3gram.arpa
build_binary domain_3gram.arpa app/src/main/assets/asr/domain_3gram.bin
```

### 4.3 计算测试集 CER 与领域词召回率
将固定录音集在手机端通过 **“WAV评测”** 按钮跑出的转写结果与参考文本整理为 `<参考文本>\t<识别文本>` 格式的 TSV 文件，执行：
```bash
python tools/eval_asr_metrics.py --pairs eval_pairs.tsv --terms app/src/main/assets/asr/hotwords.txt
```
