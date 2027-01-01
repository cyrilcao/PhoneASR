package com.example.asr.engine

import android.util.Log
import com.k2fsa.sherpa.onnx.OnlineLMConfig
import com.k2fsa.sherpa.onnx.OnlineModelConfig
import com.k2fsa.sherpa.onnx.OnlineRecognizer
import com.k2fsa.sherpa.onnx.OnlineRecognizerConfig
import com.k2fsa.sherpa.onnx.OnlineStream
import com.k2fsa.sherpa.onnx.OnlineTransducerModelConfig
import java.io.File

class SherpaOnnxManager {
    companion object {
        private const val TAG = "SherpaOnnxManager"
        const val SAMPLE_RATE = 16000
    }

    private var recognizer: OnlineRecognizer? = null
    private var tokenVocab: Set<String> = emptySet()
    private var activeModelDir: String = ""

    /**
     * 初始化 Sherpa-onnx 离线识别引擎，支持线程数、LM scale 和端点预设配置。
     */
    fun initEngine(
        modelDirPath: String,
        strategy: EngineStrategy = EngineStrategy(
            deviceTier = DeviceTier.MID,
            asrThreads = 2,
            enablePunctuation = true,
            enableSpeakerId = true
        )
    ) {
        release()
        activeModelDir = modelDirPath
        Log.i(
            TAG,
            "Initializing Sherpa-onnx engine from $modelDirPath " +
                "(tier=${strategy.deviceTier.label}, threads=${strategy.asrThreads}, " +
                "preset=${strategy.endpointPreset.displayName}, lmScale=${strategy.lmScale})"
        )

        val tokensFile = File(modelDirPath, "tokens.txt")
        tokenVocab = HotwordNormalizer.loadVocabulary(tokensFile)

        val modelConfig = OnlineModelConfig().apply {
            transducer = OnlineTransducerModelConfig().apply {
                encoder = "$modelDirPath/encoder.int8.onnx"
                decoder = "$modelDirPath/decoder.onnx"
                joiner = "$modelDirPath/joiner.int8.onnx"
            }
            tokens = tokensFile.absolutePath
            numThreads = strategy.asrThreads.coerceIn(1, 4)
            debug = false
        }

        // 浅层语言模型 (3-gram KenLM 领域文件)
        val lmFile = File(modelDirPath, "domain_3gram.bin")
        val hasLm = strategy.useLm && lmFile.exists() && lmFile.length() > 0L
        val lmConfig = OnlineLMConfig().apply {
            if (hasLm) {
                model = lmFile.absolutePath
                scale = strategy.lmScale
                Log.i(TAG, "Loaded Shallow Fusion LM: ${lmFile.name}, scale=${strategy.lmScale}")
            } else {
                Log.i(TAG, "LM shallow fusion disabled (useLm=${strategy.useLm}, exists=${lmFile.exists()}).")
            }
        }

        // 对静态 hotwords.txt 进行规范化与 OOV 校验，生成安全可加载的副本
        val validatedHotwordsFile = if (strategy.useStaticHotwords) {
            prepareStaticHotwordsFile(modelDirPath)
        } else {
            null
        }

        val preset = strategy.endpointPreset
        val config = OnlineRecognizerConfig().apply {
            this.modelConfig = modelConfig
            if (hasLm) {
                this.lmConfig = lmConfig
            }
            this.decodingMethod = "modified_beam_search"
            this.maxActivePaths = 4

            // 阶段 2：按场景配置静音端点检测 (VAD)
            this.enableEndpoint = true
            this.rule1MinTrailingSilence = preset.rule1MinTrailingSilence
            this.rule2MinTrailingSilence = preset.rule2MinTrailingSilence
            this.rule3MinUtteranceLength = preset.rule3MinUtteranceLength

            if (validatedHotwordsFile != null) {
                this.hotwordsFile = validatedHotwordsFile.absolutePath
                this.hotwordsScore = strategy.defaultHotwordsScore
                Log.i(TAG, "Loaded validated static hotwords: ${validatedHotwordsFile.name}")
            }
        }

        recognizer = OnlineRecognizer(config)
        Log.i(TAG, "Sherpa-onnx OnlineRecognizer initialized successfully")
    }

    private fun prepareStaticHotwordsFile(modelDirPath: String): File? {
        val rawFile = File(modelDirPath, "hotwords.txt")
        if (!rawFile.exists() || rawFile.length() == 0L) return null

        return try {
            val rawLines = rawFile.readLines(Charsets.UTF_8)
            val result = HotwordNormalizer.normalize(rawLines, tokenVocab)
            Log.i(
                TAG,
                "Static hotwords check: valid=${result.normalizedLines.size}, " +
                    "skipped=${result.skippedEntries.size}, clamped=${result.clampedCount}, " +
                    "deduped=${result.deduplicatedCount}"
            )
            if (result.skippedEntries.isNotEmpty()) {
                Log.w(TAG, "Static hotwords OOV skipped: ${result.skippedEntries.joinToString("; ")}")
            }
            if (result.normalizedLines.isEmpty()) return null

            val normalizedFile = File(modelDirPath, "hotwords_validated.txt")
            normalizedFile.writeText(result.normalizedLines.joinToString("\n"), Charsets.UTF_8)
            normalizedFile
        } catch (e: Exception) {
            Log.w(TAG, "Failed to normalize static hotwords.txt: ${e.message}")
            null
        }
    }

    /**
     * 运行时创建带有规范化动态热词的流 (模式 1: 运行时 Trie 偏置注入)
     * @return Pair(OnlineStream?, HotwordNormalizationResult)
     */
    fun createStreamWithCustomHotwords(rawHotwordsList: List<String>): Pair<OnlineStream?, HotwordNormalizationResult> {
        val normResult = HotwordNormalizer.normalize(rawHotwordsList, tokenVocab)
        val rec = recognizer ?: return null to normResult

        Log.i(
            TAG,
            "Dynamic hotwords check: valid=${normResult.normalizedLines.size}, " +
                "skipped=${normResult.skippedEntries.size}, clamped=${normResult.clampedCount}, " +
                "deduped=${normResult.deduplicatedCount}"
        )
        if (normResult.skippedEntries.isNotEmpty()) {
            Log.w(TAG, "Dynamic hotwords OOV skipped: ${normResult.skippedEntries.joinToString("; ")}")
        }

        val stream = if (normResult.normalizedLines.isNotEmpty()) {
            val hotwordsString = normResult.normalizedLines.joinToString("\n")
            rec.createStream(hotwordsString)
        } else {
            rec.createStream()
        }
        return stream to normResult
    }

    /**
     * 输入 PCM 音频切片并执行推理（仅可由唯一消费协程顺序调用）
     */
    fun acceptWaveform(stream: OnlineStream, samples: FloatArray) {
        val rec = recognizer ?: return
        stream.acceptWaveform(samples, SAMPLE_RATE)
        while (rec.isReady(stream)) {
            rec.decode(stream)
        }
    }

    fun getResult(stream: OnlineStream): String {
        return recognizer?.getResult(stream)?.text ?: ""
    }

    fun isEndpoint(stream: OnlineStream): Boolean {
        return recognizer?.isEndpoint(stream) == true
    }

    fun resetStream(stream: OnlineStream) {
        recognizer?.reset(stream)
    }

    fun release() {
        try {
            recognizer?.release()
        } catch (e: Exception) {
            Log.w(TAG, "Error releasing recognizer: ${e.message}")
        } finally {
            recognizer = null
        }
    }
}
