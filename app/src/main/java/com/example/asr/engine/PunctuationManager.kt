package com.example.asr.engine

import android.util.Log
import com.k2fsa.sherpa.onnx.OfflinePunctuation
import com.k2fsa.sherpa.onnx.OfflinePunctuationConfig
import com.k2fsa.sherpa.onnx.OfflinePunctuationModelConfig
import java.io.File

/**
 * 离线标点符号恢复管理器（线程安全包装）。
 * 基于 CT-Transformer INT8 模型，为 ASR 纯汉字无标点流添加逗号、句号、问号等。
 */
class PunctuationManager {
    companion object {
        private const val TAG = "PunctuationManager"
    }

    private val lock = Any()
    private var punctuation: OfflinePunctuation? = null

    val isAvailable: Boolean
        get() = synchronized(lock) { punctuation != null }

    fun initEngine(modelDirPath: String, numThreads: Int = 1) {
        synchronized(lock) {
            releaseInternal()
            val punctFile = File(modelDirPath, "punct_model.int8.onnx")
            if (!punctFile.exists() || punctFile.length() == 0L) {
                Log.i(TAG, "punct_model.int8.onnx not found, punctuation restoration disabled.")
                return
            }

            try {
                val modelConfig = OfflinePunctuationModelConfig().apply {
                    ctTransformer = punctFile.absolutePath
                    this.numThreads = numThreads.coerceIn(1, 2)
                    debug = false
                }
                val config = OfflinePunctuationConfig().apply {
                    model = modelConfig
                }
                punctuation = OfflinePunctuation(config)
                Log.i(TAG, "OfflinePunctuation initialized from ${punctFile.name}")
            } catch (e: Exception) {
                Log.e(TAG, "Failed to initialize OfflinePunctuation: ${e.message}", e)
                punctuation = null
            }
        }
    }

    fun addPunctuation(text: String): String {
        synchronized(lock) {
            val punct = punctuation ?: return text
            val trimmed = text.trim()
            if (trimmed.isEmpty()) return ""
            return try {
                punct.addPunctuation(trimmed)
            } catch (e: Exception) {
                Log.w(TAG, "Error adding punctuation: ${e.message}")
                text
            }
        }
    }

    fun release() {
        synchronized(lock) {
            releaseInternal()
        }
    }

    private fun releaseInternal() {
        try {
            punctuation?.release()
        } catch (e: Exception) {
            Log.w(TAG, "Error releasing OfflinePunctuation: ${e.message}")
        } finally {
            punctuation = null
        }
    }
}
