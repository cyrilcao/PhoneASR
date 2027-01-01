package com.example.asr.engine

import android.util.Log
import java.io.File

data class HotwordNormalizationResult(
    val normalizedLines: List<String>,
    val skippedEntries: List<String>,
    val clampedCount: Int,
    val deduplicatedCount: Int
)

/**
 * 阶段 3：动态热词去重、规范化、权重钳位与词表校验器。
 * 避免高权重过度替换普通词，并在阶段 0 及时暴露无法映射到 tokens.txt 的词条（如部分英文数字缩写）。
 */
object HotwordNormalizer {
    private const val TAG = "HotwordNormalizer"
    const val MIN_WEIGHT = 0.5f
    const val MAX_WEIGHT = 4.0f

    fun loadVocabulary(tokensFile: File): Set<String> {
        if (!tokensFile.exists()) return emptySet()
        val vocab = HashSet<String>(8192)
        try {
            tokensFile.forEachLine(Charsets.UTF_8) { line ->
                val idx = line.lastIndexOf(' ')
                if (idx > 0) {
                    vocab.add(line.substring(0, idx))
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to read tokens.txt for hotword validation: ${e.message}")
        }
        Log.i(TAG, "Loaded ${vocab.size} tokens from ${tokensFile.name}")
        return vocab
    }

    /**
     * 对多行热词文本进行解析、规范化、去重与词表校验。
     * 输出符合 sherpa-onnx `EncodeHotwords` 期望的格式：`<phrase> :<weight>`（或无权重 `<phrase>`）。
     */
    fun normalize(rawLines: List<String>, vocab: Set<String>): HotwordNormalizationResult {
        // 使用 LinkedHashMap 保持插入顺序，同时按规范化词条去重（保留最高权重）
        val dedupMap = LinkedHashMap<String, Float?>()
        val skipped = ArrayList<String>()
        var clampedCount = 0
        var deduplicatedCount = 0

        for (raw in rawLines) {
            val trimmed = raw.trim()
            if (trimmed.isEmpty() || trimmed.startsWith("#")) continue

            val (rawPhrase, parsedWeight) = splitPhraseAndWeight(trimmed)
            val normalizedPhrase = normalizePhrase(rawPhrase)
            if (normalizedPhrase.isEmpty()) continue

            // 若词表已加载，逐字符核验是否全部存在于 tokens.txt 中
            if (vocab.isNotEmpty()) {
                val missingTokens = findMissingTokens(normalizedPhrase, vocab)
                if (missingTokens.isNotEmpty()) {
                    val reason = "$rawPhrase (缺失token: ${missingTokens.joinToString(",")})"
                    skipped.add(reason)
                    Log.w(TAG, "Skipped OOV hotword: $reason")
                    continue
                }
            }

            val clampedWeight = parsedWeight?.let { w ->
                val c = w.coerceIn(MIN_WEIGHT, MAX_WEIGHT)
                if (c != w) clampedCount++
                c
            }

            if (dedupMap.containsKey(normalizedPhrase)) {
                deduplicatedCount++
                val prev = dedupMap[normalizedPhrase]
                if (prev == null || (clampedWeight != null && clampedWeight > prev)) {
                    dedupMap[normalizedPhrase] = clampedWeight
                }
            } else {
                dedupMap[normalizedPhrase] = clampedWeight
            }
        }

        val normalizedLines = dedupMap.map { (phrase, weight) ->
            if (weight != null) {
                "$phrase :${"%.2f".format(java.util.Locale.US, weight)}"
            } else {
                phrase
            }
        }

        return HotwordNormalizationResult(
            normalizedLines = normalizedLines,
            skippedEntries = skipped,
            clampedCount = clampedCount,
            deduplicatedCount = deduplicatedCount
        )
    }

    private fun splitPhraseAndWeight(line: String): Pair<String, Float?> {
        val colonIdx = line.lastIndexOf(':')
        if (colonIdx <= 0) return line to null

        val right = line.substring(colonIdx + 1).trim()
        val weight = right.toFloatOrNull()
        return if (weight != null && weight.isFinite()) {
            line.substring(0, colonIdx).trim() to weight
        } else {
            line to null
        }
    }

    /**
     * 规范化词条：合并多余空白，并将英文字母统一为大写以匹配 bilingual-zh-en 模型词表。
     */
    internal fun normalizePhrase(rawPhrase: String): String {
        val sb = StringBuilder(rawPhrase.length)
        var lastWasSpace = false
        for (ch in rawPhrase.trim()) {
            if (ch.isWhitespace()) {
                if (!lastWasSpace && sb.isNotEmpty()) {
                    sb.append(' ')
                    lastWasSpace = true
                }
            } else {
                sb.append(if (ch in 'a'..'z') ch.uppercaseChar() else ch)
                lastWasSpace = false
            }
        }
        return sb.toString().trim()
    }

    private fun findMissingTokens(phrase: String, vocab: Set<String>): List<String> {
        val missing = LinkedHashSet<String>()
        for (ch in phrase) {
            if (ch.isWhitespace()) continue
            val s = ch.toString()
            if (!vocab.contains(s)) {
                missing.add(s)
            }
        }
        return missing.toList()
    }
}
