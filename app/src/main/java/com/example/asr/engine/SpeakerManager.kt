package com.example.asr.engine

import android.util.Log
import com.example.asr.audio.AudioQualityStats
import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractor
import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractorConfig
import com.k2fsa.sherpa.onnx.SpeakerEmbeddingManager
import java.io.File
import kotlin.math.sqrt

data class SpeakerIdentifyResult(
    val label: String,
    val isConfirmedSpeaker: Boolean,
    val reason: String
)

/**
 * 阶段 4 升级版：说话人识别与声纹特征管理器
 * - 长度门控：下限 >= 1.0s，上限 <= 4.0s
 * - 质量门控：过滤低音量 (RMS) 与低有效语音占比片段
 * - 候选确认：新声音先进入候选状态，连续确认 2 段后才正式建档为"说话人 N"
 * - 受控更新：限制每人最多保留 6 条高质量特征样本，禁止无条件追加
 */
class SpeakerManager {
    companion object {
        private const val TAG = "SpeakerManager"
        const val SAMPLE_RATE = 16000

        const val MIN_DURATION_SAMPLES = SAMPLE_RATE * 1          // 下限: 1.0 秒
        const val MAX_DURATION_SAMPLES = SAMPLE_RATE * 4          // 上限: 4.0 秒
        const val ENROLL_MIN_SAMPLES = (SAMPLE_RATE * 1.5f).toInt() // 增量学习至少 1.5 秒

        const val MIN_RMS_THRESHOLD = 0.010f
        const val HIGH_QUALITY_RMS = 0.018f
        const val MIN_ACTIVE_RATIO = 0.40f

        const val SIMILARITY_THRESHOLD = 0.55f
        const val CANDIDATE_MATCH_THRESHOLD = 0.55f
        const val REQUIRED_CONFIRM_HITS = 2
        const val MAX_CANDIDATES = 4
        const val MAX_SAMPLES_PER_SPEAKER = 6
    }

    private class CandidateProfile(
        val id: Int,
        val embeddings: MutableList<FloatArray>,
        var hits: Int = 1
    )

    private val lock = Any()
    private var extractor: SpeakerEmbeddingExtractor? = null
    private var manager: SpeakerEmbeddingManager? = null

    private var autoSpeakerCount = 0
    private var candidateSeq = 0
    private val candidates = ArrayList<CandidateProfile>()
    private val speakerSampleCounts = HashMap<String, Int>()

    val isAvailable: Boolean
        get() = synchronized(lock) { extractor != null && manager != null }

    fun initEngine(modelDirPath: String, numThreads: Int = 1) {
        synchronized(lock) {
            releaseInternal()
            val modelFile = File(modelDirPath, "speaker.onnx")
            if (!modelFile.exists() || modelFile.length() == 0L) {
                Log.i(TAG, "speaker.onnx not found, speaker identification disabled.")
                return
            }

            try {
                val config = SpeakerEmbeddingExtractorConfig().apply {
                    model = modelFile.absolutePath
                    this.numThreads = numThreads.coerceIn(1, 2)
                    debug = false
                    provider = "cpu"
                }
                val ext = SpeakerEmbeddingExtractor(config)
                val dim = ext.dim
                extractor = ext
                manager = SpeakerEmbeddingManager(dim)
                autoSpeakerCount = 0
                candidateSeq = 0
                candidates.clear()
                speakerSampleCounts.clear()
                Log.i(TAG, "SpeakerManager initialized (dim=$dim)")
            } catch (e: Exception) {
                Log.e(TAG, "Failed to initialize SpeakerManager: ${e.message}", e)
                releaseInternal()
            }
        }
    }

    /**
     * 针对单句有效音频识别说话人身份（线程安全，应在串行后处理协程调用）。
     */
    fun identifySpeaker(
        samples: FloatArray,
        quality: AudioQualityStats
    ): SpeakerIdentifyResult {
        synchronized(lock) {
            val ext = extractor ?: return SpeakerIdentifyResult("", false, "disabled")
            val mgr = manager ?: return SpeakerIdentifyResult("", false, "disabled")

            // 1. 长度下限检查（< 1.0s 不做声纹判断）
            if (samples.size < MIN_DURATION_SAMPLES) {
                Log.d(TAG, "Speaker skip: audio too short (${samples.size} samples < $MIN_DURATION_SAMPLES)")
                return SpeakerIdentifyResult("发言人", false, "too_short")
            }

            // 2. 长度上限防御性截断（<= 4.0s）
            val boundedSamples = if (samples.size > MAX_DURATION_SAMPLES) {
                samples.copyOfRange(0, MAX_DURATION_SAMPLES)
            } else {
                samples
            }

            // 3. 音量与有效语音门控
            val isGoodQuality = quality.rms >= MIN_RMS_THRESHOLD && quality.activeRatio >= MIN_ACTIVE_RATIO
            if (!isGoodQuality && autoSpeakerCount == 0) {
                Log.d(TAG, "Speaker skip: low quality (rms=${quality.rms}, active=${quality.activeRatio})")
                return SpeakerIdentifyResult("发言人", false, "low_quality")
            }

            return try {
                val embedding = computeEmbedding(ext, boundedSamples)
                if (embedding.isEmpty()) {
                    return SpeakerIdentifyResult("发言人", false, "empty_embedding")
                }

                // 4. 先在正式说话人库检索
                val matchedName = mgr.search(embedding, SIMILARITY_THRESHOLD)
                if (!matchedName.isNullOrEmpty()) {
                    // 仅在高质量且未达样本上限时增量补充样本，避免无条件追加污染声纹
                    val currentCount = speakerSampleCounts[matchedName] ?: 0
                    if (isGoodQuality &&
                        quality.rms >= HIGH_QUALITY_RMS &&
                        boundedSamples.size >= ENROLL_MIN_SAMPLES &&
                        currentCount < MAX_SAMPLES_PER_SPEAKER
                    ) {
                        mgr.add(matchedName, embedding)
                        speakerSampleCounts[matchedName] = currentCount + 1
                        Log.d(TAG, "Updated profile '$matchedName' samples=${currentCount + 1}/$MAX_SAMPLES_PER_SPEAKER")
                    }
                    return SpeakerIdentifyResult(matchedName, true, "matched")
                }

                // 5. 低质量片段不允许触发新候选或新注册
                if (!isGoodQuality) {
                    Log.d(TAG, "Unmatched low-quality segment ignored for enrollment (rms=${quality.rms})")
                    return SpeakerIdentifyResult("发言人", false, "low_quality_unmatched")
                }

                // 6. 候选确认机制：与已有候选池比对
                var bestCandidate: CandidateProfile? = null
                var bestSim = -1f
                for (cand in candidates) {
                    val sim = maxSimilarity(cand.embeddings, embedding)
                    if (sim >= CANDIDATE_MATCH_THRESHOLD && sim > bestSim) {
                        bestSim = sim
                        bestCandidate = cand
                    }
                }

                if (bestCandidate != null) {
                    bestCandidate.hits++
                    bestCandidate.embeddings.add(embedding)
                    if (bestCandidate.hits >= REQUIRED_CONFIRM_HITS) {
                        // 连续确认达到阈值，正式晋升为说话人 N
                        candidates.remove(bestCandidate)
                        autoSpeakerCount++
                        val officialName = "说话人 $autoSpeakerCount"
                        var added = 0
                        for (emb in bestCandidate.embeddings) {
                            if (added < MAX_SAMPLES_PER_SPEAKER) {
                                mgr.add(officialName, emb)
                                added++
                            }
                        }
                        speakerSampleCounts[officialName] = added
                        Log.i(TAG, "Promoted candidate #${bestCandidate.id} -> '$officialName' (hits=${bestCandidate.hits}, sim=${"%.3f".format(bestSim)})")
                        return SpeakerIdentifyResult(officialName, true, "promoted")
                    }
                    return SpeakerIdentifyResult("待确认发言人", false, "candidate_hit_${bestCandidate.hits}")
                } else {
                    // 进入候选池等待二次确认
                    if (candidates.size >= MAX_CANDIDATES) {
                        candidates.removeAt(0)
                    }
                    candidateSeq++
                    candidates.add(CandidateProfile(id = candidateSeq, embeddings = mutableListOf(embedding)))
                    Log.d(TAG, "New speaker entered candidate pool (id=$candidateSeq)")
                    return SpeakerIdentifyResult("待确认发言人", false, "candidate_new")
                }
            } catch (e: Exception) {
                Log.w(TAG, "Error during speaker identification: ${e.message}")
                SpeakerIdentifyResult("发言人", false, "error")
            }
        }
    }

    /**
     * 手动注册已知说话人（直接绕过候选池，适用于提前声纹建档）。
     */
    fun registerSpeaker(name: String, samples: FloatArray): Boolean {
        synchronized(lock) {
            val ext = extractor ?: return false
            val mgr = manager ?: return false
            if (samples.size < MIN_DURATION_SAMPLES) return false
            val bounded = if (samples.size > MAX_DURATION_SAMPLES) {
                samples.copyOfRange(0, MAX_DURATION_SAMPLES)
            } else {
                samples
            }
            return try {
                val embedding = computeEmbedding(ext, bounded)
                if (embedding.isEmpty()) return false
                mgr.add(name, embedding)
                speakerSampleCounts[name] = (speakerSampleCounts[name] ?: 0) + 1
                Log.i(TAG, "Manually enrolled speaker: $name")
                true
            } catch (e: Exception) {
                Log.e(TAG, "Failed to register speaker $name: ${e.message}")
                false
            }
        }
    }

    fun resetSpeakers() {
        synchronized(lock) {
            val dim = extractor?.dim ?: 512
            try {
                manager?.release()
            } catch (e: Exception) {
                Log.w(TAG, "Error releasing old manager: ${e.message}")
            }
            manager = if (extractor != null) SpeakerEmbeddingManager(dim) else null
            autoSpeakerCount = 0
            candidateSeq = 0
            candidates.clear()
            speakerSampleCounts.clear()
            Log.i(TAG, "All speaker profiles and candidate pool reset.")
        }
    }

    fun release() {
        synchronized(lock) {
            releaseInternal()
        }
    }

    private fun releaseInternal() {
        candidates.clear()
        speakerSampleCounts.clear()
        autoSpeakerCount = 0
        candidateSeq = 0

        try {
            manager?.release()
        } catch (e: Exception) {
            Log.w(TAG, "Error releasing manager: ${e.message}")
        } finally {
            manager = null
        }

        try {
            extractor?.release()
        } catch (e: Exception) {
            Log.w(TAG, "Error releasing extractor: ${e.message}")
        } finally {
            extractor = null
        }
    }

    private fun computeEmbedding(ext: SpeakerEmbeddingExtractor, samples: FloatArray): FloatArray {
        val stream = ext.createStream()
        return try {
            stream.acceptWaveform(samples, SAMPLE_RATE)
            stream.inputFinished()
            if (ext.isReady(stream)) {
                ext.compute(stream)
            } else {
                FloatArray(0)
            }
        } finally {
            try {
                stream.release()
            } catch (_: Exception) {
            }
        }
    }

    private fun maxSimilarity(list: List<FloatArray>, target: FloatArray): Float {
        var best = -1f
        for (item in list) {
            val sim = cosineSimilarity(item, target)
            if (sim > best) best = sim
        }
        return best
    }

    internal fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        if (a.size != b.size || a.isEmpty()) return 0f
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        for (i in a.indices) {
            val va = a[i].toDouble()
            val vb = b[i].toDouble()
            dot += va * vb
            normA += va * va
            normB += vb * vb
        }
        val denom = sqrt(normA) * sqrt(normB)
        return if (denom > 1e-12) (dot / denom).toFloat() else 0f
    }
}
