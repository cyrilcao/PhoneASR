package com.example.asr.audio

import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.min
import kotlin.math.sqrt

/**
 * 可复用的单帧 PCM 数据容器。
 * 消费者必须在处理完成后调用 [PcmFramePool.release] 归还，严禁在归还后继续读取 [samples]。
 */
class PcmFrame(val samples: FloatArray) {
    var length: Int = 0
    var captureTimeNs: Long = 0L
    var enqueueTimeNs: Long = 0L
    var sequenceId: Long = 0L
    var rms: Float = 0f

    internal val inUse = AtomicBoolean(false)
}

/**
 * 固定容量 PCM 帧对象池，避免每 100ms 频繁创建 FloatArray 引发 GC 抖动。
 */
class PcmFramePool(
    val capacity: Int = 64,
    val frameSize: Int = 1600
) {
    private val pool = ArrayBlockingQueue<PcmFrame>(capacity)

    init {
        repeat(capacity) {
            pool.offer(PcmFrame(FloatArray(frameSize)))
        }
    }

    val availableCount: Int
        get() = pool.size

    val inFlightCount: Int
        get() = capacity - pool.size

    /**
     * 非阻塞获取一个空闲帧；若池已耗尽说明下游积压，返回 null。
     */
    fun tryAcquire(): PcmFrame? {
        val frame = pool.poll() ?: return null
        frame.inUse.set(true)
        return frame
    }

    /**
     * 幂等归还帧到对象池，仅由消费者确认处理完成后调用。
     */
    fun release(frame: PcmFrame) {
        if (frame.inUse.compareAndSet(true, false)) {
            frame.length = 0
            frame.captureTimeNs = 0L
            frame.enqueueTimeNs = 0L
            frame.sequenceId = 0L
            frame.rms = 0f
            pool.offer(frame)
        }
    }
}

/**
 * 句内定长环形音频缓冲区，专门为句末声纹识别保留有效语音片段。
 * - 自动过滤尾随静音帧，避免端点等待期（1.2~2.4s 静音）挤占有效声纹长度；
 * - 固定上限 [maxSamples]（默认 4 秒 = 64000 采样点），避免长句内存膨胀和 ERes2Net 耗时飙升。
 */
class SentenceAudioRingBuffer(
    val maxSamples: Int = 16000 * 4,
    private val speechRmsThreshold: Float = 0.005f
) {
    private val buffer = FloatArray(maxSamples)
    private var writePos = 0
    private var storedSamples = 0
    private var voicedSamplesCount = 0
    private var energySumSq = 0.0
    private var totalSamplesObserved = 0L

    val currentLength: Int
        get() = storedSamples

    val observedSamples: Long
        get() = totalSamplesObserved

    fun append(samples: FloatArray, length: Int, frameRms: Float) {
        if (length <= 0) return
        totalSamplesObserved += length

        // 已有一定语音且当前帧接近静音时，跳过写入，避免末尾 1.2~2.4s 静音稀释声纹窗口
        if (storedSamples > 0 && frameRms < speechRmsThreshold) {
            return
        }

        if (frameRms >= speechRmsThreshold) {
            voicedSamplesCount += length
        }

        for (i in 0 until length) {
            val v = samples[i]
            energySumSq += (v * v).toDouble()
            buffer[writePos] = v
            writePos = (writePos + 1) % maxSamples
            if (storedSamples < maxSamples) {
                storedSamples++
            }
        }
    }

    /**
     * 计算缓存音频的平均 RMS 音量及有效人声占比，供声纹质量门控使用。
     */
    fun computeQuality(): AudioQualityStats {
        if (storedSamples == 0) {
            return AudioQualityStats(sampleCount = 0, rms = 0f, activeRatio = 0f)
        }
        val rms = sqrt(energySumSq / maxOf(1, storedSamples)).toFloat()
        val activeRatio = min(1f, voicedSamplesCount.toFloat() / storedSamples.toFloat())
        return AudioQualityStats(
            sampleCount = storedSamples,
            rms = rms,
            activeRatio = activeRatio
        )
    }

    /**
     * 按时间顺序导出当前缓存的语音采样。仅在句末达到最短时长要求时调用一次。
     */
    fun snapshot(): FloatArray {
        if (storedSamples == 0) return FloatArray(0)
        val out = FloatArray(storedSamples)
        if (storedSamples < maxSamples) {
            System.arraycopy(buffer, 0, out, 0, storedSamples)
        } else {
            val firstPart = maxSamples - writePos
            System.arraycopy(buffer, writePos, out, 0, firstPart)
            if (writePos > 0) {
                System.arraycopy(buffer, 0, out, firstPart, writePos)
            }
        }
        return out
    }

    fun clear() {
        writePos = 0
        storedSamples = 0
        voicedSamplesCount = 0
        energySumSq = 0.0
        totalSamplesObserved = 0L
    }
}

data class AudioQualityStats(
    val sampleCount: Int,
    val rms: Float,
    val activeRatio: Float
)
