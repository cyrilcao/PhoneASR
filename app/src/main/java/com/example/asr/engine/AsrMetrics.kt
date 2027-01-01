package com.example.asr.engine

import android.util.Log
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

data class MetricsSnapshot(
    val firstTokenLatencyMs: Long? = null,
    val lastE2eLatencyMs: Long = 0L,
    val p95E2eLatencyMs: Long = 0L,
    val lastRtf: Float = 0f,
    val queueDepth: Int = 0,
    val droppedFrames: Long = 0L,
    val lastPostProcessMs: Long = 0L,
    val utterancesCommitted: Long = 0L
)

/**
 * 阶段 0 埋点与运行时可观测性指标收集器。
 * 记录音频采集 -> 入队 -> ASR 解码 -> UI 显示延迟、RTF、队列深度和丢帧统计。
 */
class AsrMetrics {
    companion object {
        private const val TAG = "AsrMetrics"
        private const val WINDOW_SIZE = 100
        private const val LOG_INTERVAL_FRAMES = 50L
    }

    private val lock = Any()
    private val e2eWindow = LongArray(WINDOW_SIZE)
    private var windowPos = 0
    private var windowCount = 0

    private var sessionStartNs = 0L
    private var firstAudioCaptureNs = 0L
    private var firstTokenLatencyMs: Long? = null
    private var lastE2eLatencyMs = 0L
    private var lastRtf = 0f
    private var lastPostProcessMs = 0L

    private val framesProcessed = AtomicLong(0L)
    private val droppedFrames = AtomicLong(0L)
    private val currentQueueDepth = AtomicInteger(0)
    private val utterancesCommitted = AtomicLong(0L)

    fun resetSession() {
        synchronized(lock) {
            e2eWindow.fill(0L)
            windowPos = 0
            windowCount = 0
            sessionStartNs = System.nanoTime()
            firstAudioCaptureNs = 0L
            firstTokenLatencyMs = null
            lastE2eLatencyMs = 0L
            lastRtf = 0f
            lastPostProcessMs = 0L
        }
        framesProcessed.set(0L)
        droppedFrames.set(0L)
        currentQueueDepth.set(0)
        utterancesCommitted.set(0L)
    }

    fun onFrameCaptured(captureTimeNs: Long) {
        synchronized(lock) {
            if (firstAudioCaptureNs == 0L) {
                firstAudioCaptureNs = captureTimeNs
            }
        }
    }

    fun updateQueueDepth(depth: Int) {
        currentQueueDepth.set(depth)
    }

    fun onFrameDropped(totalQueueCapacity: Int) {
        val dropped = droppedFrames.incrementAndGet()
        if (dropped == 1L || dropped % 10L == 0L) {
            Log.w(TAG, "PCM queue overflow: dropped=$dropped capacity=$totalQueueCapacity")
        }
    }

    fun onFrameDecoded(
        captureTimeNs: Long,
        decodeStartNs: Long,
        decodeEndNs: Long,
        sampleCount: Int,
        sampleRate: Int,
        hasNonEmptyText: Boolean,
        queueDepth: Int
    ) {
        currentQueueDepth.set(queueDepth)
        val audioDurationMs = (sampleCount * 1000.0) / sampleRate
        val decodeMs = (decodeEndNs - decodeStartNs) / 1_000_000.0
        val rtf = if (audioDurationMs > 0) (decodeMs / audioDurationMs).toFloat() else 0f
        val e2eMs = maxOf(0L, (decodeEndNs - captureTimeNs) / 1_000_000L)

        synchronized(lock) {
            lastE2eLatencyMs = e2eMs
            lastRtf = rtf
            e2eWindow[windowPos] = e2eMs
            windowPos = (windowPos + 1) % WINDOW_SIZE
            if (windowCount < WINDOW_SIZE) {
                windowCount++
            }
            if (hasNonEmptyText && firstTokenLatencyMs == null && firstAudioCaptureNs > 0L) {
                firstTokenLatencyMs = maxOf(0L, (decodeEndNs - firstAudioCaptureNs) / 1_000_000L)
                Log.i(TAG, "First-token latency: ${firstTokenLatencyMs}ms")
            }
        }

        val count = framesProcessed.incrementAndGet()
        if (count % LOG_INTERVAL_FRAMES == 0L) {
            val snap = snapshot()
            Log.i(
                TAG,
                "frames=$count queue=${snap.queueDepth} dropped=${snap.droppedFrames} " +
                    "e2eLast=${snap.lastE2eLatencyMs}ms e2eP95=${snap.p95E2eLatencyMs}ms " +
                    "rtf=${"%.3f".format(snap.lastRtf)}"
            )
        }
    }

    fun onPostProcessFinished(durationMs: Long) {
        synchronized(lock) {
            lastPostProcessMs = durationMs
        }
        utterancesCommitted.incrementAndGet()
    }

    fun snapshot(): MetricsSnapshot {
        synchronized(lock) {
            val p95 = if (windowCount == 0) {
                0L
            } else {
                val copy = e2eWindow.copyOf(windowCount)
                copy.sort()
                val idx = minOf(windowCount - 1, ((windowCount - 1) * 0.95).toInt())
                copy[idx]
            }
            return MetricsSnapshot(
                firstTokenLatencyMs = firstTokenLatencyMs,
                lastE2eLatencyMs = lastE2eLatencyMs,
                p95E2eLatencyMs = p95,
                lastRtf = lastRtf,
                queueDepth = currentQueueDepth.get(),
                droppedFrames = droppedFrames.get(),
                lastPostProcessMs = lastPostProcessMs,
                utterancesCommitted = utterancesCommitted.get()
            )
        }
    }
}
