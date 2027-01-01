package com.example.asr.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class AsrMetricsTest {

    @Test
    fun `tracks first token latency p95 and resets cleanly`() {
        val metrics = AsrMetrics()
        metrics.resetSession()

        val t0 = 1_000_000_000L
        metrics.onFrameCaptured(t0)

        // First empty frame
        metrics.onFrameDecoded(
            captureTimeNs = t0,
            decodeStartNs = t0 + 10_000_000L,
            decodeEndNs = t0 + 25_000_000L,
            sampleCount = 1600,
            sampleRate = 16000,
            hasNonEmptyText = false,
            queueDepth = 1
        )
        assertNull(metrics.snapshot().firstTokenLatencyMs)

        // Second frame produces text at +120ms
        metrics.onFrameDecoded(
            captureTimeNs = t0 + 100_000_000L,
            decodeStartNs = t0 + 105_000_000L,
            decodeEndNs = t0 + 120_000_000L,
            sampleCount = 1600,
            sampleRate = 16000,
            hasNonEmptyText = true,
            queueDepth = 0
        )

        val snap = metrics.snapshot()
        assertEquals(120L, snap.firstTokenLatencyMs)
        assertEquals(20L, snap.lastE2eLatencyMs)
        assertEquals(25L, snap.p95E2eLatencyMs)
        assertEquals(0.15f, snap.lastRtf, 0.01f)

        metrics.onFrameDropped(64)
        assertEquals(1L, metrics.snapshot().droppedFrames)

        metrics.resetSession()
        assertNull(metrics.snapshot().firstTokenLatencyMs)
        assertEquals(0L, metrics.snapshot().droppedFrames)
    }
}
