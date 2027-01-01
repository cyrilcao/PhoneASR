package com.example.asr.audio

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

class PcmFramePoolTest {

    @Test
    fun `pool enforces capacity and idempotent release`() {
        val pool = PcmFramePool(capacity = 2, frameSize = 4)
        assertEquals(2, pool.availableCount)

        val f1 = pool.tryAcquire()
        val f2 = pool.tryAcquire()
        assertNotNull(f1)
        assertNotNull(f2)
        assertEquals(0, pool.availableCount)
        assertEquals(2, pool.inFlightCount)

        // Exhausted
        assertNull(pool.tryAcquire())

        // Idempotent release
        pool.release(f1!!)
        pool.release(f1)
        assertEquals(1, pool.availableCount)
        assertEquals(1, pool.inFlightCount)

        pool.release(f2!!)
        assertEquals(2, pool.availableCount)
    }

    @Test
    fun `ring buffer bounds length and skips trailing silence`() {
        val ring = SentenceAudioRingBuffer(maxSamples = 6, speechRmsThreshold = 0.01f)

        // Voiced frame 1: [1, 2, 3, 4]
        ring.append(floatArrayOf(1f, 2f, 3f, 4f), 4, frameRms = 0.2f)
        // Trailing silence frame: should be skipped because storedSamples > 0
        ring.append(floatArrayOf(0f, 0f, 0f, 0f), 4, frameRms = 0.001f)
        assertEquals(4, ring.currentLength)

        // Voiced frame 2: [5, 6, 7, 8] -> wraps around capacity 6 -> [3, 4, 5, 6, 7, 8]
        ring.append(floatArrayOf(5f, 6f, 7f, 8f), 4, frameRms = 0.3f)
        assertEquals(6, ring.currentLength)

        val snap = ring.snapshot()
        assertEquals(listOf(3f, 4f, 5f, 6f, 7f, 8f), snap.toList())
    }
}
