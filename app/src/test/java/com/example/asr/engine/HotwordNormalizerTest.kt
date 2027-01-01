package com.example.asr.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class HotwordNormalizerTest {

    private val mockVocab = setOf(
        "F", "L", "Q", "N", "H", "E", "I", "C", "A", "S", "P", "2",
        "旁", "通", "销", "气", "源", "车"
    )

    @Test
    fun `normalizes case deduplicates and clamps weights`() {
        val raw = listOf(
            "# comment line",
            "",
            "fl : 3.0",
            "FL : 9.5",
            "qnh : 0.1",
            "旁通销 : 3.5",
            "  气  源   车  "
        )

        val res = HotwordNormalizer.normalize(raw, mockVocab)

        assertEquals(4, res.normalizedLines.size)
        assertEquals(1, res.deduplicatedCount)
        assertEquals(2, res.clampedCount)
        assertEquals("FL :4.00", res.normalizedLines[0])
        assertEquals("QNH :0.50", res.normalizedLines[1])
        assertEquals("旁通销 :3.50", res.normalizedLines[2])
        assertEquals("气 源 车", res.normalizedLines[3])
    }

    @Test
    fun `skips oov tokens while keeping valid ones`() {
        val raw = listOf(
            "P234 : 3.5",
            "EICAS : 3.5"
        )

        val res = HotwordNormalizer.normalize(raw, mockVocab)

        assertEquals(listOf("EICAS :3.50"), res.normalizedLines)
        assertEquals(1, res.skippedEntries.size)
        assertTrue(res.skippedEntries[0].contains("P234"))
    }
}
