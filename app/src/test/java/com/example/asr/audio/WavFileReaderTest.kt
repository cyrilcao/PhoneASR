package com.example.asr.audio

import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

class WavFileReaderTest {

    @Test
    fun `parses 16k mono pcm16 wav with extra metadata chunk`() {
        val samples = shortArrayOf(16384, -16384, 8192, -8192)
        val wavBytes = buildWavWithExtraChunk(samples, sampleRate = 16000, channels = 1)

        val parsed = WavFileReader.read(ByteArrayInputStream(wavBytes))

        assertEquals(16000, parsed.originalSampleRate)
        assertEquals(1, parsed.originalChannels)
        assertEquals(4, parsed.samples16kMono.size)
        assertEquals(0.5f, parsed.samples16kMono[0], 0.001f)
        assertEquals(-0.5f, parsed.samples16kMono[1], 0.001f)
    }

    @Test
    fun `resamples 8k stereo wav to 16k mono`() {
        // 2 stereo frames at 8kHz -> ~4 mono samples at 16kHz
        val samples = shortArrayOf(
            16384, 0,     // frame 0: avg = 8192 -> 0.25
            0, 16384      // frame 1: avg = 8192 -> 0.25
        )
        val wavBytes = buildWavWithExtraChunk(samples, sampleRate = 8000, channels = 2)

        val parsed = WavFileReader.read(ByteArrayInputStream(wavBytes))

        assertEquals(8000, parsed.originalSampleRate)
        assertEquals(2, parsed.originalChannels)
        assertEquals(4, parsed.samples16kMono.size)
        assertEquals(0.25f, parsed.samples16kMono[0], 0.001f)
    }

    private fun buildWavWithExtraChunk(samples: ShortArray, sampleRate: Int, channels: Int): ByteArray {
        val dataBytes = samples.size * 2
        val junkData = byteArrayOf(1, 2, 3, 4)
        val totalChunkSize = 4 + (8 + 16) + (8 + junkData.size) + (8 + dataBytes)

        val out = ByteArrayOutputStream()
        val buf = ByteBuffer.allocate(8 + totalChunkSize).order(ByteOrder.LITTLE_ENDIAN)
        buf.put("RIFF".toByteArray())
        buf.putInt(totalChunkSize)
        buf.put("WAVE".toByteArray())

        // fmt chunk
        buf.put("fmt ".toByteArray())
        buf.putInt(16)
        buf.putShort(1) // PCM
        buf.putShort(channels.toShort())
        buf.putInt(sampleRate)
        buf.putInt(sampleRate * channels * 2)
        buf.putShort((channels * 2).toShort())
        buf.putShort(16)

        // extra JUNK chunk to ensure chunk scanner skips non-data chunks
        buf.put("JUNK".toByteArray())
        buf.putInt(junkData.size)
        buf.put(junkData)

        // data chunk
        buf.put("data".toByteArray())
        buf.putInt(dataBytes)
        for (s in samples) {
            buf.putShort(s)
        }

        out.write(buf.array())
        return out.toByteArray()
    }
}
