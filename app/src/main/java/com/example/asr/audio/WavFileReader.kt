package com.example.asr.audio

import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

data class WavAudioData(
    val samples16kMono: FloatArray,
    val originalSampleRate: Int,
    val originalChannels: Int,
    val durationSec: Float
)

/**
 * 阶段 0 / 2 / 3 固定录音集离线回放读取器。
 * 支持标准 RIFF/WAVE（PCM 16-bit 及 IEEE Float 32-bit），自动遍历 Chunk，
 * 自动混音转单声道并在非 16kHz 时执行线性重采样，确保测试集开箱可用。
 */
object WavFileReader {
    const val TARGET_SAMPLE_RATE = 16000
    private const val MAX_WAV_BYTES = 128 * 1024 * 1024 // 防御性上限 128MB

    fun read(input: InputStream): WavAudioData {
        val bytes = readAllBytesBounded(input)
        if (bytes.size < 44) {
            throw IllegalArgumentException("无效的 WAV 文件：文件过短 (${bytes.size} bytes)")
        }

        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val riff = readFourCC(buf, 0)
        val wave = readFourCC(buf, 8)
        if (riff != "RIFF" || wave != "WAVE") {
            throw IllegalArgumentException("不支持的音频格式：仅支持 RIFF/WAVE (.wav)")
        }

        var audioFormat = -1
        var numChannels = 0
        var sampleRate = 0
        var bitsPerSample = 0
        var dataOffset = -1
        var dataSize = 0

        var pos = 12
        while (pos + 8 <= bytes.size) {
            val chunkId = readFourCC(buf, pos)
            val chunkSize = buf.getInt(pos + 4)
            val chunkBodyPos = pos + 8
            if (chunkSize < 0 || chunkBodyPos.toLong() + chunkSize.toLong() > bytes.size.toLong()) {
                // 若 data chunk 截断，尽量读取到文件尾
                if (chunkId == "data" && chunkBodyPos < bytes.size) {
                    dataOffset = chunkBodyPos
                    dataSize = bytes.size - chunkBodyPos
                }
                break
            }

            when (chunkId) {
                "fmt " -> {
                    if (chunkSize >= 16) {
                        audioFormat = buf.getShort(chunkBodyPos).toInt() and 0xFFFF
                        numChannels = buf.getShort(chunkBodyPos + 2).toInt() and 0xFFFF
                        sampleRate = buf.getInt(chunkBodyPos + 4)
                        bitsPerSample = buf.getShort(chunkBodyPos + 14).toInt() and 0xFFFF
                    }
                }
                "data" -> {
                    dataOffset = chunkBodyPos
                    dataSize = chunkSize
                    break
                }
            }

            // RIFF chunk 按偶数字节对齐
            val paddedSize = chunkSize + (chunkSize and 1)
            pos = chunkBodyPos + paddedSize
        }

        if (audioFormat !in listOf(1, 3)) {
            throw IllegalArgumentException("仅支持 PCM(1) 或 Float(3) 编码的 WAV，当前格式码: $audioFormat")
        }
        if (numChannels <= 0 || sampleRate <= 0 || dataOffset < 0 || dataSize <= 0) {
            throw IllegalArgumentException("WAV 头信息或音频数据缺失")
        }

        val bytesPerSample = bitsPerSample / 8
        if ((audioFormat == 1 && bitsPerSample != 16) || (audioFormat == 3 && bitsPerSample != 32)) {
            throw IllegalArgumentException("仅支持 16-bit PCM 或 32-bit Float WAV，当前位深: $bitsPerSample")
        }

        val totalFrames = dataSize / (bytesPerSample * numChannels)
        if (totalFrames <= 0) {
            throw IllegalArgumentException("WAV 音频采样数为 0")
        }

        val mono = FloatArray(totalFrames)
        var readPos = dataOffset
        for (frame in 0 until totalFrames) {
            var sum = 0f
            for (ch in 0 until numChannels) {
                val sample = if (audioFormat == 1) {
                    buf.getShort(readPos) / 32768.0f
                } else {
                    buf.getFloat(readPos).coerceIn(-1.0f, 1.0f)
                }
                sum += sample
                readPos += bytesPerSample
            }
            mono[frame] = sum / numChannels
        }

        val resampled = if (sampleRate == TARGET_SAMPLE_RATE) {
            mono
        } else {
            resampleLinear(mono, sampleRate, TARGET_SAMPLE_RATE)
        }

        val durationSec = resampled.size.toFloat() / TARGET_SAMPLE_RATE
        return WavAudioData(
            samples16kMono = resampled,
            originalSampleRate = sampleRate,
            originalChannels = numChannels,
            durationSec = durationSec
        )
    }

    private fun resampleLinear(input: FloatArray, srcRate: Int, dstRate: Int): FloatArray {
        if (input.size <= 1 || srcRate == dstRate) return input
        val outSize = ((input.size.toLong() * dstRate) / srcRate).toInt().coerceAtLeast(1)
        val out = FloatArray(outSize)
        val ratio = srcRate.toDouble() / dstRate.toDouble()
        for (i in 0 until outSize) {
            val srcPos = i * ratio
            val idx0 = srcPos.toInt().coerceIn(0, input.size - 1)
            val idx1 = (idx0 + 1).coerceAtMost(input.size - 1)
            val frac = (srcPos - idx0).toFloat()
            out[i] = input[idx0] * (1f - frac) + input[idx1] * frac
        }
        return out
    }

    private fun readFourCC(buf: ByteBuffer, offset: Int): String {
        val chars = CharArray(4) { i -> (buf.get(offset + i).toInt() and 0xFF).toChar() }
        return String(chars)
    }

    private fun readAllBytesBounded(input: InputStream): ByteArray {
        val out = ByteArrayOutputStream()
        val buffer = ByteArray(16 * 1024)
        var total = 0
        while (true) {
            val n = input.read(buffer)
            if (n <= 0) break
            total += n
            if (total > MAX_WAV_BYTES) {
                throw IllegalArgumentException("WAV 文件过大（超过 128MB 上限）")
            }
            out.write(buffer, 0, n)
        }
        return out.toByteArray()
    }
}
