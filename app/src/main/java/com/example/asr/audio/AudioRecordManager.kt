package com.example.asr.audio

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.util.Log
import com.example.asr.engine.AsrMetrics
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.ReceiveChannel
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.sqrt

/**
 * 音频采集控制器：
 * - 16kHz / 16-bit 单声道 PCM 采集
 * - 使用 [PcmFramePool] 复用缓冲区并通过有界 [Channel] 向 ASR 单线程消费者投递
 * - 对接 [AsrMetrics] 监控队列积压、丢帧和采集错误
 */
class AudioRecordManager(
    private val metrics: AsrMetrics
) {
    companion object {
        private const val TAG = "AudioRecordManager"
        const val SAMPLE_RATE = 16000
        const val FRAME_SAMPLES = 1600 // 100ms chunk at 16kHz
        const val CHANNEL_CAPACITY = 64 // ~6.4 seconds bounded buffer
    }

    private val channelConfig = AudioFormat.CHANNEL_IN_MONO
    private val audioFormat = AudioFormat.ENCODING_PCM_16BIT
    private val minHardwareBuffer = AudioRecord.getMinBufferSize(SAMPLE_RATE, channelConfig, audioFormat)

    private var audioRecord: AudioRecord? = null
    private var recordingJob: Job? = null
    private var activeChannel: Channel<PcmFrame>? = null
    private var framePool: PcmFramePool? = null
    private val sequenceGen = AtomicLong(0L)

    /**
     * 启动一次录音会话，并返回仅归本次会话使用的有界 PCM 通道和对象池。
     */
    @SuppressLint("MissingPermission")
    fun startRecording(
        scope: CoroutineScope,
        onError: (String) -> Unit
    ): Pair<ReceiveChannel<PcmFrame>, PcmFramePool>? {
        if (recordingJob?.isActive == true) {
            Log.w(TAG, "Recording is already active")
            return null
        }

        val bufferBytes = maxOf(minHardwareBuffer, FRAME_SAMPLES * 2 * 2)
        val record: AudioRecord
        try {
            record = AudioRecord(
                MediaRecorder.AudioSource.MIC,
                SAMPLE_RATE,
                channelConfig,
                audioFormat,
                bufferBytes
            )
        } catch (e: Exception) {
            Log.e(TAG, "Failed to construct AudioRecord: ${e.message}", e)
            onError("麦克风初始化失败: ${e.message}")
            return null
        }

        if (record.state != AudioRecord.STATE_INITIALIZED) {
            Log.e(TAG, "AudioRecord initialization failed (state=${record.state})")
            safeReleaseRecord(record)
            onError("麦克风未就绪，可能被其他应用占用")
            return null
        }

        val pool = PcmFramePool(capacity = CHANNEL_CAPACITY, frameSize = FRAME_SAMPLES)
        val channel = Channel<PcmFrame>(capacity = CHANNEL_CAPACITY)

        audioRecord = record
        framePool = pool
        activeChannel = channel
        sequenceGen.set(0L)

        try {
            record.startRecording()
        } catch (e: Exception) {
            Log.e(TAG, "AudioRecord.startRecording failed: ${e.message}", e)
            safeReleaseRecord(record)
            audioRecord = null
            channel.close()
            onError("启动录音失败: ${e.message}")
            return null
        }

        Log.i(TAG, "AudioRecord started (bufferBytes=$bufferBytes, capacity=$CHANNEL_CAPACITY)")

        recordingJob = scope.launch(Dispatchers.IO) {
            val shortBuffer = ShortArray(FRAME_SAMPLES)
            try {
                while (isActive) {
                    val readCount = record.read(shortBuffer, 0, shortBuffer.size)
                    if (readCount > 0) {
                        val captureNs = System.nanoTime()
                        metrics.onFrameCaptured(captureNs)

                        val frame = pool.tryAcquire()
                        if (frame == null) {
                            // 池耗尽代表下游处理积压已达上限，主动丢帧保护硬件缓存不堵死
                            metrics.onFrameDropped(CHANNEL_CAPACITY)
                            continue
                        }

                        var sumSq = 0.0
                        val dst = frame.samples
                        for (i in 0 until readCount) {
                            val sample = shortBuffer[i] / 32768.0f
                            dst[i] = sample
                            sumSq += (sample * sample).toDouble()
                        }

                        frame.length = readCount
                        frame.captureTimeNs = captureNs
                        frame.sequenceId = sequenceGen.incrementAndGet()
                        frame.rms = sqrt(sumSq / readCount).toFloat()
                        frame.enqueueTimeNs = System.nanoTime()

                        val sendResult = channel.trySend(frame)
                        if (sendResult.isSuccess) {
                            metrics.updateQueueDepth(pool.inFlightCount)
                        } else {
                            pool.release(frame)
                            if (!sendResult.isClosed) {
                                metrics.onFrameDropped(CHANNEL_CAPACITY)
                            }
                        }
                    } else if (readCount < 0) {
                        val reason = when (readCount) {
                            AudioRecord.ERROR_INVALID_OPERATION -> "ERROR_INVALID_OPERATION"
                            AudioRecord.ERROR_BAD_VALUE -> "ERROR_BAD_VALUE"
                            AudioRecord.ERROR_DEAD_OBJECT -> "ERROR_DEAD_OBJECT"
                            else -> "ERROR($readCount)"
                        }
                        Log.e(TAG, "AudioRecord read failure: $reason")
                        onError("录音中断 ($reason)，可能被系统或其他应用抢占麦克风")
                        break
                    }
                }
            } catch (e: Exception) {
                if (isActive) {
                    Log.e(TAG, "Exception during audio recording loop: ${e.message}", e)
                    onError("录音异常: ${e.message}")
                }
            } finally {
                channel.close()
                safeReleaseRecord(record)
                if (audioRecord === record) {
                    audioRecord = null
                }
                Log.i(TAG, "AudioRecord capture loop exited")
            }
        }

        return Pair(channel, pool)
    }

    /**
     * 先停止录音输入并关闭通道，然后等待采集线程退出。
     * 消费协程会在消费完通道中残留帧后自然结束。
     */
    suspend fun stopRecording() {
        val job = recordingJob
        recordingJob = null

        // 先停止底层硬件录制使阻塞中的 read() 尽快返回
        try {
            if (audioRecord?.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                audioRecord?.stop()
            }
        } catch (e: Exception) {
            Log.w(TAG, "Exception stopping AudioRecord: ${e.message}")
        }

        job?.cancel()
        try {
            job?.join()
        } catch (_: Exception) {
        }

        activeChannel?.close()
        activeChannel = null
        framePool = null
    }

    /**
     * 非挂起强制释放（用于 ViewModel.onCleared）。
     */
    fun releaseImmediately() {
        val job = recordingJob
        recordingJob = null
        try {
            if (audioRecord?.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                audioRecord?.stop()
            }
        } catch (_: Exception) {
        }
        job?.cancel()
        activeChannel?.close()
        activeChannel = null
        framePool = null
        audioRecord?.let { safeReleaseRecord(it) }
        audioRecord = null
    }

    private fun safeReleaseRecord(record: AudioRecord) {
        try {
            if (record.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                record.stop()
            }
            record.release()
        } catch (e: Exception) {
            Log.w(TAG, "Exception releasing AudioRecord: ${e.message}")
        }
    }
}
