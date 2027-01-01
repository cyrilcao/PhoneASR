package com.example.asr.ui

import android.app.Application
import android.net.Uri
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.asr.audio.AudioQualityStats
import com.example.asr.audio.AudioRecordManager
import com.example.asr.audio.SentenceAudioRingBuffer
import com.example.asr.audio.WavFileReader
import com.example.asr.engine.AsrMetrics
import com.example.asr.engine.AsrModelCopier
import com.example.asr.engine.DeviceProfile
import com.example.asr.engine.EndpointPreset
import com.example.asr.engine.EngineStrategy
import com.example.asr.engine.MetricsSnapshot
import com.example.asr.engine.PunctuationManager
import com.example.asr.engine.SherpaOnnxManager
import com.example.asr.engine.SpeakerManager
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.sqrt

data class AsrUiState(
    val isEngineReady: Boolean = false,
    val isRecording: Boolean = false,
    val isReplaying: Boolean = false,
    val recognizedText: String = "",
    val errorMessage: String? = null,
    val hotwordNotice: String? = null,
    val replaySummary: String? = null,
    val isPunctuationEnabled: Boolean = false,
    val isSpeakerIdEnabled: Boolean = false,
    val endpointPreset: EndpointPreset = EndpointPreset.BALANCED,
    val strategy: EngineStrategy? = null,
    val metrics: MetricsSnapshot = MetricsSnapshot()
)

class AsrViewModel(application: Application) : AndroidViewModel(application) {
    companion object {
        private const val TAG = "AsrViewModel"
        private const val UI_THROTTLE_NS = 150_000_000L // 150ms UI 刷新节流
        private const val POST_PROCESS_DRAIN_TIMEOUT_MS = 2500L
    }

    private data class DialogueEntry(
        val utteranceId: Long,
        val text: String
    )

    private sealed class PostProcessMessage {
        data class ProcessUtterance(
            val sessionId: Long,
            val utteranceId: Long,
            val rawText: String,
            val audioSamples: FloatArray,
            val audioQuality: AudioQualityStats
        ) : PostProcessMessage()

        data class FlushBarrier(
            val ack: CompletableDeferred<Unit>
        ) : PostProcessMessage()
    }

    private val metrics = AsrMetrics()
    private val asrManager = SherpaOnnxManager()
    private val punctuationManager = PunctuationManager()
    private val speakerManager = SpeakerManager()
    private val audioManager = AudioRecordManager(metrics)

    // 专用单线程调度器：分别保证 OnlineStream 和 SpeakerEmbeddingManager 的严格顺序单线程访问
    private val asrDecodeDispatcher = Executors.newSingleThreadExecutor { r ->
        Thread(r, "AsrDecodeThread")
    }.asCoroutineDispatcher()

    private val postProcessDispatcher = Executors.newSingleThreadExecutor { r ->
        Thread(r, "AsrPostProcessThread")
    }.asCoroutineDispatcher()

    private val postProcessChannel = Channel<PostProcessMessage>(capacity = 32)
    private val recordingStateMutex = Mutex()
    private val stateLock = Any()

    private val activeSessionId = AtomicLong(0L)
    private val isStopping = AtomicBoolean(false)

    private var cachedModelDir: String? = null
    private var currentStrategy: EngineStrategy = DeviceProfile.detectStrategy(application)

    private var decodeJob: Job? = null
    private var postProcessJob: Job? = null

    private val dialogueEntries = ArrayList<DialogueEntry>()
    private var currentLiveText = ""

    private val _uiState = MutableStateFlow(AsrUiState(strategy = currentStrategy))
    val uiState: StateFlow<AsrUiState> = _uiState.asStateFlow()

    init {
        startPostProcessConsumer()
        initAsrEngine()
    }

    private fun startPostProcessConsumer() {
        postProcessJob = viewModelScope.launch(postProcessDispatcher) {
            for (msg in postProcessChannel) {
                when (msg) {
                    is PostProcessMessage.ProcessUtterance -> handleUtterancePostProcess(msg)
                    is PostProcessMessage.FlushBarrier -> msg.ack.complete(Unit)
                }
            }
        }
    }

    fun initAsrEngine() {
        viewModelScope.launch(Dispatchers.IO) {
            recordingStateMutex.withLock {
                try {
                    _uiState.value = _uiState.value.copy(
                        isEngineReady = false,
                        errorMessage = null
                    )
                    val modelPath = AsrModelCopier.copyModelsIfNecessary(getApplication())
                    cachedModelDir = modelPath
                    applyStrategyToEngines(modelPath, currentStrategy)
                } catch (e: Exception) {
                    Log.e(TAG, "Failed to initialize engines: ${e.message}", e)
                    _uiState.value = _uiState.value.copy(
                        isEngineReady = false,
                        errorMessage = e.message ?: "模型初始化失败"
                    )
                }
            }
        }
    }

    private fun applyStrategyToEngines(modelPath: String, strategy: EngineStrategy) {
        asrManager.initEngine(modelPath, strategy)
        if (strategy.enablePunctuation) {
            punctuationManager.initEngine(modelPath)
        } else {
            punctuationManager.release()
        }
        if (strategy.enableSpeakerId) {
            speakerManager.initEngine(modelPath)
        } else {
            speakerManager.release()
        }

        _uiState.value = _uiState.value.copy(
            isEngineReady = true,
            errorMessage = null,
            isPunctuationEnabled = punctuationManager.isAvailable,
            isSpeakerIdEnabled = speakerManager.isAvailable,
            endpointPreset = strategy.endpointPreset,
            strategy = strategy
        )
        Log.i(
            TAG,
            "Engines ready (tier=${strategy.deviceTier.label}, threads=${strategy.asrThreads}, " +
                "lm=${strategy.useLm}@${strategy.lmScale}, staticHw=${strategy.useStaticHotwords}, " +
                "punct=${punctuationManager.isAvailable}, speaker=${speakerManager.isAvailable})"
        )
    }

    /**
     * 阶段 2：在非录音状态下切换静音端点预设，便于多场景测试。
     */
    fun cycleEndpointPreset() {
        updateStrategy(currentStrategy.copy(endpointPreset = currentStrategy.endpointPreset.next()))
    }

    /**
     * 阶段 3 / 阶段 5：更新实验策略参数（线程数、LM scale、静态热词/LM/标点/声纹开关）并重载引擎。
     */
    fun updateStrategy(newStrategy: EngineStrategy) {
        if (_uiState.value.isRecording || _uiState.value.isReplaying || !_uiState.value.isEngineReady) return
        val modelDir = cachedModelDir ?: return

        viewModelScope.launch(Dispatchers.IO) {
            recordingStateMutex.withLock {
                if (_uiState.value.isRecording || _uiState.value.isReplaying) return@withLock
                val previous = currentStrategy
                currentStrategy = newStrategy
                try {
                    _uiState.value = _uiState.value.copy(isEngineReady = false)
                    applyStrategyToEngines(modelDir, newStrategy)
                } catch (e: Exception) {
                    currentStrategy = previous
                    Log.e(TAG, "Failed applying strategy: ${e.message}", e)
                    _uiState.value = _uiState.value.copy(
                        isEngineReady = true,
                        errorMessage = "应用策略失败: ${e.message}"
                    )
                }
            }
        }
    }

    fun toggleRecording(customHotwordsText: String) {
        if (_uiState.value.isReplaying) return
        if (_uiState.value.isRecording) {
            viewModelScope.launch { stopRecordingInternal(null) }
        } else {
            viewModelScope.launch { startRecordingInternal(customHotwordsText) }
        }
    }

    /**
     * 阶段 0 / 2 / 3 固定录音集离线流式回放评测：
     * 读取指定 WAV 文件，以 100ms 切片顺序送入相同 ASR + 标点 + 声纹管线并统计延迟/RTF。
     */
    fun evaluateWavFile(uri: Uri, customHotwordsText: String) {
        if (_uiState.value.isRecording || _uiState.value.isReplaying || !_uiState.value.isEngineReady) {
            return
        }

        viewModelScope.launch(Dispatchers.IO) {
            recordingStateMutex.withLock {
                if (_uiState.value.isRecording || _uiState.value.isReplaying || !_uiState.value.isEngineReady) {
                    return@withLock
                }

                val sessionId = activeSessionId.incrementAndGet()
                synchronized(stateLock) {
                    dialogueEntries.clear()
                    currentLiveText = ""
                }
                metrics.resetSession()
                speakerManager.resetSpeakers()

                _uiState.value = _uiState.value.copy(
                    isReplaying = true,
                    errorMessage = null,
                    replaySummary = "正在加载并评测 WAV 音频...",
                    recognizedText = ""
                )

                val wavData = try {
                    getApplication<Application>().contentResolver.openInputStream(uri)?.use { stream ->
                        WavFileReader.read(stream)
                    } ?: throw IllegalStateException("无法打开选中的音频文件")
                } catch (e: Exception) {
                    Log.e(TAG, "Failed reading WAV: ${e.message}", e)
                    _uiState.value = _uiState.value.copy(
                        isReplaying = false,
                        replaySummary = null,
                        errorMessage = "WAV 读取失败: ${e.message}"
                    )
                    return@withLock
                }

                val rawHotwords = customHotwordsText.split("\n")
                    .map { it.trim() }
                    .filter { it.isNotEmpty() }

                val (stream, hotwordResult) = asrManager.createStreamWithCustomHotwords(rawHotwords)
                if (stream == null) {
                    _uiState.value = _uiState.value.copy(
                        isReplaying = false,
                        replaySummary = null,
                        errorMessage = "ASR 引擎尚未就绪"
                    )
                    return@withLock
                }

                val hotwordNotice = if (hotwordResult.skippedEntries.isNotEmpty()) {
                    "已过滤 ${hotwordResult.skippedEntries.size} 个词表外热词: " +
                        hotwordResult.skippedEntries.take(3).joinToString(", ")
                } else {
                    null
                }

                _uiState.value = _uiState.value.copy(hotwordNotice = hotwordNotice)

                val replayMetrics = withContext(asrDecodeDispatcher) {
                    val sentenceAudioBuffer = SentenceAudioRingBuffer()
                    val loopState = DecodeLoopState()
                    var totalDecodeNs = 0L
                    val chunkSamples = AudioRecordManager.FRAME_SAMPLES
                    val samples = wavData.samples16kMono
                    val frameBuf = FloatArray(chunkSamples)

                    try {
                        var offset = 0
                        while (offset < samples.size && sessionId == activeSessionId.get()) {
                            val len = minOf(chunkSamples, samples.size - offset)
                            System.arraycopy(samples, offset, frameBuf, 0, len)
                            offset += len

                            val rms = computeRms(frameBuf, len)
                            val captureNs = System.nanoTime()
                            metrics.onFrameCaptured(captureNs)

                            totalDecodeNs += processSingleChunk(
                                stream = stream,
                                samples = frameBuf,
                                validLen = len,
                                rms = rms,
                                captureNs = captureNs,
                                queueDepth = 0,
                                sessionId = sessionId,
                                sentenceAudioBuffer = sentenceAudioBuffer,
                                loopState = loopState
                            )
                        }

                        // 追加 0.5 秒尾随静音冲刷编码器尾部缓冲
                        val tailSilence = FloatArray(AudioRecordManager.SAMPLE_RATE / 2)
                        val sStart = System.nanoTime()
                        asrManager.acceptWaveform(stream, tailSilence)
                        totalDecodeNs += (System.nanoTime() - sStart)

                        flushStreamTail(stream, sessionId, sentenceAudioBuffer, loopState)
                        Pair(totalDecodeNs, loopState.utteranceSeq)
                    } finally {
                        sentenceAudioBuffer.clear()
                        try { stream.release() } catch (_: Exception) {}
                    }
                }

                // 等待句末标点与声纹后处理完成
                val barrier = CompletableDeferred<Unit>()
                if (postProcessChannel.trySend(PostProcessMessage.FlushBarrier(barrier)).isSuccess) {
                    withTimeoutOrNull(5000L) { barrier.await() }
                }

                val decodeMs = replayMetrics.first / 1_000_000.0
                val audioMs = wavData.durationSec * 1000.0
                val overallRtf = if (audioMs > 0) decodeMs / audioMs else 0.0
                val summary = String.format(
                    Locale.US,
                    "WAV评测完成 | 时长:%.2fs (%dHz/%dch) | 解码:%.0fms | RTF:%.3f | 切句:%d段",
                    wavData.durationSec,
                    wavData.originalSampleRate,
                    wavData.originalChannels,
                    decodeMs,
                    overallRtf,
                    replayMetrics.second
                )
                Log.i(TAG, summary)

                _uiState.value = _uiState.value.copy(
                    isReplaying = false,
                    replaySummary = summary,
                    recognizedText = renderDialogueSnapshot(sessionId),
                    metrics = metrics.snapshot()
                )
            }
        }
    }

    /**
     * 重置声纹库与对话历史
     */
    fun resetSession() {
        if (!_uiState.value.isRecording && !_uiState.value.isReplaying) {
            activeSessionId.incrementAndGet()
        }
        synchronized(stateLock) {
            dialogueEntries.clear()
            currentLiveText = ""
        }
        metrics.resetSession()
        speakerManager.resetSpeakers()
        _uiState.value = _uiState.value.copy(
            recognizedText = "",
            errorMessage = null,
            replaySummary = null,
            metrics = MetricsSnapshot()
        )
    }

    private suspend fun startRecordingInternal(customHotwordsText: String) {
        recordingStateMutex.withLock {
            if (_uiState.value.isRecording || _uiState.value.isReplaying || !_uiState.value.isEngineReady) {
                return
            }

            val sessionId = activeSessionId.incrementAndGet()
            isStopping.set(false)
            metrics.resetSession()

            val rawHotwords = customHotwordsText.split("\n")
                .map { it.trim() }
                .filter { it.isNotEmpty() }

            val (stream, hotwordResult) = asrManager.createStreamWithCustomHotwords(rawHotwords)
            if (stream == null) {
                _uiState.value = _uiState.value.copy(errorMessage = "ASR 引擎尚未就绪")
                return
            }

            val hotwordNotice = if (hotwordResult.skippedEntries.isNotEmpty()) {
                "已过滤 ${hotwordResult.skippedEntries.size} 个词表外热词: " +
                    hotwordResult.skippedEntries.take(3).joinToString(", ")
            } else {
                null
            }

            val capturePair = audioManager.startRecording(viewModelScope) { errMsg ->
                if (isStopping.compareAndSet(false, true)) {
                    viewModelScope.launch {
                        stopRecordingInternal(errMsg)
                    }
                }
            }

            if (capturePair == null) {
                isStopping.set(false)
                try { stream.release() } catch (_: Exception) {}
                return
            }

            val (pcmChannel, framePool) = capturePair

            synchronized(stateLock) {
                currentLiveText = ""
            }

            _uiState.value = _uiState.value.copy(
                isRecording = true,
                errorMessage = null,
                replaySummary = null,
                hotwordNotice = hotwordNotice,
                recognizedText = renderDialogueSnapshot(sessionId)
            )

            decodeJob = viewModelScope.launch(asrDecodeDispatcher) {
                val sentenceAudioBuffer = SentenceAudioRingBuffer()
                val loopState = DecodeLoopState()

                try {
                    for (frame in pcmChannel) {
                        val validLen = frame.length
                        val rms = frame.rms
                        val captureNs = frame.captureTimeNs
                        try {
                            processSingleChunk(
                                stream = stream,
                                samples = frame.samples,
                                validLen = validLen,
                                rms = rms,
                                captureNs = captureNs,
                                queueDepth = framePool.inFlightCount,
                                sessionId = sessionId,
                                sentenceAudioBuffer = sentenceAudioBuffer,
                                loopState = loopState
                            )
                        } finally {
                            // 确保无论如何归还对象池
                            framePool.release(frame)
                        }
                    }

                    flushStreamTail(stream, sessionId, sentenceAudioBuffer, loopState)
                } catch (e: Exception) {
                    Log.e(TAG, "Error in ASR decode loop: ${e.message}", e)
                } finally {
                    sentenceAudioBuffer.clear()
                    try {
                        stream.release()
                    } catch (e: Exception) {
                        Log.w(TAG, "Error releasing OnlineStream: ${e.message}")
                    }
                    Log.i(TAG, "ASR decode loop finished and OnlineStream released (session=$sessionId)")
                }
            }
        }
    }

    private fun dispatchUtteranceForPostProcess(
        sessionId: Long,
        utteranceId: Long,
        rawText: String,
        sentenceBuffer: SentenceAudioRingBuffer
    ) {
        val quality = sentenceBuffer.computeQuality()
        val samples = if (speakerManager.isAvailable &&
            sentenceBuffer.currentLength >= SpeakerManager.MIN_DURATION_SAMPLES
        ) {
            sentenceBuffer.snapshot()
        } else {
            FloatArray(0)
        }
        sentenceBuffer.clear()

        synchronized(stateLock) {
            if (sessionId == activeSessionId.get()) {
                dialogueEntries.add(DialogueEntry(utteranceId, rawText))
                currentLiveText = ""
            }
        }

        val task = PostProcessMessage.ProcessUtterance(
            sessionId = sessionId,
            utteranceId = utteranceId,
            rawText = rawText,
            audioSamples = samples,
            audioQuality = quality
        )

        val result = postProcessChannel.trySend(task)
        if (!result.isSuccess) {
            Log.w(TAG, "PostProcess channel full, falling back to raw utterance #$utteranceId")
        }
    }

    private fun handleUtterancePostProcess(msg: PostProcessMessage.ProcessUtterance) {
        if (msg.sessionId != activeSessionId.get()) {
            Log.d(TAG, "Discarding stale utterance #${msg.utteranceId} from session ${msg.sessionId}")
            return
        }

        val startNs = System.nanoTime()

        val punctuatedText = if (punctuationManager.isAvailable) {
            punctuationManager.addPunctuation(msg.rawText)
        } else {
            msg.rawText
        }

        val speakerResult = if (speakerManager.isAvailable && msg.audioSamples.isNotEmpty()) {
            speakerManager.identifySpeaker(msg.audioSamples, msg.audioQuality)
        } else {
            null
        }

        val formattedLine = if (speakerResult != null && speakerResult.label.isNotEmpty()) {
            "[${speakerResult.label}]: $punctuatedText"
        } else {
            punctuatedText
        }

        val durationMs = (System.nanoTime() - startNs) / 1_000_000L
        metrics.onPostProcessFinished(durationMs)

        synchronized(stateLock) {
            if (msg.sessionId != activeSessionId.get()) {
                return
            }
            val idx = dialogueEntries.indexOfFirst { it.utteranceId == msg.utteranceId }
            if (idx >= 0) {
                dialogueEntries[idx] = DialogueEntry(msg.utteranceId, formattedLine)
            } else {
                dialogueEntries.add(DialogueEntry(msg.utteranceId, formattedLine))
                dialogueEntries.sortBy { it.utteranceId }
            }
        }

        emitUiSnapshot(msg.sessionId)
    }

    private suspend fun stopRecordingInternal(errorBanner: String?) {
        recordingStateMutex.withLock {
            if (!_uiState.value.isRecording && decodeJob == null) {
                if (errorBanner != null) {
                    _uiState.value = _uiState.value.copy(errorMessage = errorBanner)
                }
                return
            }

            isStopping.set(true)
            val currentSession = activeSessionId.get()

            audioManager.stopRecording()

            val job = decodeJob
            decodeJob = null
            try {
                job?.join()
            } catch (_: Exception) {
            }

            val barrier = CompletableDeferred<Unit>()
            if (postProcessChannel.trySend(PostProcessMessage.FlushBarrier(barrier)).isSuccess) {
                withTimeoutOrNull(POST_PROCESS_DRAIN_TIMEOUT_MS) {
                    barrier.await()
                }
            }

            synchronized(stateLock) {
                currentLiveText = ""
            }

            _uiState.value = _uiState.value.copy(
                isRecording = false,
                errorMessage = errorBanner ?: _uiState.value.errorMessage,
                recognizedText = renderDialogueSnapshot(currentSession),
                metrics = metrics.snapshot()
            )
            isStopping.set(false)
        }
    }

    private fun emitUiSnapshot(expectedSessionId: Long) {
        if (expectedSessionId != activeSessionId.get()) return
        val display = renderDialogueSnapshot(expectedSessionId)
        _uiState.value = _uiState.value.copy(
            recognizedText = display,
            metrics = metrics.snapshot()
        )
    }

    private fun renderDialogueSnapshot(expectedSessionId: Long): String {
        synchronized(stateLock) {
            if (expectedSessionId != activeSessionId.get()) return ""
            val sb = StringBuilder()
            for (entry in dialogueEntries) {
                if (sb.isNotEmpty()) sb.append("\n\n")
                sb.append(entry.text)
            }
            if (currentLiveText.isNotEmpty()) {
                if (sb.isNotEmpty()) sb.append("\n\n")
                sb.append(">>> 实时识别中: ").append(currentLiveText)
            }
            return sb.toString()
        }
    }

    private class DecodeLoopState(
        var utteranceSeq: Long = 0L,
        var lastUiEmitNs: Long = 0L
    )

    private fun processSingleChunk(
        stream: com.k2fsa.sherpa.onnx.OnlineStream,
        samples: FloatArray,
        validLen: Int,
        rms: Float,
        captureNs: Long,
        queueDepth: Int,
        sessionId: Long,
        sentenceAudioBuffer: SentenceAudioRingBuffer,
        loopState: DecodeLoopState
    ): Long {
        val decodeStartNs = System.nanoTime()
        val samplesForAsr = if (validLen == samples.size) samples else samples.copyOf(validLen)

        sentenceAudioBuffer.append(samples, validLen, rms)
        asrManager.acceptWaveform(stream, samplesForAsr)

        val liveResult = asrManager.getResult(stream)
        val decodeEndNs = System.nanoTime()

        metrics.onFrameDecoded(
            captureTimeNs = captureNs,
            decodeStartNs = decodeStartNs,
            decodeEndNs = decodeEndNs,
            sampleCount = validLen,
            sampleRate = AudioRecordManager.SAMPLE_RATE,
            hasNonEmptyText = liveResult.isNotEmpty(),
            queueDepth = queueDepth
        )

        if (asrManager.isEndpoint(stream)) {
            val rawText = liveResult.trim()
            asrManager.resetStream(stream)
            if (rawText.isNotEmpty()) {
                loopState.utteranceSeq++
                dispatchUtteranceForPostProcess(
                    sessionId = sessionId,
                    utteranceId = loopState.utteranceSeq,
                    rawText = rawText,
                    sentenceBuffer = sentenceAudioBuffer
                )
            } else {
                sentenceAudioBuffer.clear()
                synchronized(stateLock) { currentLiveText = "" }
            }
            loopState.lastUiEmitNs = decodeEndNs
            emitUiSnapshot(sessionId)
        } else {
            val becameNonEmpty = synchronized(stateLock) {
                val prevEmpty = currentLiveText.isEmpty()
                currentLiveText = liveResult
                prevEmpty && liveResult.isNotEmpty()
            }
            if (becameNonEmpty || decodeEndNs - loopState.lastUiEmitNs >= UI_THROTTLE_NS) {
                loopState.lastUiEmitNs = decodeEndNs
                emitUiSnapshot(sessionId)
            }
        }

        return decodeEndNs - decodeStartNs
    }

    private fun flushStreamTail(
        stream: com.k2fsa.sherpa.onnx.OnlineStream,
        sessionId: Long,
        sentenceAudioBuffer: SentenceAudioRingBuffer,
        loopState: DecodeLoopState
    ) {
        val tailText = asrManager.getResult(stream).trim()
        if (tailText.isNotEmpty() && sessionId == activeSessionId.get()) {
            loopState.utteranceSeq++
            dispatchUtteranceForPostProcess(
                sessionId = sessionId,
                utteranceId = loopState.utteranceSeq,
                rawText = tailText,
                sentenceBuffer = sentenceAudioBuffer
            )
        } else {
            sentenceAudioBuffer.clear()
            synchronized(stateLock) { currentLiveText = "" }
        }
    }

    private fun computeRms(samples: FloatArray, len: Int): Float {
        if (len <= 0) return 0f
        var sumSq = 0.0
        for (i in 0 until len) {
            val v = samples[i]
            sumSq += (v * v).toDouble()
        }
        return sqrt(sumSq / len).toFloat()
    }

    override fun onCleared() {
        super.onCleared()
        activeSessionId.incrementAndGet()
        audioManager.releaseImmediately()
        decodeJob?.cancel()
        postProcessChannel.close()
        postProcessJob?.cancel()

        asrManager.release()
        punctuationManager.release()
        speakerManager.release()

        try {
            asrDecodeDispatcher.close()
        } catch (_: Exception) {
        }
        try {
            postProcessDispatcher.close()
        } catch (_: Exception) {
        }
    }
}
