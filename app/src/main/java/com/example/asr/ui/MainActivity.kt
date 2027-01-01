package com.example.asr.ui

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.view.View
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.CheckBox
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.example.asr.R
import com.example.asr.audio.AudioRecordManager
import com.google.android.material.textfield.TextInputEditText
import kotlinx.coroutines.launch
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private val viewModel: AsrViewModel by viewModels()

    private lateinit var tvStatus: TextView
    private lateinit var tvFeatures: TextView
    private lateinit var tvMetrics: TextView
    private lateinit var tvReplaySummary: TextView
    private lateinit var tvResult: TextView
    private lateinit var scrollResult: ScrollView
    private lateinit var etHotwords: TextInputEditText
    private lateinit var btnRecord: Button
    private lateinit var btnWavEval: Button
    private lateinit var btnReset: Button
    private lateinit var btnPreset: Button
    private lateinit var btnTune: Button

    private var lastHotwordNoticeShown: String? = null

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        if (isGranted) {
            viewModel.toggleRecording(etHotwords.text?.toString().orEmpty())
        } else {
            Toast.makeText(this, getString(R.string.permission_denied), Toast.LENGTH_SHORT).show()
        }
    }

    private val openWavLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            viewModel.evaluateWavFile(uri, etHotwords.text?.toString().orEmpty())
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        tvStatus = findViewById(R.id.tvStatus)
        tvFeatures = findViewById(R.id.tvFeatures)
        tvMetrics = findViewById(R.id.tvMetrics)
        tvReplaySummary = findViewById(R.id.tvReplaySummary)
        tvResult = findViewById(R.id.tvResult)
        scrollResult = findViewById(R.id.scrollResult)
        etHotwords = findViewById(R.id.etHotwords)
        btnRecord = findViewById(R.id.btnRecord)
        btnWavEval = findViewById(R.id.btnWavEval)
        btnReset = findViewById(R.id.btnReset)
        btnPreset = findViewById(R.id.btnPreset)
        btnTune = findViewById(R.id.btnTune)

        // 默认填入地空通信 (ATC) 与波音/空客机务推荐热词示例
        etHotwords.setText("FL : 3.0\nQNH : 3.5\nILS : 3.5\nEICAS : 3.5\nECAM : 3.5\nELAC : 3.5\nPFR : 3.5\n旁通销 : 3.5")

        btnRecord.setOnClickListener {
            checkPermissionAndToggle()
        }

        btnWavEval.setOnClickListener {
            openWavLauncher.launch(arrayOf("audio/wav", "audio/x-wav", "audio/*"))
        }

        btnReset.setOnClickListener {
            viewModel.resetSession()
            Toast.makeText(this, "声纹档案与历史对话已重置", Toast.LENGTH_SHORT).show()
        }

        btnPreset.setOnClickListener {
            viewModel.cycleEndpointPreset()
        }

        btnTune.setOnClickListener {
            showTuningDialog()
        }

        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                viewModel.uiState.collect { state ->
                    tvStatus.text = when {
                        state.errorMessage != null -> "错误: ${state.errorMessage}"
                        !state.isEngineReady -> getString(R.string.status_loading)
                        state.isReplaying -> getString(R.string.status_replaying)
                        state.isRecording -> getString(R.string.status_recording)
                        else -> getString(R.string.status_ready)
                    }

                    val tierText = state.strategy?.let {
                        val lmTag = if (it.useLm) "LM:${"%.1f".format(Locale.US, it.lmScale)}" else "LM:关"
                        "${it.deviceTier.label}/${it.asrThreads}线程 | $lmTag"
                    } ?: ""
                    val punctStatus = if (state.isPunctuationEnabled) "标点:开" else "标点:关"
                    val speakerStatus = if (state.isSpeakerIdEnabled) "声纹:开" else "声纹:关"
                    tvFeatures.text = "$tierText | $punctStatus | $speakerStatus"

                    val m = state.metrics
                    val firstTokenStr = m.firstTokenLatencyMs?.let { "${it}ms" } ?: "--"
                    tvMetrics.text = String.format(
                        Locale.US,
                        "首字:%s | 延迟:%dms(P95 %dms) | RTF:%.2f | 队列:%d/%d | 丢帧:%d",
                        firstTokenStr,
                        m.lastE2eLatencyMs,
                        m.p95E2eLatencyMs,
                        m.lastRtf,
                        m.queueDepth,
                        AudioRecordManager.CHANNEL_CAPACITY,
                        m.droppedFrames
                    )

                    if (state.replaySummary != null) {
                        tvReplaySummary.visibility = View.VISIBLE
                        tvReplaySummary.text = state.replaySummary
                    } else {
                        tvReplaySummary.visibility = View.GONE
                    }

                    val idleAndReady = state.isEngineReady && !state.isRecording && !state.isReplaying
                    btnPreset.text = "场景: ${state.endpointPreset.displayName}"
                    btnPreset.isEnabled = idleAndReady
                    btnTune.isEnabled = idleAndReady
                    btnWavEval.isEnabled = idleAndReady

                    btnRecord.isEnabled = state.isEngineReady && !state.isReplaying
                    btnRecord.text = if (state.isRecording) {
                        getString(R.string.btn_stop_record)
                    } else {
                        getString(R.string.btn_start_record)
                    }

                    val notice = state.hotwordNotice
                    if (notice != null && notice != lastHotwordNoticeShown) {
                        lastHotwordNoticeShown = notice
                        Toast.makeText(this@MainActivity, notice, Toast.LENGTH_LONG).show()
                    } else if (notice == null) {
                        lastHotwordNoticeShown = null
                    }

                    if (tvResult.text.toString() != state.recognizedText) {
                        tvResult.text = state.recognizedText
                        scrollResult.post {
                            scrollResult.fullScroll(View.FOCUS_DOWN)
                        }
                    }
                }
            }
        }
    }

    private fun showTuningDialog() {
        val current = viewModel.uiState.value.strategy ?: return
        val pad = (16 * resources.displayMetrics.density).toInt()
        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad / 2, pad, 0)
        }

        val threadOptions = listOf(1, 2, 3, 4)
        val spThreads = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@MainActivity,
                android.R.layout.simple_spinner_dropdown_item,
                threadOptions.map { "${it} 线程 (推荐 1~2)" }
            )
            setSelection(threadOptions.indexOf(current.asrThreads).coerceAtLeast(0))
        }

        val lmScales = listOf(0.10f, 0.20f, 0.30f, 0.40f, 0.50f)
        val spLmScale = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@MainActivity,
                android.R.layout.simple_spinner_dropdown_item,
                lmScales.map { "LM Scale = ${"%.1f".format(Locale.US, it)}" }
            )
            val nearestIdx = lmScales.indices.minByOrNull { kotlin.math.abs(lmScales[it] - current.lmScale) } ?: 2
            setSelection(nearestIdx)
        }

        val cbStaticHw = CheckBox(this).apply {
            text = "启用静态热词 (assets/hotwords.txt)"
            isChecked = current.useStaticHotwords
        }
        val cbLm = CheckBox(this).apply {
            text = "启用 3-gram KenLM 语言模型"
            isChecked = current.useLm
        }
        val cbPunct = CheckBox(this).apply {
            text = "启用标点符号恢复"
            isChecked = current.enablePunctuation
        }
        val cbSpeaker = CheckBox(this).apply {
            text = "启用说话人声纹识别"
            isChecked = current.enableSpeakerId
        }

        container.addView(TextView(this).apply { text = "ASR 推理线程数:" })
        container.addView(spThreads)
        container.addView(TextView(this).apply { text = "语言模型融合系数 (Stage 3):" })
        container.addView(spLmScale)
        container.addView(cbStaticHw)
        container.addView(cbLm)
        container.addView(cbPunct)
        container.addView(cbSpeaker)

        AlertDialog.Builder(this)
            .setTitle("实验参数与设备策略调节")
            .setView(container)
            .setPositiveButton("应用并重载") { _, _ ->
                val updated = current.copy(
                    asrThreads = threadOptions[spThreads.selectedItemPosition],
                    lmScale = lmScales[spLmScale.selectedItemPosition],
                    useStaticHotwords = cbStaticHw.isChecked,
                    useLm = cbLm.isChecked,
                    enablePunctuation = cbPunct.isChecked,
                    enableSpeakerId = cbSpeaker.isChecked
                )
                viewModel.updateStrategy(updated)
            }
            .setNegativeButton("取消", null)
            .show()
    }

    private fun checkPermissionAndToggle() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            == PackageManager.PERMISSION_GRANTED
        ) {
            viewModel.toggleRecording(etHotwords.text?.toString().orEmpty())
        } else {
            requestPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
        }
    }
}
