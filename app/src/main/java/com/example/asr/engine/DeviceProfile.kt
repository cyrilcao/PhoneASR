package com.example.asr.engine

import android.app.ActivityManager
import android.content.Context

/**
 * 阶段 2：端点静音切句预设场景
 */
enum class EndpointPreset(
    val displayName: String,
    val rule1MinTrailingSilence: Float,
    val rule2MinTrailingSilence: Float,
    val rule3MinUtteranceLength: Float
) {
    DICTATION(
        displayName = "听写模式(快切)",
        rule1MinTrailingSilence = 1.6f,
        rule2MinTrailingSilence = 0.9f,
        rule3MinUtteranceLength = 20.0f
    ),
    BALANCED(
        displayName = "默认平衡",
        rule1MinTrailingSilence = 2.4f,
        rule2MinTrailingSilence = 1.2f,
        rule3MinUtteranceLength = 20.0f
    ),
    MEETING(
        displayName = "会议记录(防误切)",
        rule1MinTrailingSilence = 2.4f,
        rule2MinTrailingSilence = 1.8f,
        rule3MinUtteranceLength = 22.0f
    ),
    NOISY(
        displayName = "机务/高噪",
        rule1MinTrailingSilence = 2.6f,
        rule2MinTrailingSilence = 1.5f,
        rule3MinUtteranceLength = 18.0f
    );

    fun next(): EndpointPreset {
        val values = entries
        return values[(ordinal + 1) % values.size]
    }
}

/**
 * 阶段 5：设备性能档位与默认推理策略
 * 遵循"移动端 3~4 线程不默认开启，仅在实测有收益时使用"原则，默认最高 2 线程。
 */
enum class DeviceTier(val label: String) {
    LOW("低端设备"),
    MID("中端设备"),
    HIGH("高端设备")
}

data class EngineStrategy(
    val deviceTier: DeviceTier,
    val asrThreads: Int,
    val enablePunctuation: Boolean,
    val enableSpeakerId: Boolean,
    val useStaticHotwords: Boolean = true,
    val useLm: Boolean = true,
    val lmScale: Float = 0.30f,
    val defaultHotwordsScore: Float = 2.0f,
    val endpointPreset: EndpointPreset = EndpointPreset.BALANCED
)

object DeviceProfile {
    fun detectStrategy(context: Context): EngineStrategy {
        val cores = Runtime.getRuntime().availableProcessors()
        val totalMemBytes = try {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
            val memInfo = ActivityManager.MemoryInfo()
            am?.getMemoryInfo(memInfo)
            memInfo.totalMem
        } catch (_: Exception) {
            4L * 1024L * 1024L * 1024L
        }
        val totalMemGb = totalMemBytes / (1024.0 * 1024.0 * 1024.0)

        return when {
            totalMemGb < 3.2 || cores <= 4 -> EngineStrategy(
                deviceTier = DeviceTier.LOW,
                asrThreads = 1,
                enablePunctuation = true,
                enableSpeakerId = false
            )
            totalMemGb < 6.2 -> EngineStrategy(
                deviceTier = DeviceTier.MID,
                asrThreads = 2,
                enablePunctuation = true,
                enableSpeakerId = true
            )
            else -> EngineStrategy(
                deviceTier = DeviceTier.HIGH,
                asrThreads = 2, // 移动端大小核调度下，默认 2 线程最稳，3~4 线程需按实测切换
                enablePunctuation = true,
                enableSpeakerId = true
            )
        }
    }
}
