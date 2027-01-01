package com.example.asr.engine

import android.content.Context
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.security.MessageDigest

object AsrModelCopier {
    private const val TAG = "AsrModelCopier"
    private const val ASR_DIR = "asr"
    private const val BUFFER_SIZE = 64 * 1024

    val REQUIRED_MODEL_FILES = listOf(
        "encoder.int8.onnx",
        "decoder.onnx",
        "joiner.int8.onnx",
        "tokens.txt"
    )

    val OPTIONAL_FILES = listOf(
        "domain_3gram.bin",
        "hotwords.txt",
        "punct_model.int8.onnx",
        "speaker.onnx"
    )

    private val ALWAYS_VERIFY_ASSET_CHANGE = setOf(
        "hotwords.txt",
        "domain_3gram.bin",
        "tokens.txt"
    )

    /**
     * 将 assets/asr/ 目录下的模型与资源文件安全复制到 App 私有目录 filesDir/asr/。
     * 第 5 节稳定性改进：
     * - 写入 `.tmp` 临时文件，完成后执行原子重命名；
     * - 记录并校验文件大小与 SHA-256 摘要，防止中断残留或损坏文件被误用。
     */
    suspend fun copyModelsIfNecessary(context: Context): String = withContext(Dispatchers.IO) {
        val targetDir = File(context.filesDir, ASR_DIR)
        if (!targetDir.exists()) {
            targetDir.mkdirs()
        }

        cleanupTempFiles(targetDir)

        val allFiles = REQUIRED_MODEL_FILES + OPTIONAL_FILES
        val missingRequired = mutableListOf<String>()

        for (fileName in allFiles) {
            val destFile = File(targetDir, fileName)
            val metaFile = File(targetDir, "$fileName.meta")
            val assetPath = "$ASR_DIR/$fileName"
            val isRequired = REQUIRED_MODEL_FILES.contains(fileName)

            try {
                val needCopy = shouldCopyFile(context, assetPath, fileName, destFile, metaFile, isRequired)
                if (needCopy) {
                    copyAtomicallyWithVerify(context, assetPath, destFile, metaFile)
                }
            } catch (e: Exception) {
                if (isRequired) {
                    Log.e(TAG, "Required asset error: $assetPath (${e.message})")
                    if (!destFile.exists() || destFile.length() == 0L) {
                        missingRequired.add(fileName)
                    }
                } else {
                    Log.i(TAG, "Optional asset skipped ($assetPath): ${e.message}")
                }
            }
        }

        if (missingRequired.isNotEmpty()) {
            val msg = "缺少必需的声学模型文件: ${missingRequired.joinToString(", ")}。\n" +
                "请将预训练模型文件放入 app/src/main/assets/asr/ 目录中。"
            Log.e(TAG, msg)
            throw IllegalStateException(msg)
        }

        return@withContext targetDir.absolutePath
    }

    private fun shouldCopyFile(
        context: Context,
        assetPath: String,
        fileName: String,
        destFile: File,
        metaFile: File,
        isRequired: Boolean
    ): Boolean {
        if (!destFile.exists() || destFile.length() == 0L) {
            return true
        }

        val meta = readMeta(metaFile)
        if (meta == null) {
            Log.w(TAG, "Missing integrity metadata for $fileName, re-copying cleanly.")
            return true
        }

        val (expectedSize, expectedSha256) = meta
        if (destFile.length() != expectedSize) {
            Log.w(TAG, "Size mismatch for $fileName (actual=${destFile.length()}, expected=$expectedSize), re-copying.")
            return true
        }

        // 对于小尺寸配置文件/字典，直接对比 APK 内资产 SHA-256，确保更新 APK 后立即同步
        if (ALWAYS_VERIFY_ASSET_CHANGE.contains(fileName)) {
            val assetHash = context.assets.open(assetPath).use { computeSha256(it).second }
            if (assetHash != expectedSha256) {
                Log.i(TAG, "Asset $fileName content changed (SHA-256 mismatch), updating...")
                return true
            }
        }

        // 对必需模型做本地文件 SHA-256 完整性校验，防止磁盘损坏
        if (isRequired) {
            val localHash = FileInputStream(destFile).use { computeSha256(it).second }
            if (localHash != expectedSha256) {
                Log.e(TAG, "Local file $fileName corrupted (SHA-256 mismatch), restoring from assets...")
                return true
            }
        }

        return false
    }

    private fun copyAtomicallyWithVerify(
        context: Context,
        assetPath: String,
        destFile: File,
        metaFile: File
    ) {
        val tempFile = File(destFile.parentFile, "${destFile.name}.${System.nanoTime()}.tmp")
        try {
            val (size, sha256) = context.assets.open(assetPath).use { input ->
                FileOutputStream(tempFile).use { output ->
                    copyAndHash(input, output)
                }
            }

            if (size <= 0L) {
                throw IllegalStateException("Copied asset $assetPath is empty")
            }

            if (destFile.exists() && !destFile.delete()) {
                Log.w(TAG, "Failed to delete existing ${destFile.name} before atomic replace")
            }

            if (!tempFile.renameTo(destFile)) {
                // 部分文件系统跨目录或占用时回退覆盖写入并清理临时文件
                FileInputStream(tempFile).use { input ->
                    FileOutputStream(destFile).use { output ->
                        input.copyTo(output, BUFFER_SIZE)
                    }
                }
                tempFile.delete()
            }

            writeMeta(metaFile, size, sha256)
            Log.i(TAG, "Atomically deployed $assetPath -> ${destFile.name} ($size bytes, sha256=${sha256.take(12)}...)")
        } catch (e: Exception) {
            if (tempFile.exists()) {
                tempFile.delete()
            }
            throw e
        }
    }

    private fun copyAndHash(input: InputStream, output: FileOutputStream): Pair<Long, String> {
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(BUFFER_SIZE)
        var totalBytes = 0L
        while (true) {
            val read = input.read(buffer)
            if (read <= 0) break
            output.write(buffer, 0, read)
            digest.update(buffer, 0, read)
            totalBytes += read
        }
        output.fd.sync()
        return totalBytes to digest.digest().toHex()
    }

    private fun computeSha256(input: InputStream): Pair<Long, String> {
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(BUFFER_SIZE)
        var totalBytes = 0L
        while (true) {
            val read = input.read(buffer)
            if (read <= 0) break
            digest.update(buffer, 0, read)
            totalBytes += read
        }
        return totalBytes to digest.digest().toHex()
    }

    private fun readMeta(metaFile: File): Pair<Long, String>? {
        if (!metaFile.exists()) return null
        return try {
            val parts = metaFile.readText(Charsets.UTF_8).trim().split(':')
            if (parts.size != 2) return null
            val size = parts[0].toLongOrNull() ?: return null
            val sha = parts[1].trim()
            if (sha.length != 64) null else size to sha
        } catch (_: Exception) {
            null
        }
    }

    private fun writeMeta(metaFile: File, size: Long, sha256: String) {
        val tempMeta = File(metaFile.parentFile, "${metaFile.name}.tmp")
        tempMeta.writeText("$size:$sha256", Charsets.UTF_8)
        if (metaFile.exists()) {
            metaFile.delete()
        }
        if (!tempMeta.renameTo(metaFile)) {
            metaFile.writeText("$size:$sha256", Charsets.UTF_8)
            tempMeta.delete()
        }
    }

    private fun cleanupTempFiles(targetDir: File) {
        targetDir.listFiles { file -> file.name.endsWith(".tmp") }?.forEach { tmp ->
            Log.w(TAG, "Cleaning up stale temp file: ${tmp.name}")
            tmp.delete()
        }
    }

    private fun ByteArray.toHex(): String =
        joinToString("") { "%02x".format(it) }
}
