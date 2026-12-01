package com.audiobot.app

import android.content.Context
import java.io.File

/**
 * On-device model directories under app filesDir. Weights are downloaded by the user /
 * first-run helpers — not bundled in the APK.
 *
 * Expected layout (same as desktop README):
 *   filesDir/models/{stem}.cfg, {stem}-tokenizer.json, {stem}-f16.bpk
 *   filesDir/models/chat/model.safetensors
 *   filesDir/models/tts/kokoro-v1.0.bpk, voices-v1.0.bin, vocab.json
 *   (ONNX is not required at runtime or for cargo builds with --features tts)
 */
class ModelStore(context: Context) {
    val root: File = File(context.filesDir, "models").also { it.mkdirs() }
    val chatDir: File = File(root, "chat").also { it.mkdirs() }
    val ttsDir: File = File(root, "tts").also { it.mkdirs() }

    fun whisperReady(stem: String = "base.en"): Boolean {
        val cfg = File(root, "$stem.cfg")
        val tok = File(root, "$stem-tokenizer.json")
        val f16 = File(root, "$stem-f16.bpk")
        val f32 = File(root, "$stem.bpk")
        return cfg.isFile && tok.isFile && (f16.isFile || f32.isFile)
    }

    fun chatReady(): Boolean =
        File(chatDir, "model.safetensors").isFile || File(chatDir, "model.bpk").isFile

    fun ttsReady(): Boolean =
        File(ttsDir, "kokoro-v1.0.bpk").isFile &&
            File(ttsDir, "voices-v1.0.bin").isFile &&
            File(ttsDir, "vocab.json").isFile

    /** Phone is large enough for Llama 3.2 1B f16 in principle (independent of current free RAM). */
    fun deviceSupportsChat(context: Context): Boolean {
        val (_, total) = memoryHintGb(context)
        return total >= 5.5 && chatReady()
    }

    /**
     * Headroom for a *fresh* chat weight load. After chat is resident (~2GB), availMem will
     * sit well below this — do not use this to disable an already-enabled chat toggle.
     */
    fun hasHeadroomToLoadChat(context: Context): Boolean {
        val (avail, total) = memoryHintGb(context)
        return total >= 5.5 && avail >= 2.0
    }

    fun memoryHintGb(context: Context): Pair<Double, Double> {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as android.app.ActivityManager
        val info = android.app.ActivityManager.MemoryInfo()
        am.getMemoryInfo(info)
        val avail = info.availMem.toDouble() / (1024.0 * 1024.0 * 1024.0)
        val total = info.totalMem.toDouble() / (1024.0 * 1024.0 * 1024.0)
        return avail to total
    }
}
