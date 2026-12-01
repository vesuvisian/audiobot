package com.audiobot.app

import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import kotlin.concurrent.thread

/**
 * Hold-to-talk capture via [AudioRecord]. Buffers mono float PCM at the device rate.
 */
class AudioCapture(
    private val sampleRate: Int = 16_000,
) {
    @Volatile
    private var recording = false
    private var thread: Thread? = null
    private val lock = Any()
    private val buffer = ArrayList<Float>()

    fun start() {
        synchronized(lock) {
            if (recording) return
            buffer.clear()
            recording = true
        }
        val minBuf = AudioRecord.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        val recorder = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            minBuf * 2,
        )
        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            recording = false
            throw IllegalStateException("AudioRecord failed to initialize")
        }
        recorder.startRecording()
        thread = thread(name = "audiobot-capture") {
            val shortBuf = ShortArray(minBuf)
            try {
                while (recording) {
                    val n = recorder.read(shortBuf, 0, shortBuf.size)
                    if (n > 0) {
                        synchronized(lock) {
                            for (i in 0 until n) {
                                buffer.add(shortBuf[i] / 32768.0f)
                            }
                        }
                    }
                }
            } finally {
                runCatching {
                    recorder.stop()
                    recorder.release()
                }
            }
        }
    }

    fun stop(): Pair<FloatArray, Int> {
        recording = false
        thread?.join(2_000)
        thread = null
        val samples = synchronized(lock) {
            buffer.toFloatArray().also { buffer.clear() }
        }
        return samples to sampleRate
    }

    fun isRecording(): Boolean = recording
}
