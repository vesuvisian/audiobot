package com.audiobot.app

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.concurrent.thread

/** Stream mono float PCM from the Rust core onto [AudioTrack]. */
class StreamingAudioPlayer {
    private data class Chunk(val samples: FloatArray, val sampleRate: Int)

    private val queue = LinkedBlockingQueue<Chunk>()
    private val finished = AtomicBoolean(false)
    private var worker: Thread? = null

    fun push(samples: FloatArray, sampleRate: Int) {
        if (samples.isEmpty()) return
        ensureStarted()
        queue.put(Chunk(samples.copyOf(), sampleRate))
    }

    fun finish() {
        finished.set(true)
        worker?.join()
        worker = null
    }

    private fun ensureStarted() {
        if (worker != null) return
        finished.set(false)
        worker = thread(name = "audiobot-playback") {
            var track: AudioTrack? = null
            val shortBuf = ShortArray(1024)
            try {
                while (true) {
                    val chunk = queue.poll(50, TimeUnit.MILLISECONDS)
                    if (chunk == null) {
                        if (finished.get() && queue.isEmpty()) break
                        continue
                    }
                    if (track == null) {
                        track = buildTrack(chunk.sampleRate)
                        track.play()
                    }
                    var offset = 0
                    while (offset < chunk.samples.size) {
                        val n = minOf(shortBuf.size, chunk.samples.size - offset)
                        for (i in 0 until n) {
                            val s = chunk.samples[offset + i].coerceIn(-1f, 1f)
                            shortBuf[i] = (s * Short.MAX_VALUE).toInt().toShort()
                        }
                        track.write(shortBuf, 0, n)
                        offset += n
                    }
                }
            } finally {
                track?.stop()
                track?.release()
            }
        }
    }

    private fun buildTrack(sampleRate: Int): AudioTrack {
        val minBuf = AudioTrack.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        return AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build(),
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setSampleRate(sampleRate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build(),
            )
            .setBufferSizeInBytes(minBuf * 2)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()
    }

    companion object {
        /** Blocking convenience for a complete buffer. */
        fun play(samples: FloatArray, sampleRate: Int) {
            if (samples.isEmpty()) return
            val player = StreamingAudioPlayer()
            player.push(samples, sampleRate)
            player.finish()
        }
    }
}

/** @deprecated Use [StreamingAudioPlayer]; kept as a thin alias for call sites. */
object AudioPlayer {
    fun play(samples: FloatArray, sampleRate: Int) =
        StreamingAudioPlayer.play(samples, sampleRate)
}
