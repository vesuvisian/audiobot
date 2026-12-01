package com.audiobot.app

import android.app.Application
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.audiobot_core.Session
import uniffi.audiobot_core.SessionConfig
import uniffi.audiobot_core.StatusListener

data class UiState(
    val status: String = "idle",
    val transcript: String = "",
    val reply: String = "",
    val enableChat: Boolean = false,
    val enableTts: Boolean = false,
    val modelsReady: Boolean = false,
    /** Checkbox stays usable when the device/models support chat (not current free RAM). */
    val chatAllowed: Boolean = true,
    val error: String? = null,
    val holding: Boolean = false,
    val sessionReady: Boolean = false,
)

class AudiobotViewModel(app: Application) : AndroidViewModel(app) {
    private val store = ModelStore(app)
    private val capture = AudioCapture()
    private var session: Session? = null
    private var sessionJob: Job? = null
    private var pressJob: Job? = null

    var state by mutableStateOf(
        UiState(
            modelsReady = store.whisperReady(),
            chatAllowed = store.deviceSupportsChat(app),
        ),
    )
        private set

    fun setChat(enabled: Boolean) {
        val supported = store.deviceSupportsChat(getApplication())
        state = state.copy(chatAllowed = supported)
        if (!enabled) {
            state = state.copy(enableChat = false, sessionReady = false, error = null)
            session = null
            return
        }
        if (!supported) {
            state = state.copy(
                enableChat = false,
                error = "Chat needs Llama weights under ${store.chatDir} on a ≥6GB device.",
            )
            return
        }
        // Only gate on free RAM when starting a new load — not when chat is already on
        // (resident weights make availMem look too low and would disable the toggle).
        if (session == null && !store.hasHeadroomToLoadChat(getApplication())) {
            val (avail, total) = store.memoryHintGb(getApplication())
            state = state.copy(
                enableChat = false,
                error = "Chat needs more free RAM to load (have %.1f/%.1f GB). Close other apps and retry."
                    .format(avail, total),
            )
            return
        }
        state = state.copy(enableChat = true, sessionReady = false, error = null)
        session = null
        ensureSession()
    }

    fun setTts(enabled: Boolean) {
        state = state.copy(enableTts = enabled && store.ttsReady())
        session = null
        state = state.copy(sessionReady = false)
    }

    fun refreshModels() {
        state = state.copy(
            modelsReady = store.whisperReady(),
            chatAllowed = store.deviceSupportsChat(getApplication()),
        )
    }

    private suspend fun ensureSessionSuspend(): Boolean {
        if (session != null && state.sessionReady) return true
        // Keep chat enabled once the user turned it on. Re-checking availMem here incorrectly
        // disables the checkbox after weights are resident (~2GB).
        if (state.enableChat && session == null && !store.hasHeadroomToLoadChat(getApplication())) {
            val (avail, total) = store.memoryHintGb(getApplication())
            state = state.copy(
                status = "error",
                sessionReady = false,
                error = "Not enough free RAM to load chat (%.1f/%.1f GB). Close other apps and retry."
                    .format(avail, total),
            )
            return false
        }
        state = state.copy(
            status = if (state.enableChat) "loading-chat" else "loading",
            error = null,
            chatAllowed = store.deviceSupportsChat(getApplication()),
        )
        return try {
            val cfg = SessionConfig(
                modelDir = store.root.absolutePath,
                model = "base.en",
                language = "en",
                // Flex path: keep Whisper f32 (f16 fused kernels are CubeCL-only).
                useF16 = false,
                enableChat = state.enableChat,
                chatModelDir = store.chatDir.absolutePath,
                maxNewTokens = 128u,
                temperature = 0.3,
                topP = 0.9,
                chatSystem = null,
                enableTts = state.enableTts,
                ttsModelDir = store.ttsDir.absolutePath,
                ttsVoice = "af_heart",
                ttsSpeed = 1.0f,
            )
            val wantChat = state.enableChat
            val s = withContext(Dispatchers.Default) {
                Session(cfg)
            }
            session = s
            state = state.copy(
                status = "ready",
                sessionReady = true,
                // Preserve the user's chat toggle even if availMem is now low.
                enableChat = wantChat,
                chatAllowed = store.deviceSupportsChat(getApplication()),
            )
            true
        } catch (t: Throwable) {
            state = state.copy(
                status = "error",
                sessionReady = false,
                error = t.message ?: t.toString(),
                chatAllowed = store.deviceSupportsChat(getApplication()),
            )
            false
        }
    }

    fun ensureSession() {
        if (session != null && state.sessionReady) return
        if (sessionJob?.isActive == true) return
        sessionJob = viewModelScope.launch { ensureSessionSuspend() }
    }

    fun onPress() {
        if (!state.modelsReady) {
            state = state.copy(error = "Place Whisper models under ${store.root}")
            return
        }
        if (pressJob?.isActive == true) return
        pressJob = viewModelScope.launch {
            try {
                // Await in-flight session load from the Chat checkbox instead of starting a peer.
                sessionJob?.join()
                if (!ensureSessionSuspend()) return@launch
                capture.start()
                state = state.copy(holding = true, status = "recording", error = null)
            } catch (t: Throwable) {
                state = state.copy(error = t.message ?: t.toString(), holding = false)
            }
        }
    }

    fun onRelease() {
        viewModelScope.launch {
            // Wait for onPress to finish starting capture (hold gestures can release early).
            pressJob?.join()
            if (!capture.isRecording()) {
                if (state.holding) {
                    state = state.copy(holding = false)
                }
                return@launch
            }
            state = state.copy(holding = false, status = "processing", reply = "")
            val (pcm, rate) = withContext(Dispatchers.Default) { capture.stop() }
            val s = session
            if (s == null) {
                state = state.copy(
                    status = "error",
                    error = state.error ?: "session not ready",
                )
                return@launch
            }
            val player = StreamingAudioPlayer()
            try {
                val listener = object : StatusListener {
                    override fun onStatus(status: String) {
                        state = state.copy(status = status)
                    }

                    override fun onTranscript(text: String) {
                        state = state.copy(transcript = text)
                    }

                    override fun onAssistantText(text: String) {
                        val prev = state.reply
                        val next = if (prev.isEmpty()) text else "$prev $text"
                        state = state.copy(reply = next)
                    }

                    override fun onTtsPcm(pcmF32: List<Float>, sampleRate: UInt) {
                        if (pcmF32.isEmpty()) return
                        player.push(pcmF32.toFloatArray(), sampleRate.toInt())
                    }
                }
                val result = withContext(Dispatchers.Default) {
                    s.processUtteranceFfi(pcm.toList(), rate.toUInt(), listener)
                }
                withContext(Dispatchers.Default) { player.finish() }
                state = state.copy(
                    transcript = result.transcript.ifEmpty { state.transcript },
                    reply = result.assistantReply.ifEmpty { state.reply },
                    status = "ready",
                    enableChat = state.enableChat,
                    chatAllowed = store.deviceSupportsChat(getApplication()),
                )
            } catch (t: Throwable) {
                withContext(Dispatchers.Default) { player.finish() }
                state = state.copy(
                    status = "error",
                    error = t.message ?: t.toString(),
                    chatAllowed = store.deviceSupportsChat(getApplication()),
                )
            }
        }
    }
}
