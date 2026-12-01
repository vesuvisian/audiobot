package com.audiobot.app

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Checkbox
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat

class MainActivity : ComponentActivity() {
    private val vm: AudiobotViewModel by viewModels()

    private val micPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { /* no-op; user can retry hold */ }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        ensureMicPermission()
        vm.refreshModels()
        setContent {
            MaterialTheme {
                Surface(modifier = Modifier.fillMaxSize()) {
                    AudiobotScreen(
                        state = vm.state,
                        onChat = vm::setChat,
                        onTts = vm::setTts,
                        onPress = {
                            ensureMicPermission()
                            vm.onPress()
                        },
                        onRelease = vm::onRelease,
                    )
                }
            }
        }
    }

    private fun ensureMicPermission() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED
        ) {
            micPermission.launch(Manifest.permission.RECORD_AUDIO)
        }
    }
}

@Composable
private fun AudiobotScreen(
    state: UiState,
    onChat: (Boolean) -> Unit,
    onTts: (Boolean) -> Unit,
    onPress: () -> Unit,
    onRelease: () -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xFF0E1116))
            .padding(24.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        Text(
            text = "audiobot",
            style = MaterialTheme.typography.headlineLarge,
            color = Color(0xFFE8EEF7),
            fontFamily = FontFamily.Serif,
        )
        Text(
            text = "Hold to talk · local Whisper / Llama / Kokoro",
            color = Color(0xFF9AA7B8),
        )
        Text(text = "status: ${state.status}", color = Color(0xFFCBD5E1))
        state.error?.let { err ->
            val shown = if (err.length > 280) err.take(277) + "…" else err
            Text(text = shown, color = Color(0xFFF87171))
        }

        Row(verticalAlignment = Alignment.CenterVertically) {
            Checkbox(
                checked = state.enableChat,
                onCheckedChange = onChat,
                enabled = state.chatAllowed,
            )
            Text(text = "Chat", color = Color(0xFFE8EEF7))
            Checkbox(checked = state.enableTts, onCheckedChange = onTts)
            Text(text = "TTS", color = Color(0xFFE8EEF7))
        }

        Text(
            text = "models: ${if (state.modelsReady) "whisper ok" else "missing under filesDir/models"}",
            color = Color(0xFF9AA7B8),
        )

        Text(
            text = "user: ${state.transcript}",
            color = Color(0xFFE8EEF7),
            modifier = Modifier.fillMaxWidth(),
        )
        Text(
            text = "assistant: ${state.reply}",
            color = Color(0xFFA7F3D0),
            modifier = Modifier.fillMaxWidth(),
        )

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f),
            verticalArrangement = Arrangement.Center,
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            val fill = if (state.holding) Color(0xFFEF4444) else Color(0xFF2563EB)
            Text(
                text = if (state.holding) "release" else "hold",
                color = Color.White,
                modifier = Modifier
                    .size(160.dp)
                    .background(fill, CircleShape)
                    .pointerInput(Unit) {
                        detectTapGestures(
                            onPress = {
                                onPress()
                                tryAwaitRelease()
                                onRelease()
                            },
                        )
                    }
                    .padding(48.dp),
            )
        }
    }
}
