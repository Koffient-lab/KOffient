package dev.koffient.lab.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.sp

// Static fallback from seed #2E6A5A; on Android 12+ Dynamic Color (the wallpaper) replaces it.
private val Light = lightColorScheme(
    primary = Color(0xFF2E6A5A), onPrimary = Color.White,
    primaryContainer = Color(0xFFB2EEDB), onPrimaryContainer = Color(0xFF002019),
    secondaryContainer = Color(0xFFCDE8DD), onSecondaryContainer = Color(0xFF082019),
    surface = Color(0xFFF5FBF7), onSurface = Color(0xFF171D1B), onSurfaceVariant = Color(0xFF3F4945),
    surfaceContainerLow = Color(0xFFEFF5F1), surfaceContainer = Color(0xFFE9EFEB),
    surfaceContainerHigh = Color(0xFFE3EAE6), surfaceContainerHighest = Color(0xFFDEE4E0),
    outline = Color(0xFF6F7975), outlineVariant = Color(0xFFBFC9C4),
)
private val Dark = darkColorScheme(
    primary = Color(0xFF96D1BF), onPrimary = Color(0xFF00382D),
    primaryContainer = Color(0xFF0E5142), onPrimaryContainer = Color(0xFFB2EEDB),
    secondaryContainer = Color(0xFF344C44), onSecondaryContainer = Color(0xFFCDE8DD),
    surface = Color(0xFF0F1513), onSurface = Color(0xFFDEE4E0), onSurfaceVariant = Color(0xFFBFC9C4),
    surfaceContainerLow = Color(0xFF171D1B), surfaceContainer = Color(0xFF1B211F),
    surfaceContainerHigh = Color(0xFF252B29), surfaceContainerHighest = Color(0xFF303634),
    outline = Color(0xFF89938F), outlineVariant = Color(0xFF3F4945),
)

/** Numbers and function arguments only; everything else is the Material type scale (Roboto). */
val Mono = TextStyle(fontFamily = FontFamily.Monospace, fontSize = 12.sp, lineHeight = 16.sp)

@Composable
fun LabTheme(content: @Composable () -> Unit) {
    val dark = isSystemInDarkTheme()
    val ctx = LocalContext.current
    val scheme = if (dark) dynamicDarkColorScheme(ctx) else dynamicLightColorScheme(ctx)
    MaterialTheme(colorScheme = scheme.takeIf { it.primary != Color.Unspecified } ?: if (dark) Dark else Light, content = content)
}
