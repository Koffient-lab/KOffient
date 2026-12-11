package dev.koffient.lab.ui

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle

/**
 * The Markdown small models actually write: **bold**, *italic* / _italic_, `code`, # headings, "- " / "* " bullets,
 * and LaTeX math in $...$, $$...$$, \(...\), \[...\] turned into readable text (see [latexToText]).
 * Anything else stays as text. Unclosed markers (a streaming answer) are printed as they are.
 */
fun markdown(src: String, codeBackground: Color): AnnotatedString = buildAnnotatedString {
    val text = displayMath(src)
    val lines = text.split('\n')
    lines.forEachIndexed { i, raw ->
        var line = raw
        val heading = Regex("^#{1,6}\\s+").find(line)
        if (heading != null) {
            withStyle(SpanStyle(fontWeight = FontWeight.SemiBold)) { inline(line.substring(heading.range.last + 1), codeBackground) }
        } else {
            val bullet = Regex("^(\\s*)[-*]\\s+").find(line)
            if (bullet != null) {
                append(bullet.groupValues[1])
                append("•  ")
                line = line.substring(bullet.range.last + 1)
            }
            inline(line, codeBackground)
        }
        if (i < lines.lastIndex) append('\n')
    }
}

/** $$...$$ and \[...\] become a line of their own, marked for [inline] with \u0001...\u0002. */
private fun displayMath(s: String): String =
    s.replace(Regex("\\$\\$(.+?)\\$\\$", RegexOption.DOT_MATCHES_ALL)) { "\n\u0001" + latexToText(it.groupValues[1].trim()) + "\u0002\n" }
        .replace(Regex("\\\\\\[(.+?)\\\\\\]", RegexOption.DOT_MATCHES_ALL)) { "\n\u0001" + latexToText(it.groupValues[1].trim()) + "\u0002\n" }
        .replace(Regex("\\\\\\((.+?)\\\\\\)")) { "\u0001" + latexToText(it.groupValues[1].trim()) + "\u0002" }
        .replace(Regex("(?<![\\\\$])\\$([^$\\n]+?)\\$")) { "\u0001" + latexToText(it.groupValues[1].trim()) + "\u0002" }
        .replace(Regex("\n{3,}"), "\n\n")

private fun AnnotatedString.Builder.inline(s: String, codeBackground: Color) {
    var i = 0
    while (i < s.length) {
        val rest = s.substring(i)
        when {
            rest.startsWith("\u0001") && rest.indexOf('\u0002') > 0 -> {
                val end = rest.indexOf('\u0002')
                withStyle(SpanStyle(fontStyle = FontStyle.Italic)) { append(rest.substring(1, end)) }
                i += end + 1
            }
            rest.startsWith("**") && rest.indexOf("**", 2) > 2 -> {
                val end = rest.indexOf("**", 2)
                withStyle(SpanStyle(fontWeight = FontWeight.SemiBold)) { inline(rest.substring(2, end), codeBackground) }
                i += end + 2
            }
            rest.startsWith("`") && rest.indexOf('`', 1) > 1 -> {
                val end = rest.indexOf('`', 1)
                withStyle(SpanStyle(fontFamily = FontFamily.Monospace, background = codeBackground)) { append(rest.substring(1, end)) }
                i += end + 1
            }
            (rest.startsWith("*") || rest.startsWith("_")) && rest.length > 2 && !rest[1].isWhitespace() &&
                rest.indexOf(rest[0], 1) > 1 -> {
                val end = rest.indexOf(rest[0], 1)
                withStyle(SpanStyle(fontStyle = FontStyle.Italic)) { append(rest.substring(1, end)) }
                i += end + 1
            }
            else -> { append(s[i]); i++ }
        }
    }
}

private val SYMBOLS = mapOf(
    "cdot" to "·", "times" to "×", "div" to "÷", "pm" to "±", "mp" to "∓", "le" to "≤", "leq" to "≤", "ge" to "≥",
    "geq" to "≥", "neq" to "≠", "ne" to "≠", "approx" to "≈", "sim" to "~", "equiv" to "≡", "infty" to "∞", "to" to "→",
    "rightarrow" to "→", "Rightarrow" to "⇒", "leftarrow" to "←", "in" to "∈", "notin" to "∉", "subset" to "⊂",
    "cup" to "∪", "cap" to "∩", "sum" to "Σ", "prod" to "Π", "int" to "∫", "partial" to "∂", "nabla" to "∇",
    "forall" to "∀", "exists" to "∃", "ldots" to "…", "cdots" to "⋯", "dots" to "…", "quad" to " ", "qquad" to "  ",
    "alpha" to "α", "beta" to "β", "gamma" to "γ", "delta" to "δ", "epsilon" to "ε", "varepsilon" to "ε", "zeta" to "ζ",
    "eta" to "η", "theta" to "θ", "lambda" to "λ", "mu" to "μ", "nu" to "ν", "xi" to "ξ", "pi" to "π", "rho" to "ρ",
    "sigma" to "σ", "tau" to "τ", "phi" to "φ", "varphi" to "φ", "chi" to "χ", "psi" to "ψ", "omega" to "ω",
    "Gamma" to "Γ", "Delta" to "Δ", "Theta" to "Θ", "Lambda" to "Λ", "Pi" to "Π", "Sigma" to "Σ", "Phi" to "Φ",
    "Omega" to "Ω", "log" to "log", "ln" to "ln", "exp" to "exp", "sin" to "sin", "cos" to "cos", "Pr" to "Pr",
    "max" to "max", "min" to "min", "lim" to "lim",
)
private const val SUP_FROM = "0123456789+-=()niknx"
private const val SUP_TO = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱᵏⁿˣ"
private const val SUB_FROM = "0123456789+-=()ikn"
private const val SUB_TO = "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ᵢₖₙ"

private fun script(s: String, from: String, to: String, mark: String): String =
    if (s.all { it in from }) s.map { to[from.indexOf(it)] }.joinToString("") else if (s.length == 1) "$mark$s" else "$mark($s)"

/** LaTeX as a small model writes it, made readable: fractions, binomials, roots, powers, indices, symbols. */
fun latexToText(src: String): String {
    var s = src.replace("\\left", "").replace("\\right", "").replace("\\,", " ").replace("\\;", " ").replace("\\!", "")
    val group = "\\{([^{}]*)\\}"
    // innermost-first, so nested fractions resolve
    repeat(6) {
        s = s.replace(Regex("\\\\(?:d|t)?frac$group$group")) { "(${it.groupValues[1]})/(${it.groupValues[2]})" }
            .replace(Regex("\\\\binom$group$group")) { "C(${it.groupValues[1]}, ${it.groupValues[2]})" }
            .replace(Regex("\\\\sqrt$group")) { "√(${it.groupValues[1]})" }
            .replace(Regex("\\\\(?:text|mathrm|mathbf|mathit|operatorname)$group")) { it.groupValues[1] }
            .replace(Regex("\\^$group")) { script(it.groupValues[1], SUP_FROM, SUP_TO, "^") }
            .replace(Regex("_$group")) { script(it.groupValues[1], SUB_FROM, SUB_TO, "_") }
    }
    s = s.replace(Regex("\\^([A-Za-z0-9])")) { script(it.groupValues[1], SUP_FROM, SUP_TO, "^") }
        .replace(Regex("_([A-Za-z0-9])")) { script(it.groupValues[1], SUB_FROM, SUB_TO, "_") }
        .replace(Regex("\\\\([A-Za-z]+)")) { SYMBOLS[it.groupValues[1]] ?: it.groupValues[1] }
        .replace("\\{", "{").replace("\\}", "}").replace("{", "").replace("}", "")
    // simple fractions of single terms need no brackets: (1)/(2) -> 1/2
    return s.replace(Regex("\\(([A-Za-z0-9.]+)\\)/\\(([A-Za-z0-9.]+)\\)")) { "${it.groupValues[1]}/${it.groupValues[2]}" }
}
