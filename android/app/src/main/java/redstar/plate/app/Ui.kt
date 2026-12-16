package redstar.plate.app

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.LinearLayout
import android.widget.TextView

/** 화면 색. 위쪽(앱 바·영상)은 어두운 플레이어, 아래쪽 조작·결과는 밝은 카드. */
object C {
    const val BG = 0xFFF1F5F9.toInt()
    const val SURFACE = 0xFFFFFFFF.toInt()
    const val OUTLINE = 0xFFE2E8F0.toInt()
    const val INK = 0xFF0F172A.toInt()
    const val MUTED = 0xFF64748B.toInt()
    const val SUBTLE = 0xFF94A3B8.toInt()
    const val PRIMARY = 0xFF0F766E.toInt()
    const val PRIMARY_SOFT = 0xFFE3F2EF.toInt()
    const val ON_SOFT = 0xFF115E59.toInt()
    const val ACCENT = 0xFF2DD4BF.toInt()
    const val DARK = 0xFF0B1220.toInt()
    const val DARK_2 = 0xFF1C2638.toInt()
    const val DARK_LINE = 0xFF334155.toInt()
    const val DARK_TEXT = 0xFFE2E8F0.toInt()
    const val DARK_MUTED = 0xFF8B98AD.toInt()
    const val STOP = 0xFF334155.toInt()
    const val DANGER = 0xFFB91C1C.toInt()
    const val WARN_SOFT = 0xFFFEF3C7.toInt()
    const val WARN = 0xFF92400E.toInt()
}

object ColorUtils {
    fun withAlpha(color: Int, alpha: Double) = ((alpha.coerceIn(0.0, 1.0) * 255).toInt() shl 24) or (color and 0xFFFFFF)
}

val MEDIUM: Typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
val BOLD: Typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)

enum class Kind { FILLED, TONAL, OUTLINED, DARK, GHOST_DARK, STOP }

/** 코드로 만드는 화면의 공통 부품 */
class Ui(private val context: Context) {
    val dp = context.resources.displayMetrics.density
    fun px(v: Number) = (v.toFloat() * dp).toInt()

    fun shape(color: Int, radius: Number, stroke: Int = 0, strokeWidth: Number = 1) = GradientDrawable().apply {
        setColor(color)
        cornerRadius = radius.toFloat() * dp
        if (stroke != 0) setStroke(px(strokeWidth).coerceAtLeast(1), stroke)
    }

    private fun ripple(base: Drawable, color: Int) = RippleDrawable(ColorStateList.valueOf(color), base, null)

    fun text(s: String = "", size: Number = 13, color: Int = C.INK, face: Typeface? = null) = TextView(context).apply {
        text = s
        textSize = size.toFloat()
        setTextColor(color)
        if (face != null) typeface = face
        setLineSpacing(0f, 1.15f)
    }

    fun style(v: TextView, kind: Kind, radius: Number = 12) {
        val r = radius
        val (bg, fg, rp) = when (kind) {
            Kind.FILLED -> Triple(shape(C.PRIMARY, r), Color.WHITE, 0x40FFFFFF)
            Kind.TONAL -> Triple(shape(C.PRIMARY_SOFT, r), C.ON_SOFT, 0x260F766E)
            Kind.OUTLINED -> Triple(shape(C.SURFACE, r, C.OUTLINE), C.INK, 0x1A0F172A)
            Kind.DARK -> Triple(shape(C.DARK_2, r), C.DARK_TEXT, 0x33FFFFFF)
            Kind.GHOST_DARK -> Triple(shape(Color.TRANSPARENT, r, C.DARK_LINE), C.DARK_TEXT, 0x33FFFFFF)
            Kind.STOP -> Triple(shape(C.STOP, r), Color.WHITE, 0x40FFFFFF)
        }
        v.background = ripple(bg, rp)
        v.setTextColor(fg)
    }

    fun button(label: String, kind: Kind, small: Boolean = false, onClick: () -> Unit) = TextView(context).apply {
        text = label
        gravity = Gravity.CENTER
        textSize = if (small) 13f else 14.5f
        typeface = MEDIUM
        maxLines = 1
        val h = if (small) 7 else 11
        setPadding(px(if (small) 8 else 14), px(h), px(if (small) 8 else 14), px(h))
        minHeight = px(if (small) 36 else 46)
        isClickable = true; isFocusable = true
        style(this, kind, if (small) 10 else 12)
        setOnClickListener { onClick() }
    }

    fun card(padding: Number = 14) = LinearLayout(context).apply {
        orientation = LinearLayout.VERTICAL
        background = shape(C.SURFACE, 16, C.OUTLINE)
        val p = px(padding)
        setPadding(p, p, p, p)
    }

    /** 한국 번호판처럼 흰 바탕에 테두리를 두른 번호. 예비 판독은 흐리게. */
    fun plate(s: String, size: Number = 16, final: Boolean = true) = TextView(context).apply {
        text = s
        textSize = size.toFloat()
        typeface = BOLD
        letterSpacing = .06f
        maxLines = 1
        val k = size.toFloat() / 16f
        setPadding(px(10 * k), px(2.5 * k), px(10 * k), px(3 * k))
        tag = k
        stylePlate(this, final)
    }

    fun stylePlate(v: TextView, final: Boolean) {
        val k = v.tag as? Float ?: 1f
        v.setTextColor(if (final) C.INK else C.SUBTLE)
        v.background = shape(Color.WHITE, 6 * k, if (final) C.INK else C.OUTLINE, 1.4 * k)
    }

    fun row(vararg views: View, gap: Number = 8, weights: Boolean = false) = LinearLayout(context).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        for ((k, v) in views.withIndex()) addView(v, LinearLayout.LayoutParams(
            if (weights) 0 else ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, if (weights) 1f else 0f
        ).apply { if (k > 0) marginStart = px(gap) })
    }

    fun spacer() = View(context)
}

fun View.on(enabled: Boolean) {
    isEnabled = enabled
    alpha = if (enabled) 1f else .4f
}

fun lp(w: Int, h: Int, weight: Float = 0f, top: Int = 0, bottom: Int = 0, start: Int = 0, end: Int = 0) =
    LinearLayout.LayoutParams(w, h, weight).apply { topMargin = top; bottomMargin = bottom; marginStart = start; marginEnd = end }

const val MW = ViewGroup.LayoutParams.MATCH_PARENT
const val WC = ViewGroup.LayoutParams.WRAP_CONTENT

/** 둘 이상 중 하나를 고르는 알약 모양 선택(탭, 범위). */
class Segmented(ui: Ui, context: Context, labels: List<String>, selected: Int, private val onSelect: (Int) -> Unit) {
    val view = LinearLayout(context).apply {
        orientation = LinearLayout.HORIZONTAL
        background = ui.shape(0xFFE2E8F0.toInt(), 12)
        val p = ui.px(3)
        setPadding(p, p, p, p)
    }
    private val items = labels.mapIndexed { k, s ->
        ui.text(s, 13.5, C.MUTED, MEDIUM).apply {
            gravity = Gravity.CENTER
            maxLines = 1
            setPadding(ui.px(6), ui.px(7), ui.px(6), ui.px(7))
            setOnClickListener { select(k); onSelect(k) }
        }.also { view.addView(it, LinearLayout.LayoutParams(0, WC, 1f)) }
    }
    private val on = ui.shape(Color.WHITE, 9)
    var index = selected
        private set

    init { select(selected) }

    fun select(k: Int) {
        index = k
        for ((i, t) in items.withIndex()) {
            t.background = if (i == k) on.constantState!!.newDrawable().mutate() else null
            t.setTextColor(if (i == k) C.INK else C.MUTED)
            if (i == k) t.elevation = 1f else t.elevation = 0f
        }
    }

    fun label(k: Int, s: String) { items[k].text = s }
}
