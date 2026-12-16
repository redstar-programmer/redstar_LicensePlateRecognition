package redstar.plate.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import kotlin.math.max
import kotlin.math.min

/**
 * 영상 프레임과 번호판 상자. 두 손가락으로 확대, 확대 중 한 손가락으로 이동.
 * 짧게 누르면 그 위치를 알려 주고(번호판 선택), 길게 누른 채 끌면 상자를 직접 그린다.
 */
class FrameView(context: Context) : View(context) {
    class Mark(val box: IntArray, val text: String, val selected: Boolean, val done: Boolean)

    var bitmap: Bitmap? = null
        set(value) { val first = field == null || value == null || field!!.width != value.width; field = value; if (first) resetZoom(); invalidate() }
    var marks: List<Mark> = emptyList()
        set(value) { field = value; invalidate() }
    /** 직접 지정했거나 고른 상자 */
    var box: IntArray? = null
        set(value) { field = value; invalidate() }
    var boxText: String = ""
        set(value) { field = value; invalidate() }

    var onTap: ((Float, Float) -> Unit)? = null
    var onBoxDrawn: ((IntArray) -> Unit)? = null

    private val density = resources.displayMetrics.density
    private var zoom = 1f
    private var panX = 0f
    private var panY = 0f
    private var drawing: FloatArray? = null  // 그리는 중 상자 [x0,y0,x1,y1] 영상 좌표

    private val paintImage = Paint(Paint.FILTER_BITMAP_FLAG)
    private val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 2 * density }
    private val label = Paint(Paint.ANTI_ALIAS_FLAG).apply { textSize = 13 * density; isFakeBoldText = true }
    private val labelBg = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(215, 11, 18, 32) }
    private val hint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(226, 232, 240); textSize = 16 * density; textAlign = Paint.Align.CENTER; isFakeBoldText = true }
    private val hintSmall = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(100, 116, 139); textSize = 12.5f * density; textAlign = Paint.Align.CENTER }

    private fun base(): Float {
        val b = bitmap ?: return 1f
        return min(width.toFloat() / b.width, height.toFloat() / b.height)
    }

    private fun matrix(): Matrix {
        val b = bitmap ?: return Matrix()
        val s = base() * zoom
        val m = Matrix()
        m.postScale(s, s)
        m.postTranslate((width - b.width * s) / 2 + panX, (height - b.height * s) / 2 + panY)
        return m
    }

    private fun toImage(x: Float, y: Float): FloatArray {
        val inv = Matrix()
        matrix().invert(inv)
        return floatArrayOf(x, y).also { inv.mapPoints(it) }
    }

    fun resetZoom() { zoom = 1f; panX = 0f; panY = 0f; invalidate() }

    /** 영상의 상자가 보이게 확대 위치를 옮긴다(확대 중일 때만). */
    fun reveal(b: IntArray) {
        if (zoom <= 1.01f || bitmap == null) return
        val bm = bitmap!!
        val s = base() * zoom
        panX = -((b[0] + b[2] / 2f) - bm.width / 2f) * s
        panY = -((b[1] + b[3] / 2f) - bm.height / 2f) * s
        clampPan()
        invalidate()
    }

    private fun clampPan() {
        val b = bitmap ?: return
        val s = base() * zoom
        val mx = max(0f, (b.width * s - width) / 2)
        val my = max(0f, (b.height * s - height) / 2)
        panX = panX.coerceIn(-mx, mx)
        panY = panY.coerceIn(-my, my)
    }

    private val scaler = ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        override fun onScale(d: ScaleGestureDetector): Boolean {
            val old = zoom
            zoom = (zoom * d.scaleFactor).coerceIn(1f, 12f)
            // 두 손가락 가운데를 기준으로 확대
            val cx = d.focusX - width / 2f
            val cy = d.focusY - height / 2f
            val k = zoom / old
            panX = cx - (cx - panX) * k
            panY = cy - (cy - panY) * k
            clampPan()
            invalidate()
            return true
        }
    })

    private val gestures = GestureDetector(context, object : GestureDetector.SimpleOnGestureListener() {
        override fun onDown(e: MotionEvent) = true
        override fun onSingleTapUp(e: MotionEvent): Boolean {
            if (bitmap == null) return false
            val p = toImage(e.x, e.y)
            onTap?.invoke(p[0], p[1])
            return true
        }
        override fun onDoubleTap(e: MotionEvent): Boolean {
            if (zoom > 1.01f) resetZoom() else {
                zoom = 3f
                panX = -(e.x - width / 2f) * 2f
                panY = -(e.y - height / 2f) * 2f
                clampPan(); invalidate()
            }
            return true
        }
        override fun onScroll(e1: MotionEvent?, e2: MotionEvent, dx: Float, dy: Float): Boolean {
            if (drawing != null || zoom <= 1.01f) return false
            panX -= dx; panY -= dy
            clampPan(); invalidate()
            return true
        }
        override fun onLongPress(e: MotionEvent) {
            if (bitmap == null) return
            val p = toImage(e.x, e.y)
            drawing = floatArrayOf(p[0], p[1], p[0], p[1])
            performHapticFeedback(HAPTIC_FEEDBACK_ENABLED)
            invalidate()
        }
    })

    override fun onTouchEvent(e: MotionEvent): Boolean {
        val d = drawing
        if (d != null) {
            val p = toImage(e.x, e.y)
            d[2] = p[0]; d[3] = p[1]
            if (e.actionMasked == MotionEvent.ACTION_UP || e.actionMasked == MotionEvent.ACTION_CANCEL) {
                drawing = null
                val b = bitmap
                if (b != null && e.actionMasked == MotionEvent.ACTION_UP) {
                    val x0 = min(d[0], d[2]).coerceIn(0f, b.width - 1f)
                    val y0 = min(d[1], d[3]).coerceIn(0f, b.height - 1f)
                    val x1 = max(d[0], d[2]).coerceIn(0f, b.width.toFloat())
                    val y1 = max(d[1], d[3]).coerceIn(0f, b.height.toFloat())
                    if (x1 - x0 >= 18 && y1 - y0 >= 7) onBoxDrawn?.invoke(intArrayOf(x0.toInt(), y0.toInt(), (x1 - x0).toInt(), (y1 - y0).toInt()))
                }
            }
            invalidate()
            return true
        }
        scaler.onTouchEvent(e)
        if (!scaler.isInProgress) gestures.onTouchEvent(e)
        parent?.requestDisallowInterceptTouchEvent(zoom > 1.01f)
        return true
    }

    override fun onSizeChanged(w: Int, h: Int, ow: Int, oh: Int) { clampPan() }

    override fun onDraw(canvas: Canvas) {
        canvas.drawColor(Color.rgb(11, 18, 32))
        val b = bitmap
        if (b == null) {
            canvas.drawText("블랙박스 영상을 열어 주세요", width / 2f, height / 2f - 4 * density, hint)
            canvas.drawText("위의 '영상 열기' 또는 파일 앱에서 공유", width / 2f, height / 2f + 18 * density, hintSmall)
            return
        }
        val m = matrix()
        canvas.drawBitmap(b, m, paintImage)
        fun rect(bx: IntArray): RectF = RectF(bx[0].toFloat(), bx[1].toFloat(), (bx[0] + bx[2]).toFloat(), (bx[1] + bx[3]).toFloat()).also { m.mapRect(it) }
        fun tag(r: RectF, text: String, color: Int) {
            if (text.isEmpty()) return
            label.color = color
            val w = label.measureText(text) + 8 * density
            val h = label.textSize + 6 * density
            val top = if (r.top - h > 0) r.top - h else r.bottom
            val gap = 3 * density
            val y = if (top < r.top) top - gap else top + gap
            canvas.drawRoundRect(r.left, y, r.left + w, y + h, 4 * density, 4 * density, labelBg)
            canvas.drawText(text, r.left + 4 * density, y + h - 4.5f * density, label)
        }
        for (mk in marks) {
            val c = when { mk.selected -> Color.rgb(250, 204, 21); mk.done -> Color.rgb(45, 212, 191); else -> Color.rgb(148, 163, 184) }
            stroke.color = c
            val r = rect(mk.box)
            canvas.drawRoundRect(r, 3 * density, 3 * density, stroke)
            tag(r, mk.text, c)
        }
        box?.let {
            stroke.color = Color.rgb(239, 68, 68)
            val r = rect(it)
            canvas.drawRect(r, stroke)
            tag(r, boxText, Color.rgb(254, 202, 202))
        }
        drawing?.let { d ->
            stroke.color = Color.rgb(239, 68, 68)
            val r = RectF(min(d[0], d[2]), min(d[1], d[3]), max(d[0], d[2]), max(d[1], d[3]))
            m.mapRect(r)
            canvas.drawRect(r, stroke)
        }
    }
}
