package redstar.plate

import org.opencv.core.CvType
import org.opencv.core.Mat
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

// 파이썬 판과 같은 결과를 내기 위한 작은 도구들. 반올림·동점 처리·중앙값을 파이썬/numpy와 똑같이 한다.

/** Python round(): 반올림은 짝수 쪽(banker's rounding). */
fun pyRound(x: Double): Int = Math.rint(x).toInt()

fun roundTo(x: Double, digits: Int): Double {
    val f = 10.0.pow(digits)
    return Math.rint(x * f) / f
}

/** collections.Counter: 넣은 순서를 기억하고, 같은 수면 먼저 넣은 것이 앞선다. */
class Counter<K> {
    val map = LinkedHashMap<K, Int>()
    fun add(key: K, n: Int = 1) { map[key] = (map[key] ?: 0) + n }
    operator fun get(key: K): Int = map[key] ?: 0
    fun total(): Int = map.values.sum()
    fun isEmpty() = map.isEmpty()
    fun mostCommon(): List<Pair<K, Int>> = map.entries.map { it.key to it.value }.sortedByDescending { it.second }
}

/** analysis_plate.winner: 최다 득표가 minimum 이상이고 단독일 때만. */
fun <K> winner(c: Counter<K>, minimum: Int = 1): K? {
    val best = c.mostCommon().take(2)
    if (best.isEmpty() || best[0].second < minimum) return null
    if (best.size > 1 && best[0].second == best[1].second) return null
    return best[0].first
}

fun median(values: List<Double>): Double {
    if (values.isEmpty()) return Double.NaN
    val s = values.sorted()
    val n = s.size
    return if (n % 2 == 1) s[n / 2] else (s[n / 2 - 1] + s[n / 2]) / 2
}

fun mean(values: List<Double>): Double = values.sum() / values.size

/** np.array_split(arange(n), k)의 구간들. */
fun arraySplit(n: Int, k: Int): List<IntRange> {
    val q = n / k
    val r = n % k
    var start = 0
    return (0 until k).map { i ->
        val size = q + if (i < r) 1 else 0
        val range = start until start + size
        start += size
        range
    }
}

private val LINE_BREAKS = setOf('\n', '\r', '\u000b', '\u000c', '\u001c', '\u001d', '\u001e', '\u0085', ' ', ' ')

/** str.splitlines() */
fun splitLines(s: String): List<String> {
    val out = ArrayList<String>()
    var start = 0
    var i = 0
    while (i < s.length) {
        val c = s[i]
        if (c in LINE_BREAKS) {
            out.add(s.substring(start, i))
            if (c == '\r' && i + 1 < s.length && s[i + 1] == '\n') i++
            start = i + 1
        }
        i++
    }
    if (start < s.length) out.add(s.substring(start))
    return out
}

/**
 * numpy 슬라이스 a[y0:y1, x0:x1] (범위 밖은 잘라냄)의 복사본.
 * OpenCV는 부분 행렬(submat)을 넘기면 Sobel·copyMakeBorder 등에서 잘린 바깥 화소까지 쓰지만,
 * 파이썬에서 numpy 슬라이스를 넘기면 독립된 영상으로 다룬다. 같은 결과를 내려고 항상 복사한다.
 */
fun Mat.slice(y0: Int, y1: Int, x0: Int, x1: Int): Mat {
    val r0 = y0.coerceIn(0, rows())
    val r1 = y1.coerceIn(r0, rows())
    val c0 = x0.coerceIn(0, cols())
    val c1 = x1.coerceIn(c0, cols())
    val view = submat(r0, r1, c0, c1)
    val copy = view.clone()
    view.release()
    return copy
}

fun Mat.bytes(): ByteArray {
    val m = if (isContinuous) this else clone()
    val out = ByteArray((m.total() * m.channels()).toInt())
    if (out.isNotEmpty()) m.get(0, 0, out)
    return out
}

fun Mat.floats(): FloatArray {
    val m = if (isContinuous) this else clone()
    val out = FloatArray((m.total() * m.channels()).toInt())
    if (out.isNotEmpty()) m.get(0, 0, out)
    return out
}

fun grayMat(rows: Int, cols: Int, data: ByteArray): Mat {
    val m = Mat(rows, cols, CvType.CV_8U)
    m.put(0, 0, data)
    return m
}

fun u8(b: Byte): Int = b.toInt() and 255

/** np.percentile(a, q) (선형 보간), 8비트 영상용. */
fun percentile(a: Mat, q: Double): Double {
    val hist = IntArray(256)
    for (b in a.bytes()) hist[u8(b)]++
    val n = a.total().toInt()
    val pos = q / 100.0 * (n - 1)
    val lo = pos.toLong()
    val frac = pos - lo
    fun nth(k: Long): Int {
        var seen = 0L
        for (v in 0..255) {
            seen += hist[v]
            if (seen > k) return v
        }
        return 255
    }
    val a0 = nth(lo).toDouble()
    val a1 = nth(min(lo + 1, (n - 1).toLong())).toDouble()
    return a0 + (a1 - a0) * frac
}

/** a[y:y+h, x:x+w] 상자 [x, y, w, h] */
typealias Box = IntArray

fun box(x: Int, y: Int, w: Int, h: Int): Box = intArrayOf(x, y, w, h)

fun clampInt(v: Int, lo: Int, hi: Int) = max(lo, min(hi, v))
