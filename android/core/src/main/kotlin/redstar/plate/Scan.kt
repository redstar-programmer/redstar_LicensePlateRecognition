package redstar.plate

import org.opencv.core.Mat
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfRect2d
import org.opencv.core.Rect2d
import org.opencv.dnn.Dnn
import org.opencv.imgproc.Imgproc
import java.util.concurrent.Executors
import java.util.concurrent.Future
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

// scan.py 대응: 영상 전체에서 번호판을 찾아 차량별(트랙)로 묶는다.

class Detection(val frame: Int, val score: Double, val box: Box)

class PlateTrack(val first: Int, val last: Int, val best: Int, val box: Box, val score: Double,
                 val hits: List<Pair<Int, Box>>, val label: String) {
    /** 상세 분석 결과(번호판 식별이 끝난 뒤 채움) */
    @Volatile var analysis: Analysis? = null
    @Volatile var state: String = "대기"
    @Volatile var error: String? = null
}

private fun starts(total: Int, size: Int, step: Int): List<Int> =
    if (total <= size) listOf(0) else (0 until total - size step step).toList() + (total - size)

/** 한 프레임에서 번호판 상자. 겹치는 타일로 나눠 검출한다. */
fun detectFrame(engine: Engine, gray: Mat, size: Int = 960, overlap: Int = 200, minScore: Double = .35): List<Pair<Double, Box>> {
    val h = gray.rows()
    val w = gray.cols()
    val boxes = ArrayList<DoubleArray>()
    val scores = ArrayList<Double>()
    for (y in starts(h, size, size - overlap)) for (x in starts(w, size, size - overlap)) {
        val tile = gray.slice(y, y + size, x, x + size)
        val found = engine.detect(tile, plate = true)
        tile.release()
        for (r in found) {
            val (a, b, c, d) = r.box.toList()
            if (r.score >= minScore && c >= 18 && d >= 7 && 1.3 < c / d && c / d < 7) {
                boxes.add(doubleArrayOf(a + x, b + y, c, d))
                scores.add(r.score)
            }
        }
    }
    if (boxes.isEmpty()) return emptyList()
    val idx = MatOfInt()
    Dnn.NMSBoxes(MatOfRect2d(*boxes.map { Rect2d(it[0], it[1], it[2], it[3]) }.toTypedArray()),
        MatOfFloat(*scores.map { it.toFloat() }.toFloatArray()), minScore.toFloat(), .3f, idx)
    return idx.toArray().map { i ->
        val (x0, y0, c, d) = boxes[i].toList()
        val x = max(0, pyRound(x0))
        val y = max(0, pyRound(y0))
        roundTo(scores[i], 3) to box(x, y, min(pyRound(c), w - x), min(pyRound(d), h - y))
    }
}

/** 상자 중심 사이 거리(번호판 너비 단위) */
fun near(a: Box, b: Box): Double =
    hypot(a[0] + a[2] / 2.0 - b[0] - b[2] / 2.0, a[1] + a[3] / 2.0 - b[1] - b[3] / 2.0) / max(a[2], b[2])

fun link(hits: List<Pair<Int, List<Pair<Double, Box>>>>, step: Int, gap: Int = 3): List<List<Detection>> {
    val tracks = ArrayList<MutableList<Detection>>()
    var active = ArrayList<MutableList<Detection>>()
    for ((frame, dets) in hits) {
        active = ArrayList(active.filter { frame - it.last().frame <= gap * step })
        val free = dets.indices.toMutableList()
        for (t in active.sortedByDescending { it.size }) {
            val last = t.last().box
            val choice = free.minByOrNull { near(last, dets[it].second) } ?: continue
            val w = dets[choice].second[2]
            if (near(last, dets[choice].second) < 2 && .6 < w.toDouble() / last[2] && w.toDouble() / last[2] < 1.6) {
                t.add(Detection(frame, dets[choice].first, dets[choice].second))
                free.remove(choice)
            }
        }
        for (i in free) {
            val t = mutableListOf(Detection(frame, dets[i].first, dets[i].second))
            tracks.add(t)
            active.add(t)
        }
    }
    return tracks
}

private fun digits(engine: Engine, a: Mat): Int {
    val z = resized(a, 640, 160, Imgproc.INTER_CUBIC)
    val n = engine.glyphs(z).count { it.isDigit && it.score >= .3 }
    z.release()
    return n
}

/** 번호판은 밝은 바탕에 어두운 글자. 불 켜진 간판은 반대. */
private fun brightBackground(a: Mat): Boolean {
    val bin = Mat()
    val t = Imgproc.threshold(a, bin, 0.0, 255.0, Imgproc.THRESH_BINARY + Imgproc.THRESH_OTSU)
    bin.release()
    val px = a.bytes()
    return px.count { u8(it) > t }.toDouble() / px.size > .38
}

private fun label(engine: Engine, crops: List<Mat>): String {
    val fulls = Counter<String>()
    val parts = Counter<String>()
    for (a in crops) {
        val z = resized(a, 320, 80, Imgproc.INTER_CUBIC)
        val r = readPlate(engine, z)
        z.release()
        if (r.full.isNotEmpty()) fulls.add(r.full)
        else if (r.head.isNotEmpty() || r.tail.isNotEmpty()) parts.add(r.head.ifEmpty { "…" } + "?" + r.tail.ifEmpty { "????" })
    }
    // most_common(1): 같은 수면 먼저 나온 것
    fun top(c: Counter<String>) = c.map.entries.fold(null as Map.Entry<String, Int>?) { a, e -> if (a == null || e.value > a.value) e else a }!!.key
    if (!fulls.isEmpty()) return top(fulls)
    return if (!parts.isEmpty()) top(parts) else PENDING
}

private fun plausible(engine: Engine, crops: List<Mat>): Boolean =
    crops.any { brightBackground(it) } && crops.maxOf { digits(engine, it) } >= 3

/** 번호판 식별의 첫 단계: first..last 프레임을 훑어 번호판 트랙을 만든다. */
fun scan(engine: Engine, video: Video, progress: Progress = {}, stop: Stop = { false }, every: Int? = null,
         minHits: Int = 3, reads: Int = 3, workers: Int = 4, first: Int = 0, last: Int? = null): List<PlateTrack> {
    val total = video.frameCount
    val fps = if (video.fps > 0) video.fps else 30.0
    val step = every ?: max(1, pyRound(fps / 6))
    val hits = ArrayList<Pair<Int, List<Pair<Double, Box>>>>()
    val crops = HashMap<String, Mat>()
    fun key(frame: Int, b: Box) = "$frame:${b.joinToString(",")}"
    val pool = Executors.newFixedThreadPool(workers)
    val pending = ArrayDeque<Future<Triple<Int, List<Pair<Double, Box>>, Map<String, Mat>>>>()
    try {
        fun collect(limit: Int) {
            while (pending.size > limit) {
                val (i, dets, cut) = pending.removeFirst().get()
                hits.add(i to dets)
                crops.putAll(cut)
            }
        }
        val end = if (last == null) total - 1 else min(last, total - 1)
        var i = max(0, first)
        video.open(i).use { frames ->
            while (i <= end) {
                if (stop()) throw Cancelled()
                if ((i - first) % step != 0) {
                    if (!frames.grab()) break
                    i++
                    continue
                }
                val gray = frames.read() ?: break
                val index = i
                pending.addLast(pool.submit<Triple<Int, List<Pair<Double, Box>>, Map<String, Mat>>> {
                    try {
                        val dets = detectFrame(engine, gray)
                        Triple(index, dets, dets.associate { (_, b) -> key(index, b) to crop(gray, b) })
                    } finally {
                        gray.release()
                    }
                })
                collect(2 * workers)
                if (hits.size % 10 == 1) progress("번호판 스캔 중   ${i - first + 1} / ${end - first + 1} 프레임")
                i++
            }
        }
        collect(0)
    } finally {
        pool.shutdownNow()
    }
    try {
        val tracks = link(hits, step).filter { it.size >= minHits }
        val result = ArrayList<PlateTrack>()
        for ((k, t) in tracks.withIndex()) {
            if (stop()) throw Cancelled()
            progress("번호판 확인   ${k + 1} / ${tracks.size}")
            val top = t.sortedByDescending { it.box[2] * it.score }
            val best = top[0]
            val sample = top.take(2).map { crops[key(it.frame, it.box)]!! }
            if (!plausible(engine, sample)) continue  // 간판·창문·보닛 반사 등
            result.add(PlateTrack(t.first().frame, t.last().frame, best.frame, best.box, best.score,
                t.map { it.frame to it.box }, label(engine, top.take(reads).map { crops[key(it.frame, it.box)]!! })))
        }
        return result.sortedBy { it.first }
    } finally {
        crops.values.forEach { it.release() }
    }
}

/** 트랙의 어느 프레임에서든 상자(표본 사이는 보간). */
fun boxAt(track: PlateTrack, frame: Int): Box? {
    val hits = track.hits
    if (frame < hits.first().first || frame > hits.last().first) return null
    for (k in hits.indices) {
        val a = hits[k]
        val b = if (k + 1 < hits.size) hits[k + 1] else hits[k]
        if (a.first <= frame && frame <= b.first) {
            if (a.first == b.first) return a.second
            val t = (frame - a.first).toDouble() / (b.first - a.first)
            return IntArray(4) { pyRound(a.second[it] + (b.second[it] - a.second[it]) * t) }
        }
    }
    return null
}

/** 대략의 상자 주변에서 번호판을 다시 검출해 정확한 상자로. */
fun refineBox(engine: Engine, gray: Mat, b: Box, minScore: Double = .3): Box {
    val (x, y, w, h) = b
    val m = max(w, 3 * h)
    val l = max(0, x - m)
    val t = max(0, y - m)
    val roi = gray.slice(t, y + h + m, l, x + w + m)
    var best: Pair<Double, Box>? = null
    val found = engine.detect(roi, plate = true)
    roi.release()
    for (r in found) {
        val (a, bb, c, d) = r.box.toList()
        val cand = box(pyRound(a + l), pyRound(bb + t), pyRound(c), pyRound(d))
        if (r.score >= minScore && near(b, cand) < .6 && (best == null || r.score > best.first)) best = r.score to cand
    }
    return best?.second ?: b
}
