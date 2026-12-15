package redstar.plate

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs

// korean.py 대응: 640x160 정렬 공간에서 자리 나누기, 숫자 묶음 분리 판독.

/** 숫자 사이 가장 넓은 틈으로 한글 위치를 짐작(한글을 못 찾은 프레임용). */
fun gapCenter(glyphs: List<Hit>): Double? {
    val xs = glyphs.filter { it.isDigit && it.score >= .3 }.map { it.center }.sorted()
    if (xs.size < 5) return null
    val gaps = xs.zipWithNext { a, b -> b - a }
    var k = 0
    for (i in gaps.indices) if (gaps[i] > gaps[k]) k = i
    val pitch = median(gaps.filterIndexed { i, _ -> i != k })
    if (!(k + 1 in 2..3 && xs.size - k - 1 <= 4 && 1.6 * pitch < gaps[k] && gaps[k] < 3 * pitch && pitch > 25)) return null
    val mid = (xs[k] + xs[k + 1]) / 2
    return if (150 < mid && mid < 340) mid else null
}

fun gapAnchors(items: List<Item>): List<Double> = items.mapNotNull { gapCenter(it.glyphs) }

private fun isKnown(base: String) = base.length in 7..8 && !base.startsWith("…")

/** korean.positions: 한글 한 자리를 기준으로 자리를 나누고 프레임별 검출을 자리마다 투표. */
fun positions(items: List<Item>, base: String): Pair<List<Slot>, String> {
    var anchors = items.flatMap { m -> m.glyphs.filter { !it.isDigit && it.score >= .35 && 155 < it.center && it.center < 330 }.map { it.center } }
    if (anchors.isEmpty()) {
        val found = gapAnchors(items)
        if (found.size >= 2) anchors = found
    }
    val known = isKnown(base)
    if (anchors.isEmpty() && !known) return emptyList<Slot>() to base
    val anchor = if (anchors.isNotEmpty()) median(anchors) else if (base.length == 8) 260.0 else 220.0
    val n = if (known) base.length - 5 else if (anchor > 244) 3 else 2
    val pitch = (610 - anchor) / 4.4
    val slots = List(n + 5) { ArrayList<Pair<Int, Hit>>() }
    for (m in items) {
        val selected = LinkedHashMap<Int, Hit>()
        for (r in m.glyphs) {
            if (r.score < .3) continue
            val offset = (r.center - anchor) / (if (r.center >= anchor) pitch else pitch * .94)
            val j = n + pyRound(offset)
            if (j !in slots.indices || abs(offset - pyRound(offset)) > .47) continue
            if ((j == n) == r.isDigit) continue
            val old = selected[j]
            if (old == null || old.score < r.score) selected[j] = r
        }
        for ((j, r) in selected) slots[j].add(m.frame to r)
    }
    val out = slots.mapIndexed { i, slot ->
        val original = when {
            known -> base[i]
            base.startsWith("…") && i >= n -> base[base.length + i - slots.size]
            else -> '?'
        }
        val stats = LinkedHashMap<String, MutableList<Double>>()
        for ((_, r) in slot) stats.getOrPut(r.char) { ArrayList() }.add(r.score)
        val ranked = stats.keys.sortedByDescending { stats[it]!!.sum() }
        val best = ranked.firstOrNull() ?: ""
        val support = stats[best]?.size ?: 0
        val strong = best.isNotEmpty() && support >= 2 && support >= .6 * slot.size &&
            mean(stats[best]!!) >= .5 && stats[best]!!.sum() > .6 * stats.values.sumOf { it.sum() }
        var choice = original
        if (strong) choice = if (original == '?' || original.toString() == best) best[0] else '?'
        Slot(i + 1, original, choice, stats, slot)
    }
    val candidate = String(out.map { it.choice }.toCharArray())
    return out to (if (candidate.trim('?').isNotEmpty()) candidate else base)
}

class Geometry(val prefix: Int, val slope: Double, val intercept: Double, val height: Double, val spans: List<DoubleArray>)

/** korean.text_geometry: 앞 숫자 묶음과 뒤 4자리의 위치를 정렬 공간에서 추정. */
fun textGeometry(items: List<Item>, base: String): Geometry? {
    val anchors = ArrayList<Double>()
    val digits = ArrayList<DoubleArray>()
    for ((i, item) in items.withIndex()) {
        val hits = item.glyphs.filter { it.score >= .3 }
        val hangul = hits.filter { !it.isDigit && 150 < it.center && it.center < 340 }
        if (hangul.isNotEmpty()) anchors.add(hangul.maxBy { it.score }.center)
        for (r in hits) if (r.isDigit) {
            val (x, y, w, h) = r.box.toList()
            digits.add(doubleArrayOf(r.center, y + h * .5, h, i.toDouble()))
        }
    }
    if (anchors.size < 2) anchors.addAll(gapAnchors(items))
    if (anchors.size < 2 || digits.size < 6) return null
    val mid = median(anchors)
    val x = digits.map { it[0] }
    val y = digits.map { it[1] }
    val heights = digits.map { it[2] }
    val frames = digits.map { it[3] }
    if (x.max() - x.min() < 290 || frames.max() - frames.min() == 0.0) return null
    val slopes = ArrayList<Double>()
    for (i in x.indices) for (j in 0 until i) if (abs(x[i] - x[j]) > 200) slopes.add((y[j] - y[i]) / (x[j] - x[i]))
    val slope = median(slopes)
    val h = median(heights)
    val intercept = median(x.indices.map { y[it] - slope * x[it] })
    if (abs(slope) > .23 || !(47 < h && h < 160)) return null

    fun pitch(direction: Int, default: Double): Double {
        val ratios = ArrayList<Double>()
        for (xi in x) {
            val distance = (xi - mid) * direction
            val steps = Math.rint(distance / default - .2)
            if (steps >= 1 && steps <= (if (direction < 0) 3 else 4)) ratios.add(distance / (steps + .2))
        }
        if (ratios.isEmpty()) return default
        val estimate = median(ratios)
        return if (.83 * default < estimate && estimate < 1.18 * default) estimate else default
    }

    val right = pitch(1, (615 - mid) / 4.5)
    val left = pitch(-1, right * .95)
    val n = if (isKnown(base)) base.length - 5 else {
        val far = x.indices.filter { abs((mid - x[it]) / left - 3.2) < .4 }.map { frames[it] }.toSet()
        if (far.size >= 2 || mid / left > 3.5) 3 else 2
    }
    val spans = listOf(doubleArrayOf(mid - (n + .7) * left, mid - .68 * left), doubleArrayOf(mid + .68 * right, mid + 4.7 * right))
    if (spans[0][0] < -left * .5 || spans[1][1] > 640 + right * .5) return null
    return Geometry(n, slope, intercept, h, spans)
}

fun numberStrip(a: Mat, g: Geometry, index: Int): Mat {
    val lo = g.spans[index][0]
    val hi = g.spans[index][1]
    val h = g.height
    val y = g.intercept + g.slope * lo
    val mat = Mat(2, 3, CvType.CV_32F)
    mat.put(0, 0, floatArrayOf(1f, 0f, lo.toFloat(), g.slope.toFloat(), 1f, (y - .67 * h).toFloat()))
    val out = Mat()
    Imgproc.warpAffine(a, out, mat, Size(pyRound(hi - lo).toDouble(), pyRound(1.34 * h).toDouble()),
        Imgproc.INTER_CUBIC + Imgproc.WARP_INVERSE_MAP, Core.BORDER_REPLICATE)
    return out
}

/** 영상 한 장의 앞 숫자 묶음·뒤 4자리를 OCR 두 모델로 따로 읽는다. 자리 수가 맞는 숫자 판독만 남긴다. */
fun stripReads(engine: Engine, image: Mat, g: Geometry): List<Map<String, Pair<String, List<Double>>>> {
    val result = ArrayList<Map<String, Pair<String, List<Double>>>>()
    for ((part, count) in listOf(g.prefix, 4).withIndex()) {
        val strip = numberStrip(image, g, part)
        val readings = LinkedHashMap<String, Pair<String, List<Double>>>()
        for (model in Engine.MODELS.keys) {
            val (text, scores) = engine.read(strip, model)
            if (text.length == count && count == scores.size && text.all { it in '0'..'9' }) readings[model] = text to scores
        }
        strip.release()
        result.add(readings)
    }
    return result
}

/** korean.refine: 숫자 자리를 분리 판독으로 다시 확인. 서로 강하게 다르면 ?로 남긴다. */
fun refine(engine: Engine, slots: List<Slot>, candidateIn: String, g: Geometry, items: List<Item>, stack: List<Mat>): String {
    val prefix = g.prefix
    for ((meta, image) in items.zip(stack)) meta.strips = stripReads(engine, image, g)
    for ((j, slot) in slots.withIndex()) {
        if (j == prefix) continue
        val (part, k) = if (j < prefix) 0 to j else 1 to j - prefix - 1
        val votes = slot.stripVotes
        for (meta in items) {
            val readings = meta.strips[part].values
            val choices = readings.filter { it.second[k] >= .55 }.map { it.first[k] }.toSet()
            if (choices.size != 1) continue
            val digit = choices.first()
            val score = readings.filter { it.first[k] == digit }.maxOf { it.second[k] }
            votes.getOrPut(digit.toString()) { ArrayList() }.add(score)
        }
        if (votes.isEmpty()) continue
        val best = votes.keys.maxBy { votes[it]!!.size }
        val support = votes[best]!!
        if (support.size < 2 || support.size < .6 * votes.values.sumOf { it.size }) continue
        if (support.sum() / support.size < .75) continue
        val b = best[0]
        slot.stripChoice = b
        val original = slot.ocr
        if ((original != '?' && original != b) || (slot.choice != '?' && slot.choice != b)) {
            slot.choice = '?'
            slot.conflict = true
            continue
        }
        if (slot.choice == '?' && original == b) slot.conflict = true
        slot.choice = b
    }
    val candidate = String(slots.map { it.choice }.toCharArray())
    return if (candidate.trim('?').isNotEmpty()) candidate else candidateIn
}
