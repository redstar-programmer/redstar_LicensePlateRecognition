package redstar.plate

import org.opencv.core.Core
import org.opencv.core.CvException
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import java.security.MessageDigest
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

// analysis_plate.py 대응: 번호판 추적, 프레임별 판독, 합성 비교 판독, 보조 모델, 일치율.

const val PENDING = "판독 보류"

fun crop(img: Mat, b: Box, margin: Int = 0): Mat =
    img.slice(max(0, b[1] - margin), b[1] + b[3] + margin, max(0, b[0] - margin), b[0] + b[2] + margin)

fun resized(a: Mat, w: Int, h: Int, interpolation: Int = Imgproc.INTER_LINEAR): Mat {
    val out = Mat()
    Imgproc.resize(a, out, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, interpolation)
    return out
}

private fun std(a: Mat): Double {
    val m = MatOfDouble()
    val s = MatOfDouble()
    Core.meanStdDev(a, m, s)
    return s.toArray()[0]
}

private fun matchScore(area: Mat, t: Mat): Core.MinMaxLocResult {
    val r = Mat()
    Imgproc.matchTemplate(area, t, r, Imgproc.TM_CCOEFF_NORMED)
    val mm = Core.minMaxLoc(r)
    r.release()
    return mm
}

/** 이전 프레임의 번호판(주변 포함)을 다음 프레임에서 찾는다. (점수, 상자) 또는 null */
fun match(img: Mat, prev: Mat, b: Box, anchor: Mat): Pair<Double, Box>? {
    val (x, y, w, h) = b
    val m = h / 3
    val ml = min(m, x)
    val mt = min(m, y)
    val tpl = prev.slice(y - mt, y + h + m, x - ml, x + w + m)
    val d = max(24, h)
    val left = max(0, x - m - d)
    val top = max(0, y - m - d)
    val area = img.slice(top, y + h + m + d, left, x + w + m + d)
    var best: Pair<Double, Box>? = null
    for (scale in doubleArrayOf(1.0, .96, 1.04)) {
        val t = Mat()
        Imgproc.resize(tpl, t, Size(), scale, scale)
        if (area.rows() < t.rows() || area.cols() < t.cols()) { t.release(); continue }
        val mm = matchScore(area, t)
        t.release()
        val u = mm.maxLoc.x.toInt()
        val v = mm.maxLoc.y.toInt()
        val cand = box(left + u + pyRound(ml * scale), top + v + pyRound(mt * scale), pyRound(w * scale), pyRound(h * scale))
        if (best == null || mm.maxVal > best.first) best = mm.maxVal to cand
    }
    tpl.release(); area.release()
    if (best == null || best.first < .58) return null
    val (bx, by, bw, bh) = best.second
    if (bw < 18 || bh < 7 || bx + bw > img.cols() || by + bh > img.rows()) return null
    val c = crop(img, best.second)
    val ref = resized(c, anchor.cols(), anchor.rows())
    c.release()
    val r = Mat()
    Imgproc.matchTemplate(ref, anchor, r, Imgproc.TM_CCOEFF_NORMED)
    val same = r.get(0, 0)[0]
    r.release(); ref.release()
    if (same < .32) return null
    return best
}

class TrackRow(val frame: Int, val box: Box, val score: Double, val crop: Mat)

/** start 프레임의 상자를 앞뒤 n프레임까지 따라간다. */
fun track(video: Video, start: Int, b: Box, n: Int, progress: Progress, stop: Stop = { false }): List<TrackRow> {
    val first = max(0, start - n)
    video.open(first).use { frames ->
        val before = ArrayList<Mat?>()
        for (i in first until start) before.add(frames.read())
        val seed = frames.read() ?: throw IllegalArgumentException("기준 프레임 읽기 실패")
        try {
            val anchor = crop(seed, b)
            if (std(anchor) < 6) throw IllegalArgumentException("대비가 낮습니다. 다른 프레임을 선택하세요.")
            val rows = arrayListOf(TrackRow(start, b, 1.0, anchor))
            for (step in intArrayOf(-1, 1)) {
                var prev = seed
                var cur = b
                val count = if (step < 0) before.size else n
                for (k in 1..count) {
                    if (stop()) throw Cancelled()
                    val img = (if (step < 0) before.removeAt(before.size - 1) else frames.read()) ?: break
                    val hit = match(img, prev, cur, anchor)
                    if (hit == null) { img.release(); break }
                    cur = hit.second
                    rows.add(TrackRow(start + step * k, cur, hit.first, crop(img, cur)))
                    if (prev !== seed) prev.release()
                    prev = img
                    progress("번호판 추적 중   ${rows.size}장")
                }
                if (prev !== seed) prev.release()
            }
            return rows.sortedBy { it.frame }
        } finally {
            seed.release()
            before.forEach { it?.release() }
        }
    }
}

fun enhance(a: Mat): Mat {
    val lo = percentile(a, 3.0)
    val hi = percentile(a, 97.0)
    val k = 255 / max(hi - lo, 10.0)
    val px = a.bytes()
    val z = ByteArray(px.size) { (((u8(px[it]) - lo) * k).coerceIn(0.0, 255.0)).toInt().toByte() }
    val zm = grayMat(a.rows(), a.cols(), z)
    val blur = Mat()
    Imgproc.GaussianBlur(zm, blur, Size(0.0, 0.0), 2.0)
    val out = Mat()
    Core.addWeighted(zm, 1.8, blur, -.8, 0.0, out)
    zm.release(); blur.release()
    return out
}

/** 320x80 번호판을 -6~6도 돌려 가로줄이 가장 또렷한 각도로. */
fun straighten(a: Mat): Mat {
    var best: Mat? = null
    var bestScore = 0.0
    for (angle in -6..6) {
        val m = Cv.getRotationMatrix2D(Point(160.0, 40.0), angle.toDouble(), 1.0)
        val z = Mat()
        Imgproc.warpAffine(a, z, m, Size(320.0, 80.0), Imgproc.INTER_LINEAR, Core.BORDER_REPLICATE)
        val px = z.bytes()
        var prevMean = 0.0
        var score = 0.0
        for (r in 0 until 80) {
            var s = 0
            for (c in 12 until 308) s += u8(px[r * 320 + c])
            val mean = s / 296.0
            if (r > 0) score += (mean - prevMean) * (mean - prevMean)
            prevMean = mean
        }
        if (best == null || score > bestScore) { best?.release(); best = z; bestScore = score } else z.release()
    }
    return best!!
}

class PlateRead(val full: String, val tail: String, val head: String)

/** 파이썬 str.isspace()와 같은 공백 판별(안드로이드 정규식은 (?U)를 지원하지 않는다) */
fun isPySpace(c: Char) = Character.isWhitespace(c) || Character.isSpaceChar(c) || c == '\u0085'
private val FOUR = Regex("[0-9]{4}")
private val FULL = Regex("[0-9]{2,3}[가-힣][0-9]{4}")
private val SPLIT = Regex("([0-9]{2,3})[^0-9]([0-9]{4})")
private val ENDS4 = Regex("[0-9]{4}$")

private fun border(a: Mat, t: Int, b: Int, l: Int, r: Int, value: Double): Mat {
    val out = Mat()
    Core.copyMakeBorder(a, out, t, b, l, r, Core.BORDER_CONSTANT, Scalar(value))
    return out
}

/** analysis_plate.read_plate: 여러 전처리 × OCR 두 모델로 전체·앞자리·뒷자리 후보를 투표. */
fun readPlate(engine: Engine, a: Mat, log: MutableList<String>? = null): PlateRead {
    val st = straighten(a)
    val b = st.slice(10, 64, 10, 310)
    st.release()
    val bg = Mat()
    Imgproc.morphologyEx(b, bg, Imgproc.MORPH_CLOSE, Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(27.0, 27.0)))
    val diff = Mat()
    Core.subtract(bg, b, diff)
    val norm = Mat()
    Core.normalize(diff, norm, 0.0, 255.0, Core.NORM_MINMAX)
    val ink = Mat()
    Core.bitwise_not(norm, ink)
    bg.release(); diff.release(); norm.release()
    val fulls = Counter<String>()
    val tails = Counter<String>()
    val heads = Counter<String>()
    fun infer(model: String, img: Mat, right: Boolean = false) {
        val (raw, scores) = engine.read(img, model)
        if (scores.isEmpty()) return
        val p = roundTo(scores.sum() / scores.size, 5)
        log?.add(raw)
        if (p < .5) return
        val s = raw.filterNot { isPySpace(it) || it == '.' || it == '·' }
        if (right) {
            if (FOUR.matches(s)) tails.add(s)
            return
        }
        val clean = s.replace("-", "")
        if (FULL.matches(clean)) fulls.add(clean)
        SPLIT.matchEntire(s)?.let { heads.add(it.groupValues[1]) }
        if (ENDS4.containsMatchIn(s)) tails.add(s.takeLast(4))
    }
    infer("v5", a)
    val sharp = enhance(a)
    infer("v5", sharp)
    sharp.release()
    for (model in Engine.MODELS.keys) {
        for (img in listOf(b, ink)) {
            for (offset in intArrayOf(0, 150)) {
                val part = img.slice(0, img.rows(), offset, img.cols())
                val z = border(part, 6, 6, 8, 8, 230.0)
                infer(model, z, offset > 0)
                z.release(); part.release()
            }
        }
    }
    b.release(); ink.release()
    var full = winner(fulls) ?: ""
    val tail = winner(tails) ?: ""
    if (full.isNotEmpty() && tail.isNotEmpty() && tail != full.takeLast(4)) full = ""
    return PlateRead(full, tail.ifEmpty { full.takeLast(4) }, full.dropLast(5).ifEmpty { winner(heads) ?: "" })
}

/** 프레임별 판독에서 자리마다 다수결. */
fun consensus(rows: List<PlateRead>): String {
    fun positions(strings: List<String>): String {
        if (strings.isEmpty()) return ""
        val len = strings.minOf { it.length }
        val sb = StringBuilder()
        for (i in 0 until len) {
            val counts = Counter<Char>()
            for (s in strings) counts.add(s[i])
            sb.append(winner(counts, max(2, (strings.size * .6 + .999).toInt())) ?: '?')
        }
        return sb.toString()
    }
    val tails = rows.map { it.tail }.filter { it.isNotEmpty() }
    val heads = rows.map { it.head }.filter { it.isNotEmpty() }
    val lengths = Counter<Int>()
    heads.forEach { lengths.add(it.length) }
    val length = winner(lengths, 2)
    val prefix = positions(heads.filter { it.length == length })
    val suffix = positions(tails).ifEmpty { "????" }
    val korean = positions(rows.filter { it.full.isNotEmpty() }.map { it.full[it.full.length - 5].toString() }).ifEmpty { "?" }
    if ((prefix + korean + suffix).trim('?').isEmpty()) return PENDING
    return (if (prefix.isNotEmpty()) prefix + korean else "…$korean") + suffix
}

val PLATE_FORMAT = Regex("[0-9?]{2,3}[가-힣?][0-9?]{4}")

class AssistInfo(val reads: Int, val agree: Int, val filled: Map<Int, Char>, val support: Map<Int, IntArray>, val disagree: Map<Int, Char>)

/** 보조 모델로 ? 자리만 채운다. 정해진 글자는 바꾸지 않는다. */
fun assist(engine: Engine, crops: List<Mat>, candidate: String, minimum: Int = 3, share: Double = .8): Pair<String, AssistInfo?> {
    if (!engine.available("plate") || !PLATE_FORMAT.matches(candidate)) return candidate to null
    val reads = ArrayList<String>()
    for (a in crops) {
        val z = resized(a, 320, 80, Imgproc.INTER_CUBIC)
        val st = straighten(z)
        val b = st.slice(10, 64, 10, 310)
        val img = border(b, 6, 6, 8, 8, 230.0)
        val (raw, scores) = engine.read(img, "plate")
        z.release(); st.release(); img.release(); b.release()
        if (scores.isEmpty() || scores.sum() / scores.size < .5) continue
        val sb = StringBuilder()
        for (i in 0 until min(raw.length, scores.size)) {
            val c = raw[i]
            if (isPySpace(c) || c == '.' || c == '·' || c == '-') continue
            sb.append(if (scores[i] >= .55) c else '?')
        }
        val s = sb.toString()
        if (PLATE_FORMAT.matches(s) && s.length == candidate.length) reads.add(s)
    }
    val agree = reads.filter { s -> candidate.indices.all { candidate[it] == '?' || s[it] == '?' || s[it] == candidate[it] } }
    val filled = LinkedHashMap<Int, Char>()
    val support = LinkedHashMap<Int, IntArray>()
    val disagree = LinkedHashMap<Int, Char>()
    for ((j, c) in candidate.withIndex()) {
        val counts = Counter<Char>()
        for (s in (if (c == '?') agree else reads)) if (s[j] != '?') counts.add(s[j])
        if (counts.isEmpty()) continue
        val (best, n) = counts.mostCommon()[0]
        if (n < minimum || n < share * counts.total()) continue
        if (c == '?') {
            filled[j] = best
            support[j] = intArrayOf(n, counts.total())
        } else if (best != c) disagree[j] = best
    }
    val out = String(CharArray(candidate.length) { filled[it] ?: candidate[it] })
    return out to AssistInfo(reads.size, agree.size, filled, support, disagree)
}

class SlotAgreement(val char: Char, val agree: Int, val total: Int, val rate: Double)
class Agreement(val rate: Double, val slots: List<SlotAgreement>)

/** 일치율: 자리마다 프레임별 판독 중 최종 글자와 같은 비율. ?는 0. 전체는 자리 평균. */
fun agreement(slots: List<Slot>, candidate: String, assisted: AssistInfo?): Agreement? {
    if (slots.isEmpty() || slots.size != candidate.length) return null
    val rows = slots.mapIndexed { j, slot ->
        val votes = Counter<String>()
        for ((c, v) in slot.stats) votes.add(c, v.size)
        for ((c, v) in slot.stripVotes) votes.add(c, v.size)
        val final = candidate[j]
        val sup = assisted?.support?.get(j)
        val (agree, total) = when {
            final == '?' -> 0 to votes.total()
            sup != null -> sup[0] to sup[1]
            else -> votes[final.toString()] to votes.total()
        }
        SlotAgreement(final, agree, total, if (total > 0) roundTo(agree.toDouble() / total, 3) else 0.0)
    }
    return Agreement(roundTo(rows.sumOf { it.rate } / rows.size, 3), rows)
}

/** 밝은 번호판이 어두운 차체 안에 크게 있을 때만 번호판 부분만 잘라낸다. */
fun trimPlate(img: Mat): Box {
    val mask = Mat()
    Imgproc.threshold(img, mask, 0.0, 255.0, Imgproc.THRESH_BINARY + Imgproc.THRESH_OTSU)
    Imgproc.morphologyEx(mask, mask, Imgproc.MORPH_OPEN, Mat.ones(4, 5, CvType.CV_8U))
    Imgproc.morphologyEx(mask, mask, Imgproc.MORPH_CLOSE, Mat.ones(3, 9, CvType.CV_8U))
    val h = img.rows()
    val w = img.cols()
    val contours = ArrayList<MatOfPoint>()
    Imgproc.findContours(mask, contours, Mat(), Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
    mask.release()
    for (c in contours.sortedByDescending { Cv.contourArea(it) }) {
        val r = Cv.boundingRect(c)
        val x = r.x; val y = r.y; val b = r.width; val d = r.height
        if (.55 * w < b && b < .96 * w && .32 * h < d && d < .89 * h && 2.3 < b.toDouble() / d && b.toDouble() / d < 6.5 &&
            Cv.contourArea(c) > .55 * b * d) {
            return box(max(0, x - 2), max(0, y - 2), b + 4, d + 4)
        }
    }
    return box(0, 0, w, h)
}

/** 합성 비교에 쓴 프레임 하나. */
class Item(val frame: Int, val crop: Box, val quality: Double) {
    var matrix: FloatArray? = null
    var correlation = 0.0
    var glyphs: List<Hit> = emptyList()
    var ocr: PlateRead? = null
    var strips: List<Map<String, Pair<String, List<Double>>>> = emptyList()
}

class Slot(val index: Int, val ocr: Char, var choice: Char, val stats: LinkedHashMap<String, MutableList<Double>>,
           val evidence: List<Pair<Int, Hit>>) {
    val stripVotes = LinkedHashMap<String, MutableList<Double>>()
    var stripChoice: Char? = null
    var conflict = false
}

class Study(val inputs: List<Item>, val selected: List<Item>, val ocrCandidate: String, val slots: List<Slot>,
            val candidate: String, val geometry: Geometry?, val beforeStrips: String?, val average: Mat)

/** composite_study: 정렬·합성한 프레임마다 글자를 검출해 자리별로 투표하고, 숫자 묶음을 따로 다시 읽는다. */
fun compositeStudy(engine: Engine, crops: List<Pair<Int, Mat>>, baseIn: String, progress: Progress, stop: Stop): Study {
    class Frame(val small: Mat, val z: Mat, val item: Item)
    val frames = ArrayList<Frame>()
    val seen = HashSet<String>()
    val sha = MessageDigest.getInstance("SHA-256")
    for ((frame, a) in crops) {
        val key = "${a.rows()}x${a.cols()}:" + sha.digest(a.bytes()).joinToString("") { "%02x".format(it) }
        if (!seen.add(key)) continue
        val b = trimPlate(a)
        val c = crop(a, b)
        val z = resized(c, 640, 160, Imgproc.INTER_LANCZOS4)
        c.release()
        val small = resized(z, 320, 80, Imgproc.INTER_AREA)
        val sob = Mat()
        val band = small.slice(20, 60, 40, 280)
        Imgproc.Sobel(band, sob, CvType.CV_32F, 1, 0)
        band.release()
        val quality = sob.floats().sumOf { abs(it).toDouble() } / sob.total()
        sob.release()
        frames.add(Frame(small, z, Item(frame, b, quality)))
    }
    val ref = frames.maxBy { it.item.quality }
    val stack = ArrayList<Mat>()
    val weights = ArrayList<Double>()
    for (f in frames) {
        if (f.item.quality < ref.item.quality * .68) continue
        var m = Mat.eye(2, 3, CvType.CV_32F)
        var corr = 1.0
        if (f !== ref) {
            try {
                corr = org.opencv.video.Video.findTransformECC(ref.small, f.small, m, org.opencv.video.Video.MOTION_EUCLIDEAN,
                    TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 60, .0001), Mat(), 5)
            } catch (e: CvException) {
                continue
            }
        }
        val mv = m.floats()
        if (!(corr > .79) || max(abs(mv[2]), abs(mv[5])) > 22 || abs(mv[3]) > .15) continue
        mv[2] *= 2; mv[5] *= 2
        m = Mat(2, 3, CvType.CV_32F)
        m.put(0, 0, mv)
        f.item.matrix = mv
        f.item.correlation = corr
        val w = Mat()
        Imgproc.warpAffine(f.z, w, m, Size(640.0, 160.0), Imgproc.INTER_CUBIC + Imgproc.WARP_INVERSE_MAP, Core.BORDER_REPLICATE)
        stack.add(w)
        weights.add(Math.pow(corr, 4.0) * max(1.0, f.item.quality))
    }
    frames.forEach { it.small.release(); it.z.release() }
    // 보기용 가중 평균(판독에는 쓰지 않음)
    val sumW = weights.sum()
    val acc = DoubleArray(640 * 160)
    for ((k, s) in stack.withIndex()) {
        val px = s.bytes()
        for (i in acc.indices) acc[i] += u8(px[i]) * weights[k]
    }
    val average = grayMat(160, 640, ByteArray(acc.size) { (acc[it] / sumW).toInt().toByte() })

    val selected = frames.map { it.item }.filter { it.matrix != null }
    for ((i, pair) in selected.zip(stack).withIndex()) {
        if (stop()) throw Cancelled()
        progress("한국 번호판 문자 검출   ${i + 1}/${stack.size}")
        pair.first.glyphs = engine.glyphs(pair.second)
    }
    var base = baseIn
    if (base == PENDING) {
        for ((i, pair) in selected.zip(stack).withIndex()) {
            progress("정렬 이미지 OCR ${i + 1}/${stack.size}")
            val z = resized(pair.second, 320, 80, Imgproc.INTER_AREA)
            pair.first.ocr = readPlate(engine, z)
            z.release()
        }
        base = consensus(selected.mapNotNull { it.ocr })
    }
    var (slots, candidate) = positions(selected, base)
    val geometry = textGeometry(selected, base)
    var before: String? = null
    if (geometry != null && slots.size == geometry.prefix + 5) {
        progress("앞뒤 숫자 분리 판독 · 프레임별 교차 확인")
        before = candidate
        candidate = refine(engine, slots, candidate, geometry, selected, stack)
    }
    stack.forEach { it.release() }
    return Study(frames.map { it.item }, selected, base, slots, candidate, geometry, before, average)
}

class FrameInfo(val frame: Int, val box: Box, val match: Double, val quality: Double) {
    var read: PlateRead? = null
}

class Analysis(
    val start: Int, val box: Box, val radius: Int, val frames: List<FrameInfo>, val reference: Int,
    val ocrCandidate: String, val study: Study, val candidate: String, val assist: AssistInfo?, val agreement: Agreement?,
    /** 기준 프레임 번호판(원본 화소) */
    val referenceCrop: Mat,
) {
    val slots get() = study.slots
}

/** analysis_plate.analyze: 고른 번호판 하나를 앞뒤로 추적해 정밀 판독. */
fun analyze(engine: Engine, video: Video, start: Int, b: Box, n: Int, progress: Progress = {}, stop: Stop = { false }): Analysis {
    val rows = track(video, start, b, n, progress, stop)
    try {
        val images = rows.map { resized(it.crop, 320, 80, Imgproc.INTER_CUBIC) }
        val frames = rows.zip(images).map { (r, z) ->
            val lap = Mat()
            Imgproc.Laplacian(z, lap, CvType.CV_32F)
            val q = std(lap) * r.score
            lap.release()
            FrameInfo(r.frame, r.box, r.score, q)
        }
        val chosen = arraySplit(rows.size, min(18, rows.size)).map { g -> g.maxBy { frames[it].quality } }.toMutableList()
        val seedIndex = rows.indexOfFirst { it.frame == start }
        if (seedIndex !in chosen) chosen.add(seedIndex)
        val refIndex = chosen.maxBy { frames[it].quality }
        for ((k, j) in chosen.withIndex()) {
            if (stop()) throw Cancelled()
            progress("한국어 OCR   ${k + 1} / ${chosen.size}")
            frames[j].read = readPlate(engine, images[j])
        }
        images.forEach { it.release() }
        val ocrCandidate = consensus(frames.mapNotNull { it.read })
        val study = compositeStudy(engine, rows.map { it.frame to it.crop }, ocrCandidate, progress, stop)
        progress("보조 모델 확인")
        val (candidate, info) = assist(engine, rows.map { it.crop }, study.candidate)
        return Analysis(start, b, n, frames, rows[refIndex].frame, ocrCandidate, study, candidate, info,
            agreement(study.slots, candidate, info), rows[refIndex].crop.clone())
    } finally {
        rows.forEach { it.crop.release() }
    }
}
