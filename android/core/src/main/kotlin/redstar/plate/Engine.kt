package redstar.plate

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfRect2d
import org.opencv.core.Rect2d
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.dnn.Dnn
import org.opencv.imgproc.Imgproc
import java.io.Closeable
import java.io.File
import java.nio.FloatBuffer
import java.text.Normalizer
import kotlin.math.max

const val LABELS = "1234567890가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주아바사자배허하호"

/**
 * ONNX 파일의 metadata_props(ModelProto 14번 필드)에서 key의 값을 직접 읽는다.
 * ONNX Runtime Java는 이 문자열을 JNI 수정 UTF-8로 받아 4바이트 글자(이모지·확장 한자)를 깨뜨리고
 * 끝부분을 잘라 버리므로 OCR 문자 목록에 쓸 수 없다.
 */
fun onnxMetadata(file: File, key: String): String? {
    java.io.RandomAccessFile(file, "r").use { f ->
        fun varint(): Long {
            var shift = 0
            var out = 0L
            while (true) {
                val b = f.read()
                if (b < 0) throw java.io.EOFException()
                out = out or ((b and 0x7f).toLong() shl shift)
                if (b and 0x80 == 0) return out
                shift += 7
            }
        }
        fun skip(wire: Int) {
            when (wire) {
                0 -> varint()
                1 -> f.seek(f.filePointer + 8)
                2 -> { val n = varint(); f.seek(f.filePointer + n) }
                5 -> f.seek(f.filePointer + 4)
                else -> throw IllegalStateException("ONNX 형식 오류")
            }
        }
        val end = f.length()
        while (f.filePointer < end) {
            val tag = varint()
            val field = (tag ushr 3).toInt()
            val wire = (tag and 7).toInt()
            if (field != 14 || wire != 2) { skip(wire); continue }
            val stop = varint() + f.filePointer
            var k: String? = null
            var v: String? = null
            while (f.filePointer < stop) {
                val t = varint()
                val w = (t and 7).toInt()
                if (w == 2 && (t ushr 3).toInt() in 1..2) {
                    val bytes = ByteArray(varint().toInt())
                    f.readFully(bytes)
                    if ((t ushr 3).toInt() == 1) k = String(bytes, Charsets.UTF_8) else v = String(bytes, Charsets.UTF_8)
                } else skip(w)
            }
            if (k == key) return v
        }
    }
    return null
}

/** 검출 결과. box = [x, y, w, h] (원본 화소). char는 번호판이면 "plate". */
class Hit(val char: String, val score: Double, val box: DoubleArray) {
    val isDigit get() = char.length == 1 && char[0] in '0'..'9'
    val center get() = box[0] + box[2] / 2
}

/**
 * ONNX 모델 다섯 개 (korean.py, local_ocr.py 대응).
 * 번호판·문자 검출(YOLOv8), 한국어 OCR v5·v6, 보조 판독 모델.
 */
class Engine(private val modelDir: File, private val detectThreads: Int = 4, private val ocrThreads: Int = 3,
             /** 세션 옵션을 더 고칠 때(예: 안드로이드 가속 실행기) */
             private val configure: (OrtSession.SessionOptions, String) -> Unit = { _, _ -> }) : Closeable {
    companion object {
        const val PLATE = "yolov8n_plate_detect.onnx"
        const val NUMBER = "yolov8m_number_detect.onnx"
        val MODELS = linkedMapOf("v5" to "korean_PP-OCRv5_rec_mobile.onnx", "v6" to "PP-OCRv6_rec_small.onnx")
        val ASSIST = mapOf("plate" to "plate_rec.onnx")
        val ALL = listOf(PLATE, NUMBER) + MODELS.values + ASSIST.values
    }

    // 오프라인 전용: ONNX Runtime 텔레메트리를 끈다(안드로이드판은 매니페스트에서 전송 모듈과 인터넷 권한도 뺀다)
    private val env = OrtEnvironment.getEnvironment().also { it.setTelemetry(false) }
    private val sessions = HashMap<String, OrtSession>()
    private val alphabets = HashMap<String, List<String>>()

    fun available(version: String): Boolean {
        val file = ASSIST[version] ?: MODELS[version] ?: return false
        return File(modelDir, file).isFile
    }

    private fun session(file: String, threads: Int): OrtSession = synchronized(sessions) {
        sessions.getOrPut(file) {
            val path = File(modelDir, file)
            if (!path.isFile) throw IllegalStateException("모델 파일이 없습니다: ${path.name}")
            val opts = OrtSession.SessionOptions()
            opts.setIntraOpNumThreads(threads)
            configure(opts, file)
            env.createSession(path.path, opts)
        }
    }

    /** 모델을 미리 읽어 둔다(첫 판독이 느려지지 않게). */
    fun warmUp(versions: Collection<String> = MODELS.keys + ASSIST.keys) {
        session(PLATE, detectThreads)
        session(NUMBER, detectThreads)
        for (v in versions) if (available(v)) ocr(v)
    }

    override fun close() = synchronized(sessions) {
        sessions.values.forEach { it.close() }
        sessions.clear()
    }

    // ---- korean.detect ----
    fun detect(img: Mat, plate: Boolean = false, stretch: Boolean = false): List<Hit> {
        val net = session(if (plate) PLATE else NUMBER, detectThreads)
        val inputName = net.inputNames.first()
        val n = (net.inputInfo[inputName]!!.info as TensorInfo).shape.last().toInt()
        val h = img.rows()
        val w = img.cols()
        val scale = n.toDouble() / max(h, w)
        val bw = if (stretch) n else pyRound(w * scale)
        val bh = if (stretch) n else pyRound(h * scale)
        val x = (n - bw) / 2
        val y = (n - bh) / 2
        val buf = Mat(n, n, CvType.CV_8U, Scalar(114.0))
        val resized = Mat()
        Imgproc.resize(img, resized, Size(bw.toDouble(), bh.toDouble()))
        resized.copyTo(buf.submat(y, y + bh, x, x + bw))
        val px = buf.bytes()
        buf.release(); resized.release()
        val plane = n * n
        val blob = FloatBuffer.allocate(3 * plane)
        val values = FloatArray(plane) { (px[it].toInt() and 255) * (1.0 / 255).toFloat() }
        repeat(3) { blob.put(values) }
        blob.rewind()
        val raw: FloatArray
        val classes: Int
        val count: Int
        OnnxTensor.createTensor(env, blob, longArrayOf(1, 3, n.toLong(), n.toLong())).use { input ->
            net.run(mapOf(inputName to input)).use { result ->
                val out = result[0] as OnnxTensor
                val shape = out.info.shape
                classes = shape[1].toInt()
                count = shape[2].toInt()
                val fb = out.floatBuffer
                raw = FloatArray(fb.remaining())
                fb.get(raw)
            }
        }
        // raw는 [채널][후보] 순서. 후보 i의 채널 c = raw[c*count + i]
        val fx = (w.toDouble() / bw).toFloat()
        val fy = (h.toDouble() / bh).toFloat()
        val keep = ArrayList<Int>()
        val rects = ArrayList<Rect2d>()
        val scores = ArrayList<Float>()
        val boxes = HashMap<Int, FloatArray>()
        for (i in 0 until count) {
            var s = raw[4 * count + i]
            for (c in 5 until classes) s = max(s, raw[c * count + i])
            // NMSBoxes는 점수 > 0.15만 본다. 미리 거르면 같은 결과로 빠르다.
            if (s <= .15f) continue
            val bwid = raw[2 * count + i]
            val bhei = raw[3 * count + i]
            val bx = (raw[i] - bwid / 2 - x) * fx
            val by = (raw[count + i] - bhei / 2 - y) * fy
            val b = floatArrayOf(bx, by, bwid * fx, bhei * fy)
            boxes[i] = b
            keep.add(i)
            rects.add(Rect2d(b[0].toDouble(), b[1].toDouble(), b[2].toDouble(), b[3].toDouble()))
            scores.add(s)
        }
        if (keep.isEmpty()) return emptyList()
        val idx = MatOfInt()
        Dnn.NMSBoxes(MatOfRect2d(*rects.toTypedArray()), MatOfFloat(*scores.toFloatArray()), .15f, .38f, idx)
        val hits = ArrayList<Hit>()
        for (j in idx.toArray()) {
            val i = keep[j]
            val b = boxes[i]!!
            var k = 0
            var best = raw[4 * count + i]
            for (c in 5 until classes) if (raw[c * count + i] > best) { best = raw[c * count + i]; k = c - 4 }
            if (k >= LABELS.length) continue
            val cx = b[0] + b[2] / 2
            val cy = b[1] + b[3] / 2
            if (!(0 < cx && cx < w && 0 < cy && cy < h)) continue
            hits.add(Hit(if (plate) "plate" else LABELS[k].toString(), roundTo(scores[j].toDouble(), 4),
                DoubleArray(4) { roundTo(b[it].toDouble(), 2) }))
        }
        return hits.sortedBy { it.box[0] }
    }

    /** korean.glyphs: 320x80 또는 640x160 번호판 영상에서 글자 상자. */
    fun glyphs(a: Mat): List<Hit> {
        val h = a.rows()
        val w = a.cols()
        val m = max(2, (w * .055).toInt())
        val padded = Mat()
        Core.copyMakeBorder(a, padded, m, m, m, m, Core.BORDER_CONSTANT, Scalar(100.0))
        val hits = detect(padded)
        padded.release()
        for (r in hits) {
            r.box[0] -= m
            r.box[1] -= m
        }
        return hits.filter { .25 * h < it.box[3] && it.box[3] < 1.2 * h && .02 * w < it.box[2] && it.box[2] < .23 * w }
    }

    // ---- local_ocr ----
    private fun ocr(version: String): Pair<OrtSession, List<String>> {
        val file = MODELS[version] ?: ASSIST[version] ?: throw IllegalArgumentException(version)
        val net = session(file, ocrThreads)
        val alphabet = synchronized(alphabets) {
            alphabets.getOrPut(version) {
                val chars = onnxMetadata(File(modelDir, file), "character") ?: ""
                listOf("") + splitLines(chars) + listOf(" ")
            }
        }
        return net to alphabet
    }

    /** local_ocr.read: (글자, 글자별 확률) */
    fun read(gray: Mat, version: String): Pair<String, List<Double>> {
        val (net, alphabet) = ocr(version)
        val h = gray.rows()
        val w = gray.cols()
        val width = max(1, pyRound(48.0 * w / h))
        val total = max(320, width)
        val resized = Mat()
        Imgproc.resize(gray, resized, Size(width.toDouble(), 48.0))
        val px = resized.bytes()
        resized.release()
        val plane = 48 * total
        val blob = FloatArray(3 * plane)
        for (r in 0 until 48) for (c in 0 until width) {
            val v = (px[r * width + c].toInt() and 255).toFloat() / 127.5f - 1f
            for (ch in 0 until 3) blob[ch * plane + r * total + c] = v
        }
        val inputName = net.inputNames.first()
        OnnxTensor.createTensor(env, FloatBuffer.wrap(blob), longArrayOf(1, 3, 48, total.toLong())).use { input ->
            net.run(mapOf(inputName to input)).use { result ->
                val out = result[0] as OnnxTensor
                val shape = out.info.shape
                val steps = shape[1].toInt()
                val classes = shape[2].toInt()
                if (alphabet.size != classes) throw IllegalStateException("OCR 모델과 문자 목록 크기가 일치하지 않습니다.")
                val fb = out.floatBuffer
                val probs = FloatArray(fb.remaining())
                fb.get(probs)
                val text = StringBuilder()
                val scores = ArrayList<Double>()
                var prev = -1
                for (t in 0 until steps) {
                    var id = 0
                    var best = probs[t * classes]
                    for (c in 1 until classes) if (probs[t * classes + c] > best) { best = probs[t * classes + c]; id = c }
                    if (id != 0 && id != prev) {
                        text.append(alphabet[id])
                        scores.add(roundTo(best.toDouble(), 4))
                    }
                    prev = id
                }
                return Normalizer.normalize(text, Normalizer.Form.NFC) to scores
            }
        }
    }
}
