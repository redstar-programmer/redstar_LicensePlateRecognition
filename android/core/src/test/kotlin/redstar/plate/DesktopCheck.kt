package redstar.plate

import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import org.opencv.videoio.VideoCapture
import org.opencv.videoio.Videoio
import java.io.File
import java.io.RandomAccessFile

/** PC 확인용: OpenCV(FFmpeg)로 읽는다. 파이썬 판과 같은 디코더라 판독 엔진만 비교된다. */
class DesktopVideo(private val path: String) : Video {
    private val probe = VideoCapture(path)
    override val frameCount = probe.get(Videoio.CAP_PROP_FRAME_COUNT).toInt()
    override val fps = probe.get(Videoio.CAP_PROP_FPS)
    override val width = probe.get(Videoio.CAP_PROP_FRAME_WIDTH).toInt()
    override val height = probe.get(Videoio.CAP_PROP_FRAME_HEIGHT).toInt()
    override fun close() = probe.release()
    override fun open(start: Int): Frames {
        val cap = VideoCapture(path)
        if (start > 0) cap.set(Videoio.CAP_PROP_POS_FRAMES, start.toDouble())
        return object : Frames {
            override fun read(): Mat? {
                val bgr = Mat()
                if (!cap.read(bgr)) return null
                val g = Mat()
                Imgproc.cvtColor(bgr, g, Imgproc.COLOR_BGR2GRAY)
                bgr.release()
                return g
            }
            override fun grab() = cap.grab()
            override fun close() = cap.release()
        }
    }
}

class FileSource(path: String) : ByteSource {
    private val f = RandomAccessFile(path, "r")
    override val size = f.length()
    override fun read(pos: Long, n: Int): ByteArray = synchronized(f) {
        f.seek(pos)
        ByteArray(n).also { f.readFully(it) }
    }
}

fun main(args: Array<String>) {
    nu.pattern.OpenCV.loadLocally()
    val engine = Engine(File("models"))
    val t0 = System.currentTimeMillis()
    when (args[0]) {
        "cases" -> {
            var same = 0
            var total = 0
            for (line in File(args[1]).readLines(Charsets.UTF_8)) {
                if (line.isBlank()) continue
                val p = line.split('\t')
                val b = p[3].split(',').map { it.toInt() }.toIntArray()
                val t = System.currentTimeMillis()
                DesktopVideo(p[1]).use { v ->
                    val a = analyze(engine, v, p[2].toInt(), b, p[4].toInt())
                    total++
                    val ok = a.candidate == p[5]
                    if (ok) same++
                    println("${p[0]}  kotlin=${a.candidate} python=${p[5]} ${if (ok) "같음" else "다름"}  " +
                        "ocr=${a.ocrCandidate}/${p[6]} tracked=${a.frames.size}/${p[7]} aligned=${a.study.selected.size}/${p[8]} " +
                        "rate=${a.agreement?.rate} ${(System.currentTimeMillis() - t) / 1000.0}s")
                }
            }
            println("같음 $same / $total")
        }
        "scan" -> DesktopVideo(args[1]).use { v ->
            val found = scan(engine, v, progress = {})
            for (r in found) println("${r.first}..${r.last} best=${r.best} box=${r.box.toList()} hits=${r.hits.size} ${r.label}")
            println("${found.size}개")
        }
        "avidir" -> {
            // 손상된 AVI 점검: 폴더의 *.avi마다 파싱 결과와 10~15초 구간 저장(모든 스트림). channels.py 결과와 비교한다.
            for (f in File(args[1]).listFiles()!!.filter { it.name.endsWith(".avi") }.sortedBy { it.name }) {
                val r = try {
                    val avi = Avi.parse(FileSource(f.path))
                    File(f.path + ".kt.out").outputStream().buffered().use { avi.write(it, avi.byStream.keys.sorted(), 10.0, 15.0) }
                    "ok entries=${avi.entries.size} " + avi.byStream.toSortedMap().entries.joinToString(" ") { "${it.key}:${it.value.size}" }
                } catch (e: Unsupported) { "Unsupported" } catch (e: Throwable) { "ERROR ${e.javaClass.simpleName}" }
                println("${f.name.removeSuffix(".avi")}\t$r")
            }
        }
        "avi" -> {
            val avi = Avi.parse(FileSource(args[1]))
            println(avi.describe())
            File(args[2]).outputStream().buffered().use { avi.write(it, avi.byStream.keys.sorted(), 10.0, 15.0) }
            println("wrote ${File(args[2]).length()}")
        }
    }
    println("${(System.currentTimeMillis() - t0) / 1000.0}초")
    engine.close()
}
