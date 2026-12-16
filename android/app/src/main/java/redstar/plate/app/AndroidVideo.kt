package redstar.plate.app

import android.content.Context
import android.graphics.Bitmap
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import android.os.ParcelFileDescriptor
import org.opencv.core.CvType
import org.opencv.core.Mat
import redstar.plate.Avi
import redstar.plate.ByteSource
import redstar.plate.Frames
import redstar.plate.Unsupported
import redstar.plate.Video
import java.io.Closeable
import java.io.FileInputStream
import java.nio.ByteBuffer

/** 한 채널의 압축 영상 조각들(디코딩 순서). */
abstract class Samples {
    abstract val count: Int
    abstract val fps: Double
    abstract val width: Int
    abstract val height: Int
    abstract val format: MediaFormat
    abstract fun isKey(i: Int): Boolean
    /** i번째 조각부터 차례로 */
    abstract fun open(start: Int): SampleCursor

    fun keyAtOrBefore(i: Int): Int {
        var k = i.coerceIn(0, count - 1)
        while (k > 0 && !isKey(k)) k--
        return k
    }
}

interface SampleCursor : Closeable {
    fun next(): ByteArray?
}

private fun aviMime(handler: String): String? = when (handler.lowercase()) {
    "h264", "x264", "avc1", "davc", "vssh" -> MediaFormat.MIMETYPE_VIDEO_AVC
    "hevc", "h265", "x265", "hev1", "hvc1" -> MediaFormat.MIMETYPE_VIDEO_HEVC
    else -> null
}

/** Annex-B 바이트열의 NAL 단위들 */
private fun nals(data: ByteArray): List<IntRange> {
    val starts = ArrayList<Int>()
    var i = 0
    while (i + 3 <= data.size) {
        if (data[i] == 0.toByte() && data[i + 1] == 0.toByte() && data[i + 2] == 1.toByte()) {
            starts.add(i + 3); i += 3
        } else i++
    }
    return starts.mapIndexed { k, s ->
        var e = if (k + 1 < starts.size) starts[k + 1] - 3 else data.size
        while (e > s && data[e - 1] == 0.toByte()) e--
        s until e
    }
}

class AviSamples(private val avi: Avi, stream: Int) : Samples() {
    private val chunks = avi.byStream[stream]!!
    private val info = avi.streams[stream]
    override val count = chunks.size
    override val fps = avi.fps(stream)
    override val width = info.width
    override val height = info.height
    override val format: MediaFormat

    init {
        val mime = aviMime(info.handler) ?: throw Unsupported("지원하지 않는 영상 압축 형식입니다(${info.handler}). H.264·H.265만 됩니다.")
        format = MediaFormat.createVideoFormat(mime, width, height)
        format.setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, chunks.maxOf { it.size } + 4096)
        if (mime == MediaFormat.MIMETYPE_VIDEO_AVC) {
            // 첫 키프레임의 SPS·PPS를 코덱 설정으로 넘긴다(대부분 영상 안에도 있지만 일부 디코더는 미리 요구).
            val first = avi.data(chunks[(0 until count).first { isKey(it) }])
            val parts = nals(first)
            parts.firstOrNull { first[it.first].toInt() and 31 == 7 }?.let {
                format.setByteBuffer("csd-0", ByteBuffer.wrap(byteArrayOf(0, 0, 0, 1) + first.sliceArray(it)))
            }
            parts.firstOrNull { first[it.first].toInt() and 31 == 8 }?.let {
                format.setByteBuffer("csd-1", ByteBuffer.wrap(byteArrayOf(0, 0, 0, 1) + first.sliceArray(it)))
            }
        }
    }

    override fun isKey(i: Int) = chunks[i].flags and redstar.plate.KEYFRAME != 0

    override fun open(start: Int) = object : SampleCursor {
        var i = start
        override fun next(): ByteArray? {
            // 크기 0인 조각(중복 프레임 표시)은 건너뛴다.
            while (i < count && chunks[i].size == 0) i++
            return if (i < count) avi.data(chunks[i++]) else null
        }
        override fun close() {}
    }
}

/** MP4 등: 안드로이드 MediaExtractor */
class ExtractorSamples(private val context: Context, private val uri: Uri) : Samples() {
    private val times = ArrayList<Long>()
    private val keys = ArrayList<Boolean>()
    private val track: Int
    override val format: MediaFormat
    override val count: Int
    override val fps: Double
    override val width: Int
    override val height: Int

    init {
        val ex = MediaExtractor()
        try {
            ex.setDataSource(context, uri, null)
            track = (0 until ex.trackCount).firstOrNull { ex.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true }
                ?: throw Unsupported("영상 트랙이 없습니다")
            format = ex.getTrackFormat(track)
            ex.selectTrack(track)
            while (ex.sampleTime >= 0) {
                times.add(ex.sampleTime)
                keys.add(ex.sampleFlags and MediaExtractor.SAMPLE_FLAG_SYNC != 0)
                ex.advance()
            }
        } finally {
            ex.release()
        }
        count = times.size
        width = format.getInteger(MediaFormat.KEY_WIDTH)
        height = format.getInteger(MediaFormat.KEY_HEIGHT)
        fps = if (format.containsKey(MediaFormat.KEY_FRAME_RATE)) format.getInteger(MediaFormat.KEY_FRAME_RATE).toDouble()
        else if (count > 1) (count - 1) * 1e6 / (times.max() - times.min()) else 30.0
        format.setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, maxOf(format.getIntegerOr(MediaFormat.KEY_MAX_INPUT_SIZE, 0), width * height * 2))
    }

    override fun isKey(i: Int) = keys[i]

    override fun open(start: Int): SampleCursor {
        val ex = MediaExtractor()
        ex.setDataSource(context, uri, null)
        ex.selectTrack(track)
        ex.seekTo(times[start], MediaExtractor.SEEK_TO_CLOSEST_SYNC)
        val buf = ByteBuffer.allocate(format.getInteger(MediaFormat.KEY_MAX_INPUT_SIZE))
        return object : SampleCursor {
            override fun next(): ByteArray? {
                buf.clear()
                val n = ex.readSampleData(buf, 0)
                if (n < 0) return null
                ex.advance()
                return ByteArray(n).also { buf.get(it, 0, n) }
            }
            override fun close() = ex.release()
        }
    }
}

private fun MediaFormat.getIntegerOr(key: String, default: Int) = if (containsKey(key)) getInteger(key) else default

/** 디코딩한 프레임: 회색조(판독용)와 화면용 비트맵(필요할 때만) */
class Decoded(val index: Int, val gray: Mat, val bitmap: Bitmap?)

/**
 * MediaCodec으로 start 프레임부터 차례로 디코딩한다. 실제로는 직전 키프레임부터 넣고 앞부분은 버린다.
 * 출력 순서 = 프레임 번호(블랙박스 H.264는 B-프레임이 없다).
 */
class Decoder(private val samples: Samples, val start: Int) : Closeable {
    private val key = samples.keyAtOrBefore(start)
    private val cursor = samples.open(key)
    private val codec: MediaCodec = MediaCodec.createDecoderByType(samples.format.getString(MediaFormat.KEY_MIME)!!)
    private val info = MediaCodec.BufferInfo()
    private var inputDone = false
    private var outputDone = false
    private var queued = 0L
    private var color = YuvToRgb(full = false, standard = 0)
    /** 확인용: 디코더가 알려 준 색 정보 */
    var colorInfo = ""
        private set
    /** 다음에 나올 프레임 번호 */
    var next = key
        private set

    init {
        val f = MediaFormat()
        for (k in listOf(MediaFormat.KEY_MIME, MediaFormat.KEY_WIDTH, MediaFormat.KEY_HEIGHT, MediaFormat.KEY_MAX_INPUT_SIZE, "csd-0", "csd-1", "csd-2")) {
            if (!samples.format.containsKey(k)) continue
            when (k) {
                MediaFormat.KEY_MIME -> f.setString(k, samples.format.getString(k))
                "csd-0", "csd-1", "csd-2" -> f.setByteBuffer(k, samples.format.getByteBuffer(k)!!.duplicate())
                else -> f.setInteger(k, samples.format.getInteger(k))
            }
        }
        f.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
        codec.configure(f, null, null, 0)
        codec.start()
        while (next < start) if (!step(null, false)) break
    }

    /** 한 프레임 진행. out이 있으면 변환해서 넘긴다. 끝이면 false */
    private fun step(out: ((Image) -> Unit)?, wantBitmap: Boolean): Boolean {
        if (outputDone) return false
        while (true) {
            if (!inputDone) {
                val ii = codec.dequeueInputBuffer(2000)
                if (ii >= 0) {
                    val data = cursor.next()
                    if (data == null) {
                        codec.queueInputBuffer(ii, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                        inputDone = true
                    } else {
                        val b = codec.getInputBuffer(ii)!!
                        b.clear()
                        b.put(data)
                        codec.queueInputBuffer(ii, 0, data.size, (queued++ * 1e6 / samples.fps).toLong(), 0)
                    }
                }
            }
            val oi = codec.dequeueOutputBuffer(info, 2000)
            if (oi == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                val of = codec.outputFormat
                color = YuvToRgb(of.getIntegerOr(MediaFormat.KEY_COLOR_RANGE, 0) == MediaFormat.COLOR_RANGE_FULL,
                    of.getIntegerOr(MediaFormat.KEY_COLOR_STANDARD, 0))
                colorInfo = "range=${of.getIntegerOr(MediaFormat.KEY_COLOR_RANGE, -1)} standard=${of.getIntegerOr(MediaFormat.KEY_COLOR_STANDARD, -1)} " +
                    "format=${of.getIntegerOr(MediaFormat.KEY_COLOR_FORMAT, -1)} codec=${codec.name}"
            } else if (oi >= 0) {
                val eos = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                if (info.size > 0 || !eos) {
                    if (out != null) codec.getOutputImage(oi)?.use { out(it) }
                    codec.releaseOutputBuffer(oi, false)
                    next++
                    if (eos) outputDone = true
                    return true
                }
                codec.releaseOutputBuffer(oi, false)
                outputDone = true
                return false
            }
        }
    }

    fun read(wantBitmap: Boolean): Decoded? {
        var result: Decoded? = null
        val index = next
        val ok = step({ img -> result = convert(index, img, wantBitmap) }, wantBitmap)
        return if (ok) result else null
    }

    fun skip(): Boolean = step(null, false)

    /** 확인용: 다음 프레임의 원본 I420 */
    fun rawI420(): ByteArray? {
        var out: ByteArray? = null
        step({ img ->
            val c = img.cropRect; val w = c.width(); val h = c.height()
            val o = ByteArray(w * h * 3 / 2)
            val p = img.planes
            copyPlane(p[0].buffer, p[0].rowStride, p[0].pixelStride, c.left, c.top, w, h, o, 0)
            copyPlane(p[1].buffer, p[1].rowStride, p[1].pixelStride, c.left / 2, c.top / 2, w / 2, h / 2, o, w * h)
            copyPlane(p[2].buffer, p[2].rowStride, p[2].pixelStride, c.left / 2, c.top / 2, w / 2, h / 2, o, w * h + w * h / 4)
            out = o
        }, false)
        return out
    }

    private fun convert(index: Int, img: Image, wantBitmap: Boolean): Decoded {
        val crop = img.cropRect
        val w = crop.width()
        val h = crop.height()
        val cw = (w + 1) / 2
        val ch = (h + 1) / 2
        val p = img.planes
        val y = ByteArray(w * h)
        val u = ByteArray(cw * ch)
        val v = ByteArray(cw * ch)
        copyPlane(p[0].buffer, p[0].rowStride, p[0].pixelStride, crop.left, crop.top, w, h, y)
        copyPlane(p[1].buffer, p[1].rowStride, p[1].pixelStride, crop.left / 2, crop.top / 2, cw, ch, u)
        copyPlane(p[2].buffer, p[2].rowStride, p[2].pixelStride, crop.left / 2, crop.top / 2, cw, ch, v)
        val rgb = if (wantBitmap) IntArray(w * h) else null
        val gray = color.convert(y, u, v, w, h, rgb)
        val g = Mat(h, w, CvType.CV_8U)
        g.put(0, 0, gray)
        val bmp = rgb?.let { Bitmap.createBitmap(it, w, h, Bitmap.Config.ARGB_8888) }
        return Decoded(index, g, bmp)
    }

    override fun close() {
        try { codec.stop() } catch (_: Exception) {}
        codec.release()
        cursor.close()
    }

    companion object {
        private fun copyPlane(buf: ByteBuffer, rowStride: Int, pixelStride: Int, left: Int, top: Int, w: Int, h: Int, out: ByteArray, at: Int = 0) {
            val b = buf.duplicate()
            if (pixelStride == 1) {
                for (r in 0 until h) {
                    b.position((top + r) * rowStride + left)
                    b.get(out, at + r * w, w)
                }
            } else {
                val row = ByteArray(rowStride)
                for (r in 0 until h) {
                    val pos = (top + r) * rowStride + left * pixelStride
                    b.position(pos)
                    val n = minOf(rowStride, b.remaining())
                    b.get(row, 0, n)
                    for (c in 0 until w) out[at + r * w + c] = row[c * pixelStride]
                }
            }
        }
    }
}

/** 한 채널을 판독 엔진의 Video로 */
class ChannelVideo(val samples: Samples, val label: String) : Video {
    override val frameCount get() = samples.count
    override val fps get() = samples.fps
    override val width get() = samples.width
    override val height get() = samples.height

    override fun open(start: Int): Frames {
        val d = Decoder(samples, start)
        return object : Frames {
            override fun read() = d.read(false)?.gray
            override fun grab() = d.skip()
            override fun close() = d.close()
        }
    }

    override fun close() {}
}

/** 열린 영상 파일. AVI면 채널(영상 스트림)마다 ChannelVideo. */
class VideoFile(private val context: Context, val uri: Uri, val name: String) : Closeable {
    private val pfd: ParcelFileDescriptor = context.contentResolver.openFileDescriptor(uri, "r")
        ?: throw IllegalArgumentException("파일을 열 수 없습니다")
    private val channel = FileInputStream(pfd.fileDescriptor).channel
    val source = object : ByteSource {
        override val size = channel.size()
        override fun read(pos: Long, n: Int): ByteArray {
            // 파일 밖을 읽으려 하면 0으로 채운 배열을 돌려주지 않고 실패한다(잘린 파일).
            if (pos < 0 || n < 0 || pos > size || n > size - pos) throw java.io.EOFException("영상 파일 범위 밖을 읽으려 했습니다")
            val buf = ByteBuffer.allocate(n)
            var p = pos
            while (buf.hasRemaining()) {
                val r = channel.read(buf, p)
                if (r <= 0) throw java.io.EOFException("영상 파일을 끝까지 읽지 못했습니다")
                p += r
            }
            return buf.array()
        }
    }
    val avi: Avi? = try { Avi.parse(source) } catch (e: Unsupported) { null }
    val channels: List<ChannelVideo>

    init {
        channels = if (avi != null && avi.videoStreams.isNotEmpty()) avi.describe().map { (i, label) -> ChannelVideo(AviSamples(avi, i), label) }
        else listOf(ChannelVideo(ExtractorSamples(context, uri), "채널 1"))
    }

    override fun close() {
        channel.close()
        pfd.close()
    }
}

/**
 * 파이썬 판(OpenCV의 FFmpeg 읽기 → BGR → 회색)과 화소 단위로 같은 변환.
 * FFmpeg swscale의 yuv2rgb 표(색차 2x2 공유, 항마다 내림)를 그대로 따르고, 회색은 OpenCV BGR2GRAY의 15비트 계수.
 * 블랙박스 영상(BT.709 전체 범위)에서 FFmpeg 출력과 100% 일치를 확인했다.
 */
class YuvToRgb(full: Boolean, standard: Int) {
    private val offR = IntArray(256)
    private val offB = IntArray(256)
    private val offGU = IntArray(256)
    private val offGV = IntArray(256)
    /** 휘도 + 색차 항 → 0~255 (범위 밖은 자름). 인덱스는 t + 512 */
    private val luma = IntArray(1536)

    init {
        // FFmpeg ff_yuv2rgb_coeffs: crv, cbu, cgu, cgv
        val tab = when (standard) {
            MediaFormat.COLOR_STANDARD_BT709 -> longArrayOf(117489, 138438, 13975, 34925)
            MediaFormat.COLOR_STANDARD_BT2020 -> longArrayOf(110013, 140363, 12277, 42626)
            else -> longArrayOf(104597, 132201, 25675, 53279)  // 정보 없음·BT.601: FFmpeg 기본값
        }
        var crv = tab[0]; var cbu = tab[1]; var cgu = -tab[2]; var cgv = -tab[3]
        if (full) { crv = crv * 224 / 255; cbu = cbu * 224 / 255; cgu = cgu * 224 / 255; cgv = cgv * 224 / 255 }
        for (c in 0 until 256) {
            offR[c] = Math.floorDiv((c - 128) * crv, 65536L).toInt()
            offB[c] = Math.floorDiv((c - 128) * cbu, 65536L).toInt()
            offGU[c] = Math.floorDiv((c - 128) * cgu, 65536L).toInt()
            offGV[c] = Math.floorDiv((c - 128) * cgv, 65536L).toInt()
        }
        val cy = if (full) 65536L else 65536L * 255 / 219
        val oy = if (full) 0L else 16L shl 16
        for (i in luma.indices) {
            val t = (i - 512).toLong()
            luma[i] = ((t * cy - oy + 0x8000) shr 16).coerceIn(0, 255).toInt()
        }
    }

    /** 회색조를 돌려주고, rgb가 있으면 화면용 ARGB도 채운다. */
    fun convert(y: ByteArray, u: ByteArray, v: ByteArray, w: Int, h: Int, rgb: IntArray?): ByteArray {
        val gray = ByteArray(w * h)
        val cw = (w + 1) / 2
        for (r in 0 until h) {
            val row = r * w
            val crow = (r shr 1) * cw
            for (c in 0 until w) {
                val k = crow + (c shr 1)
                val uu = u[k].toInt() and 255
                val vv = v[k].toInt() and 255
                val t = (y[row + c].toInt() and 255) + 512
                val R = luma[t + offR[vv]]
                val G = luma[t + offGU[uu] + offGV[vv]]
                val B = luma[t + offB[uu]]
                gray[row + c] = ((B * 3735 + G * 19235 + R * 9798 + 16384) shr 15).toByte()
                if (rgb != null) rgb[row + c] = (0xFF shl 24) or (R shl 16) or (G shl 8) or B
            }
        }
        return gray
    }
}
