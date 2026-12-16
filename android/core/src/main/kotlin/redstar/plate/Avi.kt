package redstar.plate

import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

// channels.py 대응: 블랙박스 다채널 AVI를 직접 읽고(채널별 H.264 조각), 구간을 원본 그대로 잘라 쓴다.

const val KEYFRAME = 0x10
const val MAX_HEADER = 16 shl 20  // 헤더(hdrl) 크기 상한. 실제 블랙박스는 수 KB
const val MAX_SAMPLE = 64 shl 20  // 영상 한 조각 크기 상한. 4K 키프레임도 수 MB
const val MAX_ENTRIES = 1 shl 20  // 조각 수 상한(약 105만). 두 채널 30fps 4시간 분량
const val MAX_INDEX = 16 * MAX_ENTRIES  // idx1 크기 상한(16MiB)

class Unsupported(message: String) : Exception(message)

/** 임의 위치 읽기가 되는 파일 (안드로이드는 FileChannel, PC는 RandomAccessFile). */
interface ByteSource {
    val size: Long
    fun read(pos: Long, n: Int): ByteArray
}

class Chunk(val fourcc: String, val flags: Int, val pos: Long, val size: Int)

class AviStream(val raw: ByteArray, val type: String, val scale: Int, val rate: Int, val strf: ByteArray) {
    val width get() = if (strf.size >= 12) le(strf, 4) else 0
    val height get() = if (strf.size >= 12) Math.abs(le(strf, 8)) else 0
    val handler get() = if (strf.size >= 20) String(strf, 16, 4, Charsets.ISO_8859_1) else ""
}

private fun le(b: ByteArray, at: Int): Int = ByteBuffer.wrap(b, at, 4).order(ByteOrder.LITTLE_ENDIAN).int
private fun fourcc(b: ByteArray, at: Int) = String(b, at, 4, Charsets.ISO_8859_1)

class Avi(val source: ByteSource, val avih: ByteArray, val streams: List<AviStream>, val entries: List<Chunk>) {
    /** 스트림 번호 → 조각들(파일 순서) */
    val byStream: Map<Int, List<Chunk>> = entries.filter { it.fourcc.take(2).all(Char::isDigit) }.groupBy { it.fourcc.take(2).toInt() }

    val videoStreams: List<Int> get() = streams.indices.filter { streams[it].type == "vids" && byStream[it]?.isNotEmpty() == true }

    fun fps(stream: Int): Double = streams[stream].rate.toDouble() / streams[stream].scale

    /** 조각 내용(헤더 8바이트 제외) */
    fun data(c: Chunk): ByteArray = source.read(c.pos + 8, c.size)

    companion object {
        /** [start, end) 안의 조각들. 크기는 부호 없는 32비트(Long). end를 넘는 조각에서 멈추고,
         *  partial이면 그 조각을 end까지로 잘라 한 번 돌려준다(전원이 끊겨 잘린 파일의 movi). channels.py와 같은 규칙. */
        private fun chunks(src: ByteSource, start: Long, end: Long, partial: Boolean = false): Sequence<Triple<String, Long, Long>> = sequence {
            var pos = start
            while (pos + 8 <= end) {
                val h = src.read(pos, 8)
                val n = le(h, 4).toLong() and 0xffffffffL
                if (n > end - pos - 8) {
                    if (partial) yield(Triple(fourcc(h, 0), pos, end - pos - 8))
                    break
                }
                yield(Triple(fourcc(h, 0), pos, n))
                pos += 8L + n + (n and 1L)
            }
        }

        private fun ByteSource.bytes(pos: Long, n: Long): ByteArray {
            if (n > MAX_HEADER) throw Unsupported("AVI 헤더가 비정상적으로 큽니다")
            return read(pos, n.toInt())
        }

        fun parse(src: ByteSource): Avi {
            if (src.size < 12) throw Unsupported("AVI 파일이 아닙니다")
            val head = src.read(0, 12)
            if (fourcc(head, 0) != "RIFF" || fourcc(head, 8) != "AVI ") throw Unsupported("AVI 파일이 아닙니다")
            val size = src.size
            var hdrl: Pair<Long, Long>? = null
            var movi: Pair<Long, Long>? = null
            var idx1: Pair<Long, Long>? = null
            for ((cc, pos, n) in chunks(src, 12, size, partial = true)) {
                if (cc == "LIST" && n >= 4) {
                    when (fourcc(src.read(pos + 8, 4), 0)) {
                        "hdrl" -> hdrl = pos to n
                        "movi" -> movi = pos to n
                    }
                } else if (cc == "idx1") idx1 = pos to n
            }
            val riffEnd = minOf(size, 8 + (le(head, 4).toLong() and 0xffffffffL) + 1)
            if (riffEnd < size - 1) throw Unsupported("여러 RIFF로 된 대용량(OpenDML) AVI는 지원하지 않습니다")
            if (hdrl == null || movi == null) throw Unsupported("AVI 헤더가 없습니다")
            if (hdrl.second > MAX_HEADER) throw Unsupported("AVI 헤더가 비정상적으로 큽니다")
            var avih: ByteArray? = null
            val streams = ArrayList<AviStream>()
            for ((cc, pos, n) in chunks(src, hdrl.first + 12, hdrl.first + 8 + hdrl.second)) {
                val data = src.bytes(pos + 8, n)
                if (cc == "avih") avih = data
                else if (cc == "LIST" && n >= 4 && fourcc(data, 0) == "strl") {
                    val parts = HashMap<String, ByteArray>()
                    for ((c2, p, m) in chunks(src, pos + 12, pos + 8 + n)) parts[c2] = src.bytes(p + 8, m)
                    if ("indx" in parts) throw Unsupported("OpenDML 색인 AVI는 지원하지 않습니다")
                    val strh = parts["strh"] ?: ByteArray(0)
                    if (strh.size < 28) throw Unsupported("AVI 스트림 헤더가 손상되었습니다")
                    streams.add(AviStream(data, if (strh.size >= 4) fourcc(strh, 0) else "",
                        (if (strh.size >= 24) le(strh, 20) else 0).takeIf { it != 0 } ?: 1,
                        (if (strh.size >= 28) le(strh, 24) else 0).takeIf { it != 0 } ?: 1,
                        parts["strf"] ?: ByteArray(0)))
                }
            }
            if (avih == null) throw Unsupported("avih 헤더가 없습니다")
            val base = movi.first + 8  // 'movi' 글자 위치: idx1 위치는 여기 기준
            val moviEnd = movi.first + 8 + movi.second
            var entries = ArrayList<Chunk>()
            if (idx1 != null) {
                if (idx1.second > MAX_INDEX) throw Unsupported("AVI 색인이 비정상적으로 큽니다")
                entries = index(src, src.read(idx1.first + 8, (idx1.second - idx1.second % 16).toInt()), base, moviEnd)
            }
            if (entries.isEmpty()) {
                // 색인이 없거나 쓸 항목이 없으면 movi를 훑는다(모두 키프레임으로 간주)
                for ((cc, pos, n) in chunks(src, movi.first + 12, moviEnd)) {
                    if (cc != "LIST" && n <= MAX_SAMPLE) entries.add(Chunk(cc, KEYFRAME, pos, n.toInt()))
                    if (entries.size > MAX_ENTRIES) throw Unsupported("AVI 조각이 너무 많습니다")
                }
            }
            return Avi(src, avih, streams, entries)
        }

        /** idx1 항목 중 실제 조각 머리와 맞는 것만, 같은 위치는 한 번만. 크기는 조각 머리의 값(실제 데이터 길이).
         *  맞는다 = fourcc가 같고 색인 크기가 머리 크기 또는 짝수 맞춤 바이트를 더한 크기(일부 블랙박스는 홀수 조각의
         *  색인 크기에 맞춤 바이트를 넣는다). 상대(movi 기준)·절대 위치는 앞쪽 32개 항목이 더 많이 맞는 쪽.
         *  channels.py _index()와 같은 규칙. */
        private fun index(src: ByteSource, raw: ByteArray, base: Long, moviEnd: Long): ArrayList<Chunk> {
            val bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
            val count = raw.size / 16
            fun off(i: Int) = bb.getInt(i * 16 + 8).toLong() and 0xffffffffL
            fun len(i: Int) = bb.getInt(i * 16 + 12).toLong() and 0xffffffffL
            fun sizeAt(pos: Long, i: Int): Int? {
                if (pos < base + 4 || pos + 8 > moviEnd) return null
                val h = src.read(pos, 8)
                val hn = le(h, 4).toLong() and 0xffffffffL
                val n = len(i)
                if (fourcc(h, 0) != fourcc(raw, i * 16) || (n != hn && n != hn + (hn and 1L)) || pos + 8 + hn > moviEnd) return null
                return hn.toInt()
            }
            fun fits(add: Long) = (0 until minOf(count, 32)).count { sizeAt(off(it) + add, it) != null }
            val add = if (fits(base) >= fits(0)) base else 0L
            val out = ArrayList<Chunk>(count)
            val seen = HashSet<Long>(count * 2)
            for (i in 0 until count) {
                val pos = off(i) + add
                // 손상된 항목(다른 조각·다른 크기·movi 밖·너무 큼)과 중복 위치는 버린다
                if (pos in seen || len(i) > MAX_SAMPLE) continue
                val m = sizeAt(pos, i) ?: continue
                seen.add(pos)
                out.add(Chunk(fourcc(raw, i * 16), bb.getInt(i * 16 + 4), pos, m))
            }
            return out
        }
    }

    /** 채널 이름들: [(스트림 번호, "채널 1  (2560x1440)")] */
    fun describe(): List<Pair<Int, String>> = videoStreams.mapIndexed { k, i ->
        val s = streams[i]
        i to ("채널 ${k + 1}" + if (s.width > 0) "  (${s.width}x${s.height})" else "")
    }

    /** [start, end]초 구간에 드는 조각. 영상은 시작 직전 키프레임부터. */
    private fun select(keep: List<Int>, start: Double?, end: Double?): Map<Int, Map<Long, Pair<Int, Int>>> {
        val chosen = LinkedHashMap<Int, Map<Long, Pair<Int, Int>>>()
        for (i in keep) {
            val s = streams[i]
            val rows = byStream[i] ?: emptyList()
            val per = s.scale.toDouble() / s.rate
            var lo = 0
            var hi = rows.size - 1
            if (start != null) {
                var first = minOf(rows.size - 1, maxOf(0, (start / per + 1e-6).toInt()))
                if (s.type == "vids") while (first > 0 && rows[first].flags and KEYFRAME == 0) first--
                lo = first
            }
            if (end != null) hi = minOf(rows.size - 1, (end / per + 1e-6).toInt())
            val m = LinkedHashMap<Long, Pair<Int, Int>>()
            for (j in lo..hi) m[rows[j].pos] = rows[j].flags to (j - lo)
            chosen[i] = m
        }
        return chosen
    }

    /** keep 스트림만, [start, end]초 구간을 재압축 없이 AVI로 쓴다. 쓴 바이트 수를 돌려준다. */
    fun write(out: OutputStream, keep: List<Int>, start: Double? = null, end: Double? = null, progress: Progress = {}): Long {
        val chosen = select(keep, start, end)
        if (chosen.values.all { it.isEmpty() }) throw IllegalArgumentException("저장할 프레임이 없습니다")
        val newId = keep.withIndex().associate { (k, i) -> i to k }
        val order = entries.filter { c ->
            c.fourcc.take(2).all(Char::isDigit) && chosen[c.fourcc.take(2).toInt()]?.containsKey(c.pos) == true
        }.sortedBy { it.pos }
        val head = avih.copyOf()
        val hb = ByteBuffer.wrap(head).order(ByteOrder.LITTLE_ENDIAN)
        val firstVideo = keep.firstOrNull { streams[it].type == "vids" } ?: keep[0]
        hb.putInt(16, chosen[firstVideo]!!.size)  // dwTotalFrames
        hb.putInt(24, keep.size)  // dwStreams
        val fv = streams[firstVideo]
        if (fv.type == "vids" && fv.strf.size >= 12 && head.size >= 40) {
            hb.putInt(32, fv.width); hb.putInt(36, fv.height)
        }
        val hdrl = java.io.ByteArrayOutputStream()
        fun put(o: OutputStream, cc: String, n: Int) {
            o.write(cc.toByteArray(Charsets.ISO_8859_1))
            o.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(n).array())
        }
        put(hdrl, "avih", head.size); hdrl.write(head)
        for (i in keep) {
            val raw = streams[i].raw.copyOf()
            val rb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
            var p = 4L
            while (p + 8 <= raw.size) {
                val at = p.toInt()
                val cc = fourcc(raw, at)
                // 크기는 부호 없는 32비트. 범위를 넘는 조각에서 멈춘다(읽기 chunks()와 같은 규칙)
                val m = rb.getInt(at + 4).toLong() and 0xffffffffL
                if (m > raw.size - p - 8) break
                if (cc == "strh" && m >= 36) rb.putInt(at + 8 + 32, chosen[i]!!.size)  // dwLength
                p += 8 + m + (m and 1L)
            }
            put(hdrl, "LIST", raw.size); hdrl.write(raw)
        }
        val hdrlBytes = hdrl.toByteArray()
        // 크기를 먼저 계산해 앞에서부터 한 번에 쓴다(되돌아가 고쳐 쓰지 않음).
        val moviPayload = 4L + order.sumOf { 8L + it.size + (it.size and 1) }
        val total = 4L + (8 + 4 + hdrlBytes.size) + (8 + moviPayload) + (8 + 16L * order.size)
        put(out, "RIFF", total.toInt()); out.write("AVI ".toByteArray())
        put(out, "LIST", hdrlBytes.size + 4); out.write("hdrl".toByteArray()); out.write(hdrlBytes)
        put(out, "LIST", moviPayload.toInt()); out.write("movi".toByteArray())
        val index = ByteBuffer.allocate(16 * order.size).order(ByteOrder.LITTLE_ENDIAN)
        var offset = 4L
        for ((k, c) in order.withIndex()) {
            val i = c.fourcc.take(2).toInt()
            val cc = "%02d".format(newId[i]) + c.fourcc.substring(2)
            index.put(cc.toByteArray(Charsets.ISO_8859_1)).putInt(chosen[i]!![c.pos]!!.first).putInt(offset.toInt()).putInt(c.size)
            put(out, cc, c.size)
            out.write(data(c))
            if (c.size and 1 == 1) out.write(0)
            offset += 8 + c.size + (c.size and 1)
            if (k % 200 == 0) progress("구간 저장 중   ${k + 1} / ${order.size}")
        }
        put(out, "idx1", 16 * order.size); out.write(index.array())
        return 8 + total
    }
}
