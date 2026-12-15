package redstar.plate

import org.opencv.core.Mat
import java.io.Closeable

/** 한 채널의 영상. 프레임은 회색조(8비트) Mat으로 준다. */
interface Video : Closeable {
    val frameCount: Int
    val fps: Double
    val width: Int
    val height: Int

    /** start 프레임부터 차례로 읽는다. */
    fun open(start: Int): Frames
}

interface Frames : Closeable {
    /** 다음 프레임(회색조). 끝이면 null. 받은 쪽이 release한다. */
    fun read(): Mat?

    /** 다음 프레임을 건너뛴다(변환하지 않음). 끝이면 false. */
    fun grab(): Boolean
}

typealias Progress = (String) -> Unit
typealias Stop = () -> Boolean

class Cancelled : RuntimeException("중지됨")
