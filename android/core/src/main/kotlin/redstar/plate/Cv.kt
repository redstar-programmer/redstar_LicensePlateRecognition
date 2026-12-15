package redstar.plate

import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Rect
import java.lang.reflect.Method

/**
 * OpenCV 5에서 imgproc → geometry로 옮겨진 함수들. 앱은 5.1(파이썬 판과 같은 버전),
 * PC 확인용은 4.x를 쓰므로 실행 중 있는 쪽을 찾아 부른다.
 */
object Cv {
    private val owner: Class<*> = try {
        Class.forName("org.opencv.geometry.Geometry")
    } catch (e: ClassNotFoundException) {
        Class.forName("org.opencv.imgproc.Imgproc")
    }
    private val rotation: Method = owner.getMethod("getRotationMatrix2D", Point::class.java, Double::class.javaPrimitiveType, Double::class.javaPrimitiveType)
    private val area: Method = owner.getMethod("contourArea", Mat::class.java)
    private val bounds: Method = owner.getMethod("boundingRect", Mat::class.java)

    fun getRotationMatrix2D(center: Point, angle: Double, scale: Double) = rotation.invoke(null, center, angle, scale) as Mat
    fun contourArea(c: Mat) = area.invoke(null, c) as Double
    fun boundingRect(c: Mat) = bounds.invoke(null, c) as Rect
}
