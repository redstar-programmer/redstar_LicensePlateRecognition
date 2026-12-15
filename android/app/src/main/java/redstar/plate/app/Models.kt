package redstar.plate.app

import android.content.Context
import redstar.plate.Engine
import java.io.File

/** APK에 넣은 모델을 처음 한 번 앱 저장소로 복사한다(ONNX Runtime은 파일 경로로 연다). */
object Models {
    fun install(context: Context, progress: (String) -> Unit): File {
        val dir = File(context.filesDir, "models")
        dir.mkdirs()
        for ((k, name) in Engine.ALL.withIndex()) {
            val target = File(dir, name)
            val size = context.assets.openFd("models/$name").use { it.length }
            if (target.isFile && target.length() == size) continue
            progress("모델 준비 중 (처음 한 번)  ${k + 1} / ${Engine.ALL.size}")
            val tmp = File(dir, "$name.part")
            context.assets.open("models/$name").use { input -> tmp.outputStream().use { input.copyTo(it, 1 shl 20) } }
            if (!tmp.renameTo(target)) throw IllegalStateException("모델 복사 실패: $name")
        }
        return dir
    }
}
