package redstar.plate.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.Uri
import android.os.IBinder
import android.util.Log
import org.opencv.android.OpenCVLoader
import redstar.plate.Engine
import redstar.plate.analyze
import redstar.plate.scan
import java.io.File
import redstar.plate.bytes
import redstar.plate.floats
import redstar.plate.slice

/**
 * 디버그 빌드 전용. 화면을 띄우지 않고 돈다(폰 사용을 방해하지 않게):
 * adb shell am start-foreground-service -n redstar.licenseplate/redstar.plate.app.SelfTestService --es mode cases|scan|dump|yuv
 * 앱 전용 폴더(files)의 cases.tsv와 영상을 읽고, 결과를 files/selftest.txt와 logcat(SelfTest)에 남긴다.
 */
class SelfTestService : Service() {
    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent, flags: Int, startId: Int): Int {
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel("selftest", "자체 시험", NotificationManager.IMPORTANCE_LOW))
        startForeground(2, Notification.Builder(this, "selftest").setSmallIcon(R.drawable.ic_stat).setContentTitle("자체 시험 중").build(),
            ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        OpenCVLoader.initLocal()
        val lock = getSystemService(android.os.PowerManager::class.java).newWakeLock(android.os.PowerManager.PARTIAL_WAKE_LOCK, "plate:selftest")
        lock.acquire(60 * 60 * 1000L)
        val mode = intent.getStringExtra("mode") ?: "cases"
        val channel = intent.getIntExtra("channel", 0)
        val dir = getExternalFilesDir(null)!!
        val out = File(dir, "selftest.txt")
        out.writeText("")
        fun say(s: String) {
            Log.i("SelfTest", s)
            out.appendText(s + "\n")
        }
        Thread {
            try {
                val xnn = intent.getStringExtra("xnn") ?: ""
                val dt = intent.getIntExtra("dthreads", 4)
                val engine = Engine(Models.install(this) {}, dt, 2) { o, file ->
                    if (xnn == "all" || (xnn == "plate" && file == Engine.PLATE)) o.addXnnpack(mapOf("intra_op_num_threads" to dt.toString()))
                }
                say("xnn=$xnn dthreads=$dt")
                val t0 = System.currentTimeMillis()
                when (mode) {
                    "cases" -> {
                        var same = 0; var total = 0
                        val detail = intent.getBooleanExtra("detail", false)
                        for (line in File(dir, intent.getStringExtra("file") ?: "cases.tsv").readLines()) {
                            if (line.isBlank()) continue
                            val p = line.split('\t')
                            val f = VideoFile(this, Uri.fromFile(File(dir, p[1])), p[1])
                            val t = System.currentTimeMillis()
                            val a = analyze(engine, f.channels[0], p[2].toInt(), p[3].split(',').map { it.toInt() }.toIntArray(), p[4].toInt())
                            total++
                            if (a.candidate == p[5]) same++
                            say("${p[0]}  android=${a.candidate} python=${p[5]} ${if (a.candidate == p[5]) "같음" else "다름"}  " +
                                "ocr=${a.ocrCandidate}/${p[6]} tracked=${a.frames.size}/${p[7]} aligned=${a.study.selected.size}/${p[8]} " +
                                "rate=${a.agreement?.rate} ${(System.currentTimeMillis() - t) / 1000.0}s")
                            if (detail) {
                                say("  slots ${String(a.slots.map { it.choice }.toCharArray())} study ${a.study.candidate} studyocr ${a.study.ocrCandidate}")
                                say("  chosen reads " + a.frames.filter { it.read != null }.joinToString { "(${it.frame}, '${it.read!!.full}', '${it.read!!.tail}', '${it.read!!.head}')" })
                                say("  inputs " + a.study.inputs.joinToString { "(${it.frame}, ${"%.2f".format(it.quality)}, ${it.matrix != null})" })
                            }
                            f.close()
                        }
                        say("같음 $same / $total")
                    }
                    "dump" -> {
                        val f = VideoFile(this, Uri.fromFile(File(dir, intent.getStringExtra("video")!!)), "v")
                        val frame = intent.getIntExtra("frame", 450)
                        Decoder(f.channels[channel].samples, frame).use { d -> d.read(false); say(d.colorInfo) }
                        f.channels[channel].open(frame).use { fr ->
                            val g = fr.read()!!
                            val px = ByteArray(g.cols() * g.rows()); g.get(0, 0, px)
                            File(dir, "frame.gray").writeBytes(px)
                            say("dump ${g.cols()}x${g.rows()}")
                        }
                    }
                    "yuv" -> {
                        val f = VideoFile(this, Uri.fromFile(File(dir, intent.getStringExtra("video")!!)), "v")
                        for (frame in listOf(450, 434)) {
                            Decoder(f.channels[channel].samples, frame).use { d -> File(dir, "f$frame.i420").writeBytes(d.rawI420()!!); say(d.colorInfo) }
                        }
                        say("yuv")
                    }
                    "bench" -> {
                        val f = VideoFile(this, Uri.fromFile(File(dir, intent.getStringExtra("video")!!)), "v")
                        var t = System.currentTimeMillis()
                        var n = 0
                        val frames = ArrayList<org.opencv.core.Mat>()
                        f.channels[0].open(0).use { fr -> for (i in 0 until 900) { if (i % 5 == 0) { val g = fr.read() ?: break; if (frames.size < 10) frames.add(g) else g.release(); n++ } else fr.grab() } }
                        say("디코딩+변환 900프레임(변환 $n): ${(System.currentTimeMillis() - t)}ms")
                        t = System.currentTimeMillis()
                        for (g in frames) redstar.plate.detectFrame(engine, g)
                        say("번호판 검출 10프레임: ${(System.currentTimeMillis() - t)}ms (첫 실행 포함)")
                        t = System.currentTimeMillis()
                        for (g in frames) redstar.plate.detectFrame(engine, g)
                        say("번호판 검출 10프레임: ${(System.currentTimeMillis() - t)}ms")
                        val pool = java.util.concurrent.Executors.newFixedThreadPool(2)
                        t = System.currentTimeMillis()
                        frames.map { g -> pool.submit<Any> { redstar.plate.detectFrame(engine, g) } }.forEach { it.get() }
                        say("번호판 검출 10프레임(2병렬): ${(System.currentTimeMillis() - t)}ms")
                        pool.shutdown()
                    }
                    "scan" -> {
                        val name = intent.getStringExtra("video")!!
                        val f = VideoFile(this, Uri.fromFile(File(dir, name)), name)
                        say(f.channels.joinToString { it.label })
                        val found = scan(engine, f.channels[channel], workers = 2)
                        for (r in found) say("${r.first}..${r.last} best=${r.best} box=${r.box.toList()} hits=${r.hits.size} ${r.label}")
                        say("${found.size}개 스캔 ${(System.currentTimeMillis() - t0) / 1000.0}초")
                        for (r in found) {
                            val a = analyze(engine, f.channels[channel], r.best, r.box, 30)
                            say("상세 ${r.first} ${a.candidate} rate=${a.agreement?.rate}")
                        }
                    }
                }
                say("끝 ${(System.currentTimeMillis() - t0) / 1000.0}초")
            } catch (t: Throwable) {
                say("오류 " + Log.getStackTraceString(t))
            } finally {
                finish(lock)
            }
        }.also { it.start() }
        return START_NOT_STICKY
    }

    private fun finish(lock: android.os.PowerManager.WakeLock) {
        lock.release()
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }
}
