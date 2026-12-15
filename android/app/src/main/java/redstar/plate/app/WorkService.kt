package redstar.plate.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager

/**
 * 번호판 식별·상세 식별이 도는 동안만 켜 두는 포그라운드 서비스.
 * 작업 자체는 화면(MainActivity)의 스레드에서 돌고, 이 서비스는 다른 앱으로 가거나 화면이 꺼져도
 * 안드로이드가 앱을 멈추지(동결) 않게 붙잡아 두고 진행 상황을 알림으로 보여 준다.
 */
class WorkService : Service() {
    companion object {
        private const val CHANNEL = "work"
        private const val ID = 1

        fun start(context: Context, text: String) {
            val i = Intent(context, WorkService::class.java).putExtra("text", text)
            if (Build.VERSION.SDK_INT >= 26) context.startForegroundService(i) else context.startService(i)
        }

        fun update(context: Context, text: String) {
            context.getSystemService(NotificationManager::class.java).notify(ID, build(context, text))
        }

        fun stop(context: Context) = context.stopService(Intent(context, WorkService::class.java))

        private fun build(context: Context, text: String): Notification {
            val nm = context.getSystemService(NotificationManager::class.java)
            if (nm.getNotificationChannel(CHANNEL) == null) {
                nm.createNotificationChannel(NotificationChannel(CHANNEL, "분석 진행", NotificationManager.IMPORTANCE_LOW))
            }
            val open = PendingIntent.getActivity(context, 0,
                Intent(context, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP),
                PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
            return Notification.Builder(context, CHANNEL)
                .setSmallIcon(R.drawable.ic_stat)
                .setContentTitle("번호판 분석")
                .setContentText(text)
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .setContentIntent(open)
                .build()
        }
    }

    private var lock: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val n = build(this, intent?.getStringExtra("text") ?: "분석 중")
        if (Build.VERSION.SDK_INT >= 29) startForeground(ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        else startForeground(ID, n)
        if (lock == null) {
            lock = getSystemService(PowerManager::class.java).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "plate:work").apply {
                setReferenceCounted(false)
                acquire(6 * 60 * 60 * 1000L)
            }
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        lock?.release()
        lock = null
        super.onDestroy()
    }
}
