package redstar.plate.app

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.os.Build
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.OpenableColumns
import android.text.TextUtils
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.BaseAdapter
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ListView
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Mat
import redstar.plate.Analysis
import redstar.plate.Cancelled
import redstar.plate.Engine
import redstar.plate.PlateTrack
import redstar.plate.analyze
import redstar.plate.boxAt
import redstar.plate.refineBox
import redstar.plate.scan
import redstar.plate.slice
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

private const val TEAL = 0xFF0F766E.toInt()
private const val INK = 0xFF1F2937.toInt()
private const val MUTED = 0xFF6B7280.toInt()
private const val OPEN_VIDEO = 1
private const val SAVE_SEGMENT = 2

class MainActivity : Activity() {
    /** 채널마다 따로 두는 상태: 스캔 결과, 개별 상세 식별 결과, 화면 디코더 */
    private class Channel(val video: ChannelVideo) {
        @Volatile var tracks: List<PlateTrack>? = null
        val scanning = AtomicBoolean(false)
        var stop = AtomicBoolean(false)
        @Volatile var manual: Analysis? = null
        var player: Decoder? = null
        var scanNote = ""
    }

    private val main = Handler(Looper.getMainLooper())
    private val workers = Executors.newCachedThreadPool()
    private val display = Executors.newSingleThreadExecutor()
    private val wanted = AtomicInteger(-1)

    @Volatile private var engine: Engine? = null
    private var file: VideoFile? = null
    private var channels: List<Channel> = emptyList()
    private var current = 0
    private val channel get() = channels.getOrNull(current)
    private var index = 0
    private var gray: Mat? = null
    private var selected: PlateTrack? = null
    private var shown: Analysis? = null
    private val manualBusy = AtomicBoolean(false)
    private val running = AtomicInteger(0)
    @Volatile private var lastNotice = 0L

    /** 작업 시작: 포그라운드 서비스로 앱이 멈추지 않게 한다. */
    private fun jobStarted(text: String) {
        if (running.getAndIncrement() == 0) {
            if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
                requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 3)
            }
            try { WorkService.start(this, text) } catch (_: Exception) {}
        }
    }

    private fun jobFinished() {
        if (running.decrementAndGet() == 0) WorkService.stop(this)
    }

    /** 진행 문구를 알림에도(1초에 한 번까지) */
    private fun notice(text: String) {
        val now = System.currentTimeMillis()
        if (running.get() > 0 && now - lastNotice > 1000) {
            lastNotice = now
            try { WorkService.update(this, text) } catch (_: Exception) {}
        }
    }
    private var segment = arrayOfNulls<Int>(2)

    private lateinit var root: LinearLayout
    private lateinit var left: LinearLayout
    private lateinit var frameView: FrameView
    private lateinit var status: TextView
    private lateinit var channelSpinner: Spinner
    private lateinit var scanButton: Button
    private lateinit var detailButton: Button
    private lateinit var radius: Spinner
    private lateinit var seek: SeekBar
    private lateinit var timeLabel: TextView
    private lateinit var segLabel: TextView
    private lateinit var listTab: Button
    private lateinit var resultTab: Button
    private lateinit var list: ListView
    private lateinit var resultScroll: ScrollView
    private lateinit var result: LinearLayout
    private lateinit var controls: List<View>
    private val adapter = TrackAdapter()

    private val dp get() = resources.displayMetrics.density

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        OpenCVLoader.initLocal()
        buildUi()
        enable(false)
        status.text = "모델 준비 중…"
        workers.execute {
            try {
                val dir = Models.install(this) { msg -> main.post { status.text = msg } }
                val e = Engine(dir, detectThreads = 4, ocrThreads = 2)
                e.warmUp()
                engine = e
                main.post {
                    status.text = "영상을 여세요."
                    intent?.data?.let { open(it) }
                }
            } catch (t: Throwable) {
                main.post { status.text = "모델 준비 실패: ${t.message}" }
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        intent.data?.let { if (engine != null) open(it) }
    }

    override fun onDestroy() {
        channels.forEach { it.stop.set(true) }
        WorkService.stop(this)
        display.execute { channels.forEach { it.player?.close(); it.player = null } }
        display.shutdown()
        workers.shutdownNow()
        super.onDestroy()
    }

    // ---------------- 화면 구성 ----------------

    private fun button(text: String, primary: Boolean = false, onClick: () -> Unit) = Button(this).apply {
        this.text = text
        isAllCaps = false
        textSize = 14f
        minHeight = 0; minimumHeight = 0
        setPadding((10 * dp).toInt(), (8 * dp).toInt(), (10 * dp).toInt(), (8 * dp).toInt())
        background = GradientDrawable().apply {
            cornerRadius = 8 * dp
            if (primary) setColor(TEAL) else { setColor(Color.WHITE); setStroke((1 * dp).toInt(), 0xFFCBD5E1.toInt()) }
        }
        setTextColor(if (primary) Color.WHITE else INK)
        setOnClickListener { onClick() }
    }

    private fun label(text: String = "", size: Float = 13f, color: Int = INK) = TextView(this).apply {
        this.text = text; textSize = size; setTextColor(color)
    }

    private fun row(vararg views: View, gravity: Int = Gravity.CENTER_VERTICAL) = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        this.gravity = gravity
        for (v in views) addView(v, LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
            marginEnd = (6 * dp).toInt()
        })
    }

    private fun weighted(v: View, w: Float = 1f) = v.also {
        (it.layoutParams as? LinearLayout.LayoutParams)?.apply { width = 0; weight = w }
    }

    private fun showAbout() {
        val licenses = listOf("VRPDetectorKOR 라이선스" to "LICENSE", "RapidOCR 라이선스" to "RapidOCR-LICENSE").joinToString("") { (title, file) ->
            val body = runCatching { assets.open("licenses/$file").bufferedReader().use { it.readText() } }.getOrDefault("")
            "\n\n■ $title\n$body"
        }
        val text = label(ABOUT_TEXT + licenses, 13f).apply {
            setTextIsSelectable(true)
            val p = (20 * dp).toInt(); setPadding(p, p / 2, p, 0)
        }
        AlertDialog.Builder(this)
            .setTitle("번호판 분석 v${BuildConfig.VERSION_NAME}")
            .setView(ScrollView(this).apply { addView(text) })
            .setPositiveButton("닫기", null)
            .show()
    }

    private fun buildUi() {
        val pad = (8 * dp).toInt()
        val about = label("정보 · 데이터 출처", 12f, TEAL).apply {
            paintFlags = paintFlags or android.graphics.Paint.UNDERLINE_TEXT_FLAG
            setPadding(pad, pad, pad, pad)
            setOnClickListener { showAbout() }
        }
        val title = row(label("번호판 분석", 18f, TEAL).apply { setTypeface(typeface, Typeface.BOLD) },
            label("v${BuildConfig.VERSION_NAME}", 12f, MUTED), about)
        title.setPadding(pad, pad, pad, 0)

        channelSpinner = Spinner(this)
        channelSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) { if (pos != current) switchChannel(pos) }
            override fun onNothingSelected(p: AdapterView<*>?) {}
        }
        val openButton = button("영상 열기") { pickVideo() }
        scanButton = button("번호판 식별", primary = true) { toggleScan() }
        detailButton = button("개별 번호판 상세 식별") { startDetail() }
        val bar1 = row(openButton, channelSpinner)
        val bar2 = row(scanButton, detailButton)
        listOf(bar1, bar2).forEach { it.setPadding(pad, pad / 2, pad, 0) }

        frameView = FrameView(this)
        frameView.onTap = { x, y -> tapped(x, y) }
        frameView.onBoxDrawn = { b ->
            selected = null
            frameView.box = b
            frameView.boxText = ""
            status.text = "직접 지정한 영역입니다. 개별 번호판 상세 식별을 누르세요."
            refreshMarks()
        }

        seek = SeekBar(this)
        seek.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(s: SeekBar?, p: Int, user: Boolean) { if (user) timeLabel.text = timeText(p) }
            override fun onStartTrackingTouch(s: SeekBar?) {}
            override fun onStopTrackingTouch(s: SeekBar?) { showFrame(seek.progress) }
        })
        timeLabel = label("", 12f, MUTED).apply { gravity = Gravity.END }
        val nav = row(button("−1초") { step(-secondFrames()) }, button("◀") { step(-1) }, button("▶") { step(1) },
            button("+1초") { step(secondFrames()) })
        for (i in 0 until nav.childCount) weighted(nav.getChildAt(i))
        val seekRow = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(seek)
            addView(timeLabel, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
            addView(nav, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
        }
        seekRow.setPadding(pad, 0, pad, 0)

        segLabel = label("구간 없음", 12f, MUTED)
        val segRow = row(button("[ 시작") { mark(0) }, button("끝 ]") { mark(1) }, button("해제") { segment = arrayOfNulls(2); showSegment() },
            button("구간 저장") { saveSegment() })
        for (i in 0 until segRow.childCount) weighted(segRow.getChildAt(i))
        val segBox = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; addView(segRow); addView(segLabel) }
        segBox.setPadding(pad, pad / 2, pad, 0)

        radius = Spinner(this)
        radius.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, listOf(10, 30, 45, 60))
        radius.setSelection(1)
        val radiusRow = row(label("상세 식별 범위  앞뒤 각", 12f, MUTED), radius, label("프레임", 12f, MUTED))
        radiusRow.setPadding(pad, 0, pad, 0)

        status = label("", 13f, INK).apply { setPadding(pad, pad / 2, pad, pad / 2); maxLines = 3; ellipsize = TextUtils.TruncateAt.END }

        listTab = button("스캔 목록") { showTab(0) }
        resultTab = button("분석 결과") { showTab(1) }
        val tabs = row(listTab, resultTab).apply { setPadding(pad, 0, pad, 0) }
        list = ListView(this)
        list.adapter = adapter
        list.setOnItemClickListener { _, _, pos, _ -> chooseTrack(adapter.item(pos)) }
        list.setOnItemLongClickListener { _, _, pos, _ -> chooseTrack(adapter.item(pos)); startDetail(); true }
        resultScroll = ScrollView(this)
        result = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(pad, pad, pad, pad) }
        resultScroll.addView(result)
        result.addView(label("번호판을 고르고 상세 식별을 하면 여기에 결과가 나옵니다.", 13f, MUTED))

        left = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        root = LinearLayout(this)
        controls = listOf(title, bar1, bar2, frameView, seekRow, segBox, radiusRow, status, tabs, list, resultScroll)
        arrange()
        // 안드로이드 15부터는 화면이 상태 표시줄·내비게이션 막대 밑까지 그려진다. 그만큼 안쪽으로 띄운다.
        if (Build.VERSION.SDK_INT >= 30) root.setOnApplyWindowInsetsListener { v, insets ->
            val bars = insets.getInsets(android.view.WindowInsets.Type.systemBars() or android.view.WindowInsets.Type.displayCutout())
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }
        setContentView(root)
        showTab(0)
    }

    /** 세로: 위아래로. 가로: 왼쪽 영상·조작, 오른쪽 목록·결과. */
    private fun arrange() {
        val landscape = resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE
        for (v in controls) (v.parent as? ViewGroup)?.removeView(v)
        root.removeAllViews(); left.removeAllViews()
        val (title, bar1, bar2, frame, seekRow, segBox, radiusRow, statusView, tabs, listView, scroll) = controls
        val mw = ViewGroup.LayoutParams.MATCH_PARENT
        val wc = ViewGroup.LayoutParams.WRAP_CONTENT
        if (landscape) {
            root.orientation = LinearLayout.HORIZONTAL
            left.addView(bar1, LinearLayout.LayoutParams(mw, wc))
            left.addView(frame, LinearLayout.LayoutParams(mw, 0, 1f))
            for (v in listOf(seekRow, statusView)) left.addView(v, LinearLayout.LayoutParams(mw, wc))
            root.addView(left, LinearLayout.LayoutParams(0, mw, 1.6f))
            val right = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
            for (v in listOf(title, bar2, radiusRow, segBox, tabs)) right.addView(v, LinearLayout.LayoutParams(mw, wc))
            right.addView(listView, LinearLayout.LayoutParams(mw, 0, 1f))
            right.addView(scroll, LinearLayout.LayoutParams(mw, 0, 1f))
            root.addView(right, LinearLayout.LayoutParams(0, mw, 1f))
        } else {
            root.orientation = LinearLayout.VERTICAL
            val w = resources.displayMetrics.widthPixels
            for (v in listOf(title, bar1, bar2)) root.addView(v, LinearLayout.LayoutParams(mw, wc))
            root.addView(frame, LinearLayout.LayoutParams(mw, (w * 9 / 16f).roundToInt() + (8 * dp).toInt()).apply { topMargin = (6 * dp).toInt() })
            for (v in listOf(seekRow, segBox, radiusRow, statusView, tabs)) root.addView(v, LinearLayout.LayoutParams(mw, wc))
            root.addView(listView, LinearLayout.LayoutParams(mw, 0, 1f))
            root.addView(scroll, LinearLayout.LayoutParams(mw, 0, 1f))
        }
        showTab(if (resultScroll.visibility == View.VISIBLE) 1 else 0)
    }

    private operator fun <T> List<T>.component6() = this[5]
    private operator fun <T> List<T>.component7() = this[6]
    private operator fun <T> List<T>.component8() = this[7]
    private operator fun <T> List<T>.component9() = this[8]
    private operator fun <T> List<T>.component10() = this[9]
    private operator fun <T> List<T>.component11() = this[10]

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        arrange()
    }

    private fun showTab(which: Int) {
        if (!::list.isInitialized) return
        list.visibility = if (which == 0) View.VISIBLE else View.GONE
        resultScroll.visibility = if (which == 1) View.VISIBLE else View.GONE
        for ((k, b) in listOf(listTab, resultTab).withIndex()) {
            (b.background as GradientDrawable).setColor(if (k == which) 0xFFE6F4F1.toInt() else Color.WHITE)
        }
    }

    private fun enable(on: Boolean) {
        for (v in listOf(scanButton, detailButton, seek, channelSpinner)) v.isEnabled = on
    }

    // ---------------- 영상 ----------------

    private fun pickVideo() {
        if (engine == null) { toast("모델 준비 중입니다."); return }
        val i = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            putExtra(Intent.EXTRA_MIME_TYPES, arrayOf("video/*", "application/octet-stream"))
        }
        startActivityForResult(i, OPEN_VIDEO)
    }

    @Deprecated("Activity API")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        val uri = data?.data ?: return
        if (resultCode != RESULT_OK) return
        when (requestCode) {
            OPEN_VIDEO -> open(uri)
            SAVE_SEGMENT -> writeSegment(uri)
        }
    }

    private fun displayName(uri: Uri): String = try {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        } ?: uri.lastPathSegment ?: "영상"
    } catch (e: Exception) { uri.lastPathSegment ?: "영상" }

    private fun open(uri: Uri) {
        channels.forEach { it.stop.set(true) }
        enable(false)
        status.text = "영상 여는 중…"
        workers.execute {
            try {
                val f = VideoFile(this, uri, displayName(uri))
                main.post {
                    val old = channels
                    display.execute { old.forEach { it.player?.close(); it.player = null } }
                    file?.close()
                    file = f
                    channels = f.channels.map { Channel(it) }
                    current = 0
                    selected = null
                    shown = null
                    segment = arrayOfNulls(2)
                    frameView.box = null
                    channelSpinner.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, channels.map { it.video.label })
                    enable(true)
                    channelSpinner.isEnabled = channels.size > 1
                    setResult(null)
                    showSegment()
                    loadChannel(0)
                    status.text = "${f.name}  ·  " + (if (channels.size > 1) "채널 ${channels.size}개  ·  " else "") + SCAN_HELP
                }
            } catch (t: Throwable) {
                main.post { status.text = "영상을 열 수 없습니다: ${t.message}"; enable(file != null) }
            }
        }
    }

    private fun loadChannel(k: Int, frame: Int = 0) {
        current = k
        val c = channel ?: return
        seek.max = max(0, c.video.frameCount - 1)
        adapter.notifyDataSetChanged()
        updateScanButton()
        showFrame(frame.coerceIn(0, max(0, c.video.frameCount - 1)))
        val m = c.manual
        if (m != null) setResult(m) else setResult(null)
    }

    private fun switchChannel(k: Int) {
        val t = index / (channel?.video?.fps ?: 30.0)
        selected = null
        frameView.box = null
        val fps = channels[k].video.fps
        loadChannel(k, (t * fps).roundToInt())
        channelSpinner.setSelection(k)
        status.text = channel?.let { if (it.scanning.get()) "번호판 식별 중…" else it.scanNote.ifEmpty { SCAN_HELP } } ?: ""
    }

    private fun secondFrames() = (channel?.video?.fps ?: 30.0).roundToInt()

    private fun step(d: Int) {
        val c = channel ?: return
        showFrame((index + d).coerceIn(0, c.video.frameCount - 1))
    }

    private fun timeText(i: Int): String {
        val fps = channel?.video?.fps ?: 30.0
        val n = channel?.video?.frameCount ?: 0
        return "${clock(i / fps)} / ${clock(max(0, n - 1) / fps)}   #$i"
    }

    private fun clock(s: Double) = "%02d:%04.1f".format((s / 60).toInt(), s % 60)

    /** 화면 프레임 읽기. 빠르게 여러 번 부르면 마지막 요청만 처리한다. */
    private fun showFrame(i: Int) {
        val c = channel ?: return
        index = i
        seek.progress = i
        timeLabel.text = timeText(i)
        wanted.set(i)
        display.execute {
            if (wanted.get() != i) return@execute
            try {
                var p = c.player
                if (p == null || p.next != i) {
                    // 바로 다음 프레임이 아니면 키프레임부터 다시
                    if (p == null || i < p.next || i - p.next > 30) {
                        p?.close()
                        p = Decoder(c.video.samples, i)
                        c.player = p
                    }
                    while (p.next < i) if (!p.skip()) break
                }
                val d = p.read(true) ?: return@execute
                main.post {
                    if (channel !== c) { d.gray.release(); return@post }
                    gray?.release()
                    gray = d.gray
                    frameView.bitmap = d.bitmap
                    refreshMarks()
                }
            } catch (t: Throwable) {
                c.player?.close(); c.player = null
                main.post { status.text = "프레임을 읽지 못했습니다: ${t.message}" }
            }
        }
    }

    private fun refreshMarks() {
        val c = channel
        val tracks = c?.tracks ?: emptyList()
        frameView.marks = tracks.mapNotNull { t ->
            val b = boxAt(t, index) ?: return@mapNotNull null
            if (t === selected && frameView.box != null) return@mapNotNull null
            FrameView.Mark(b, t.analysis?.candidate ?: t.label, t === selected, t.analysis != null)
        }
    }

    // ---------------- 번호판 고르기 ----------------

    private fun tapped(x: Float, y: Float) {
        val e = engine ?: return
        val c = channel ?: return
        val g = gray ?: return
        val hit = c.tracks?.firstOrNull { t ->
            val b = boxAt(t, index) ?: return@firstOrNull false
            val mx = max(b[2] * .3f, 24f); val my = max(b[3] * .6f, 24f)
            x >= b[0] - mx && x <= b[0] + b[2] + mx && y >= b[1] - my && y <= b[1] + b[3] + my
        }
        val frame = index
        val img = g.clone()
        workers.execute {
            try {
                if (hit != null) {
                    val b = refineBox(e, img, boxAt(hit, frame)!!)
                    main.post { if (index == frame) { selected = hit; frameView.box = b; showTrack(hit) } }
                } else {
                    val b = autoBox(e, img, x, y)
                    main.post {
                        if (index != frame) return@post
                        if (b == null) status.text = "검출 실패 · 길게 누른 채 끌어서 직접 지정하세요."
                        else {
                            selected = null
                            frameView.box = b
                            frameView.boxText = ""
                            status.text = "자동 선택 영역을 확인한 뒤 개별 번호판 상세 식별을 누르세요."
                            refreshMarks()
                        }
                    }
                }
            } finally {
                img.release()
            }
        }
    }

    /** 누른 곳 근처에서 번호판 검출(PC판 review_ui.auto) */
    private fun autoBox(e: Engine, g: Mat, x: Float, y: Float): IntArray? {
        val l = max(0, x.toInt() - 300)
        val t = max(0, y.toInt() - 200)
        val roi = g.slice(t, y.toInt() + 200, l, x.toInt() + 300)
        val w = g.cols(); val h = g.rows()
        var best: Pair<Double, IntArray>? = null
        for (r in e.detect(roi, plate = true)) {
            val (a, b, bw, bh) = r.box.toList()
            val dist = Math.pow((a + bw / 2 + l - x) / bw, 2.0) + Math.pow((b + bh / 2 + t - y) / bh, 2.0)
            if (r.score >= .35 && bw >= 18 && bh >= 7 && dist < 1.5) {
                val left = max(0, (l + a).roundToInt()); val top = max(0, (t + b).roundToInt())
                val bx = intArrayOf(left, top, min(bw.roundToInt(), w - left), min(bh.roundToInt(), h - top))
                if (best == null || dist < best.first) best = dist to bx
            }
        }
        return best?.second
    }

    private fun chooseTrack(t: PlateTrack) {
        selected = t
        frameView.box = t.box
        showFrame(t.best)
        frameView.reveal(t.box)
        showTrack(t)
    }

    private fun showTrack(t: PlateTrack) {
        val a = t.analysis
        frameView.boxText = a?.candidate ?: ""
        refreshMarks()
        adapter.notifyDataSetChanged()
        if (a != null) {
            setResult(a)
            status.text = "${clock(t.first / (channel?.video?.fps ?: 30.0))} 번호판 · 분석 결과 탭에서 근거를 확인하세요."
        } else {
            status.text = when (t.state) {
                "분석 중" -> "이 번호판을 상세 분석하는 중입니다."
                "실패" -> "상세 분석 실패: ${t.error}"
                else -> "예비 판독 ${t.label} · 아직 상세 분석 전입니다. 개별 번호판 상세 식별로 바로 분석할 수 있습니다."
            }
        }
    }

    // ---------------- 번호판 식별(전체) ----------------

    private fun updateScanButton() {
        val c = channel
        scanButton.text = if (c?.scanning?.get() == true) "식별 중지" else "번호판 식별"
    }

    private fun toggleScan() {
        val c = channel ?: return
        val e = engine ?: return
        if (c.scanning.get()) {
            c.stop.set(true)
            status.text = "중지하는 중…"
            return
        }
        if (channels.any { it.scanning.get() }) { toast("다른 채널을 식별하는 중입니다. 끝나거나 중지한 뒤 하세요."); return }
        val n = (radius.selectedItem as Int)
        val fps = c.video.fps
        val first = segment[0] ?: 0
        val last = segment[1]
        c.stop = AtomicBoolean(false)
        val stop = c.stop
        c.scanning.set(true)
        c.tracks = null
        c.scanNote = ""
        updateScanButton()
        adapter.notifyDataSetChanged()
        refreshMarks()
        val started = System.currentTimeMillis()
        fun say(msg: String) { notice("${c.video.label} · $msg"); main.post { if (channel === c) status.text = msg } }
        jobStarted("번호판 식별 시작")
        workers.execute {
            try {
                val found = scan(e, c.video, progress = { say(it) }, stop = { stop.get() }, workers = 2, first = first, last = last)
                main.post { c.tracks = found; if (channel === c) { adapter.notifyDataSetChanged(); refreshMarks() } }
                for ((k, t) in found.withIndex()) {
                    if (stop.get()) break
                    t.state = "분석 중"
                    main.post { if (channel === c) adapter.notifyDataSetChanged() }
                    try {
                        t.analysis = analyze(e, c.video, t.best, t.box, n, { say("상세 분석 ${k + 1}/${found.size}  ·  $it") }, { stop.get() })
                        t.state = "완료"
                    } catch (x: Cancelled) {
                        t.state = "중지"
                        break
                    } catch (x: Throwable) {
                        t.state = "실패"; t.error = x.message
                    }
                    main.post { if (channel === c) { adapter.notifyDataSetChanged(); refreshMarks(); if (selected === t) showTrack(t) } }
                }
                found.filter { it.state == "대기" || it.state == "분석 중" }.forEach { it.state = "중지" }
                val sec = (System.currentTimeMillis() - started) / 1000
                c.scanNote = if (stop.get()) "중지했습니다. 끝난 번호판 ${found.count { it.analysis != null }}개." else
                    "번호판 ${found.size}개 · 상세 분석 ${found.count { it.analysis != null }}개 완료 (${sec}초). 목록을 눌러 결과를 보세요."
            } catch (x: Cancelled) {
                c.scanNote = "중지했습니다."
            } catch (x: Throwable) {
                c.scanNote = "번호판 식별 실패: ${x.message}"
            } finally {
                c.scanning.set(false)
                jobFinished()
                main.post {
                    if (channel === c) { status.text = c.scanNote; updateScanButton(); adapter.notifyDataSetChanged(); refreshMarks() }
                    else toast("${c.video.label}: ${c.scanNote}")
                }
            }
        }
    }

    // ---------------- 개별 번호판 상세 식별 ----------------

    private fun startDetail() {
        val c = channel ?: return
        val e = engine ?: return
        val b = frameView.box
        if (b == null) { toast("번호판을 누르거나, 길게 누른 채 끌어서 영역을 지정하세요."); return }
        if (!manualBusy.compareAndSet(false, true)) { toast("상세 식별 중입니다."); return }
        val n = radius.selectedItem as Int
        val frame = index
        val t = selected
        detailButton.isEnabled = false
        status.text = "상세 식별 시작…"
        jobStarted("개별 번호판 상세 식별")
        workers.execute {
            try {
                val a = analyze(e, c.video, frame, b.copyOf(), n, { msg -> notice(msg); main.post { if (channel === c) status.text = msg } })
                main.post {
                    c.manual = a
                    if (t != null && t.analysis == null) { t.analysis = a; t.state = "완료" }
                    if (channel === c) {
                        setResult(a)
                        frameView.boxText = a.candidate
                        adapter.notifyDataSetChanged()
                        refreshMarks()
                        showTab(1)
                        status.text = "추적 ${a.frames.size}장  |  ? 미확인 글자 · … 앞자리 수 미확인  |  여러 장을 조합한 추정입니다. 원본과 대조하세요."
                    }
                }
            } catch (x: Throwable) {
                main.post { status.text = "상세 식별 실패: ${x.message}" }
            } finally {
                manualBusy.set(false)
                jobFinished()
                main.post { detailButton.isEnabled = true }
            }
        }
    }

    // ---------------- 결과 표시 ----------------

    private fun setResult(a: Analysis?) {
        shown = a
        result.removeAllViews()
        if (a == null) {
            result.addView(label("번호판을 고르고 상세 식별을 하면 여기에 결과가 나옵니다.", 13f, MUTED))
            return
        }
        result.addView(label(a.candidate, 30f, TEAL).apply { setTypeface(Typeface.MONOSPACE, Typeface.BOLD) })
        val text = StringBuilder()
        text.append(Report.agreementNote(a))
        text.append("기존 OCR   ${a.ocrCandidate}\n")
        text.append("검사 ${a.frames.count { it.read != null }}장 · 추적 ${a.frames.size}장 · 정렬 합성 ${a.study.selected.size}장\n")
        text.append(Report.warning(a))
        text.append(Report.assistNote(a))
        result.addView(label(text.toString(), 13f, INK))
        result.addView(label("기준 프레임 #${a.reference}", 12f, MUTED).apply { setPadding(0, (8 * dp).toInt(), 0, 0) })
        result.addView(image(a.referenceCrop))
        result.addView(label("정렬 합성(보기용)", 12f, MUTED).apply { setPadding(0, (8 * dp).toInt(), 0, 0) })
        result.addView(image(a.study.average))
        result.addView(label("자리별 근거", 13f, INK).apply { setTypeface(typeface, Typeface.BOLD); setPadding(0, (10 * dp).toInt(), 0, 0) })
        result.addView(label(Report.slotTable(a), 12f, INK).apply { typeface = Typeface.MONOSPACE })
        result.addView(label("검출 점수와 일치율은 정답 확률이 아닙니다. 원본 영상과 대조하세요.", 12f, MUTED).apply { setPadding(0, (8 * dp).toInt(), 0, 0) })
    }

    private fun image(m: Mat): ImageView {
        val bmp = Bitmap.createBitmap(m.cols(), m.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(m, bmp)
        return ImageView(this).apply {
            setImageBitmap(bmp)
            adjustViewBounds = true
            scaleType = ImageView.ScaleType.FIT_START
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        }
    }

    // ---------------- 구간 ----------------

    private fun mark(k: Int) {
        if (channel == null) return
        segment[k] = index
        val (a, b) = segment
        if (a != null && b != null && a > b) segment = arrayOf<Int?>(b, a)
        showSegment()
    }

    private fun showSegment() {
        val fps = channel?.video?.fps ?: 30.0
        val (a, b) = segment
        segLabel.text = if (a == null && b == null) "구간 없음 · 구간을 정하면 번호판 식별도 그 구간만 합니다." else
            "구간  ${a?.let { clock(it / fps) } ?: "처음"} ~ ${b?.let { clock(it / fps) } ?: "끝"}"
    }

    private fun saveSegment() {
        val f = file ?: return
        if (f.avi == null) { toast("구간 저장은 AVI 영상만 됩니다."); return }
        val fps = channel?.video?.fps ?: 30.0
        val a = segment[0] ?: 0
        val b = segment[1] ?: ((channel?.video?.frameCount ?: 1) - 1)
        val stem = f.name.substringBeforeLast('.')
        val i = Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "video/x-msvideo"
            putExtra(Intent.EXTRA_TITLE, "${stem}_${clock(a / fps).replace(":", "")}-${clock(b / fps).replace(":", "")}.avi")
        }
        startActivityForResult(i, SAVE_SEGMENT)
    }

    private fun writeSegment(uri: Uri) {
        val avi = file?.avi ?: return
        val fps = channel?.video?.fps ?: 30.0
        val a = segment[0] ?: 0
        val b = segment[1] ?: ((channel?.video?.frameCount ?: 1) - 1)
        status.text = "구간 저장 중…"
        workers.execute {
            try {
                val keep = avi.streams.indices.filter { avi.byStream[it]?.isNotEmpty() == true }
                contentResolver.openOutputStream(uri)!!.buffered(1 shl 20).use { out ->
                    avi.write(out, keep, a / fps, b / fps) { msg -> main.post { status.text = msg } }
                }
                main.post { status.text = "구간 저장 완료 · 원본 그대로(모든 채널)" }
            } catch (t: Throwable) {
                main.post { status.text = "구간 저장 실패: ${t.message}" }
            }
        }
    }

    private fun toast(s: String) = Toast.makeText(this, s, Toast.LENGTH_LONG).show()

    // ---------------- 스캔 목록 ----------------

    private inner class TrackAdapter : BaseAdapter() {
        fun items() = channel?.tracks ?: emptyList()
        fun item(i: Int) = items()[i]
        override fun getCount() = items().size
        override fun getItem(i: Int) = item(i)
        override fun getItemId(i: Int) = i.toLong()
        override fun getView(i: Int, convert: View?, parent: ViewGroup?): View {
            val t = item(i)
            val v = (convert as? LinearLayout) ?: LinearLayout(this@MainActivity).apply {
                orientation = LinearLayout.HORIZONTAL
                setPadding((8 * dp).toInt(), (10 * dp).toInt(), (8 * dp).toInt(), (10 * dp).toInt())
                for (w in listOf(1.1f, 1.6f, .8f, 1f)) addView(TextView(this@MainActivity).apply { textSize = 14f }, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, w))
            }
            val fps = channel?.video?.fps ?: 30.0
            val a = t.analysis
            val cells = listOf(clock(t.first / fps), a?.candidate ?: t.label, a?.agreement?.let { "${(it.rate * 100).roundToInt()}%" } ?: "", t.state)
            for (k in 0 until 4) (v.getChildAt(k) as TextView).apply {
                text = cells[k]
                setTextColor(if (a == null && k < 3) 0xFF8797A6.toInt() else INK)
                typeface = if (k == 1) Typeface.MONOSPACE else Typeface.DEFAULT
            }
            v.setBackgroundColor(if (t === selected) 0xFFE6F4F1.toInt() else Color.TRANSPARENT)
            return v
        }
    }

    companion object {
        const val SCAN_HELP = "번호판 식별: 영상 전체에서 번호판을 찾고 찾은 번호판마다 상세 분석까지 합니다. " +
            "개별 번호판 상세 식별: 고른 번호판 하나를 앞뒤 프레임까지 추적해 정밀 판독합니다."
    }
}

