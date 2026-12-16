package redstar.plate.app

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.content.res.Configuration
import android.os.Build
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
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
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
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
import redstar.plate.pyRound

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
    /** 화면(gray, bitmap)에 실제로 그려진 프레임. index는 요청 즉시 바뀌므로 디코딩이 끝나기 전에는 둘이 다르다. */
    private var shownFrame = -1
    /** 번호판 고르기 요청 번호. 누르기·직접 지정·목록 선택·프레임/채널 이동마다 바뀐다. 늦게 끝난 이전 요청은 버린다. */
    private var pick = 0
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
        updateBusy()
    }

    private fun jobFinished() {
        if (running.decrementAndGet() == 0) WorkService.stop(this)
        main.post { updateBusy() }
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

    private lateinit var ui: Ui
    private lateinit var root: LinearLayout
    private lateinit var header: LinearLayout
    private lateinit var content: LinearLayout
    private lateinit var parts: Parts
    private lateinit var frameView: FrameView
    private lateinit var status: TextView
    private lateinit var progress: ProgressBar
    private lateinit var channelSpinner: Spinner
    private lateinit var scanButton: TextView
    private lateinit var detailButton: TextView
    private lateinit var seek: SeekBar
    private lateinit var timeLabel: TextView
    private lateinit var summary: TextView
    private lateinit var tabs: Segmented
    private lateinit var rows: LinearLayout
    private lateinit var listCard: LinearLayout
    private lateinit var empty: TextView
    private lateinit var scroller: ScrollView
    private lateinit var result: LinearLayout
    private var radiusValue = 30
    private var bars = IntArray(4)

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

    /** 화면 방향에 따라 다시 배치하는 덩어리들 */
    private class Parts(val appBar: View, val tools: View, val seekRow: View, val nav: View,
                        val actions: View, val options: View, val statusBox: View)

    private fun showAbout() {
        val licenses = listOf("VRPDetectorKOR 라이선스" to "LICENSE", "RapidOCR 라이선스" to "RapidOCR-LICENSE").joinToString("") { (title, file) ->
            val body = runCatching { assets.open("licenses/$file").bufferedReader().use { it.readText() } }.getOrDefault("")
            "\n\n■ $title\n$body"
        }
        val text = ui.text(ABOUT_TEXT + licenses, 13.5).apply {
            setTextIsSelectable(true)
            val p = ui.px(22); setPadding(p, p / 2, p, 0)
        }
        AlertDialog.Builder(this)
            .setTitle("번호판 분석 v${BuildConfig.VERSION_NAME}")
            .setView(ScrollView(this).apply { addView(text) })
            .setPositiveButton("닫기", null)
            .show()
    }

    /** 어두운 바탕의 채널 선택(펼친 목록은 밝게) */
    private fun channelAdapter(items: List<String>) = object : ArrayAdapter<String>(this, 0, items) {
        override fun getView(position: Int, convertView: View?, parent: ViewGroup): View =
            ((convertView?.takeIf { it.tag == "view" } as? TextView) ?: ui.text("", 13.5, C.DARK_TEXT, MEDIUM).apply {
                tag = "view"
                maxLines = 1; ellipsize = TextUtils.TruncateAt.END
                setPadding(ui.px(12), ui.px(9), ui.px(12), ui.px(9))
            }).apply { text = "${getItem(position)}   ▾" }

        override fun getDropDownView(position: Int, convertView: View?, parent: ViewGroup): View =
            ((convertView?.takeIf { it.tag == "drop" } as? TextView) ?: ui.text("", 15, C.INK).apply {
                tag = "drop"
                setPadding(ui.px(18), ui.px(14), ui.px(18), ui.px(14))
            }).apply { text = getItem(position) }
    }

    private fun buildUi() {
        ui = Ui(this)
        val p = ui.px(12)

        // 앱 바: 아이콘, 이름, 버전, 정보(데이터 출처는 늘 여기서 볼 수 있다)
        val icon = ImageView(this).apply {
            setImageResource(R.mipmap.ic_launcher)
            background = ui.shape(Color.WHITE, 8)
            clipToOutline = true
        }
        val version = ui.text("v${BuildConfig.VERSION_NAME}", 11, C.DARK_MUTED, MEDIUM).apply {
            background = ui.shape(C.DARK_2, 8)
            setPadding(ui.px(7), ui.px(2), ui.px(7), ui.px(2))
        }
        val about = ui.button("ⓘ  정보 · 출처", Kind.GHOST_DARK, small = true) { showAbout() }.apply {
            textSize = 12.5f; minHeight = ui.px(32)
            setPadding(ui.px(10), ui.px(5), ui.px(10), ui.px(5))
        }
        val appBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            addView(icon, lp(ui.px(28), ui.px(28)))
            addView(ui.text("번호판 분석", 17, Color.WHITE, MEDIUM), lp(WC, WC, start = ui.px(10)))
            addView(version, lp(WC, WC, start = ui.px(8)))
            addView(ui.spacer(), lp(0, 1, 1f))
            addView(about, lp(WC, WC))
            setPadding(p, ui.px(8), p, ui.px(8))
        }

        // 채널 선택과 영상 열기
        channelSpinner = Spinner(this, Spinner.MODE_DROPDOWN).apply {
            background = ui.shape(C.DARK_2, 10)
            adapter = channelAdapter(listOf("영상 없음"))
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) { if (pos != current && channels.isNotEmpty()) switchChannel(pos) }
                override fun onNothingSelected(p: AdapterView<*>?) {}
            }
        }
        val openButton = ui.button("영상 열기", Kind.FILLED, small = true) { pickVideo() }.apply {
            setPadding(ui.px(16), ui.px(7), ui.px(16), ui.px(7))
        }
        val tools = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            addView(channelSpinner, lp(0, WC, 1f))
            addView(openButton, lp(WC, WC, start = ui.px(8)))
            setPadding(p, 0, p, ui.px(10))
        }

        frameView = FrameView(this)
        frameView.onTap = { x, y -> tapped(x, y) }
        frameView.onBoxDrawn = onBoxDrawn@{ b ->
            if (shownFrame != index) { toast(LOADING); return@onBoxDrawn }
            pick++
            selected = null
            frameView.box = b
            frameView.boxText = ""
            status.text = "직접 지정한 영역입니다. 개별 상세 식별을 누르세요."
            refreshMarks()
        }

        // 재생 위치
        seek = SeekBar(this).apply {
            progressTintList = ColorStateList.valueOf(C.ACCENT)
            thumbTintList = ColorStateList.valueOf(C.ACCENT)
            progressBackgroundTintList = ColorStateList.valueOf(C.DARK_LINE)
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(s: SeekBar?, p: Int, user: Boolean) { if (user) timeLabel.text = timeText(p) }
                override fun onStartTrackingTouch(s: SeekBar?) {}
                override fun onStopTrackingTouch(s: SeekBar?) { showFrame(seek.progress) }
            })
        }
        timeLabel = ui.text("00:00.0 / 00:00.0", 12, C.DARK_MUTED).apply { fontFeatureSettings = "tnum" }
        val seekRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            addView(seek, lp(0, WC, 1f))
            addView(timeLabel, lp(WC, WC))
            setPadding(0, ui.px(8), p, ui.px(2))
        }
        val nav = ui.row(
            ui.button("−1초", Kind.DARK, small = true) { step(-secondFrames()) },
            ui.button("◀", Kind.DARK, small = true) { step(-1) },
            ui.button("▶", Kind.DARK, small = true) { step(1) },
            ui.button("+1초", Kind.DARK, small = true) { step(secondFrames()) },
            gap = 6, weights = true,
        ).apply { setPadding(p, ui.px(4), p, ui.px(12)) }
        header = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setBackgroundColor(C.DARK) }

        // 주요 동작
        scanButton = ui.button("번호판 식별", Kind.FILLED) { toggleScan() }
        detailButton = ui.button("개별 상세 식별", Kind.TONAL) { startDetail() }
        val actions = ui.row(scanButton, detailButton, weights = true)

        // 구간·상세 범위: 평소에는 요약 한 줄, 누르면 펼친다
        summary = ui.text("", 13, C.INK).apply { maxLines = 1; ellipsize = TextUtils.TruncateAt.END; fontFeatureSettings = "tnum" }
        val toggle = ui.text("설정  ▾", 12.5, C.PRIMARY, MEDIUM)
        val range = Segmented(ui, this, listOf("±10", "±30", "±45", "±60"), 1) { radiusValue = listOf(10, 30, 45, 60)[it]; showSegment() }
        val segChips = ui.row(
            ui.button("[ 시작", Kind.OUTLINED, small = true) { mark(0) },
            ui.button("끝 ]", Kind.OUTLINED, small = true) { mark(1) },
            ui.button("해제", Kind.OUTLINED, small = true) { segment = arrayOfNulls(2); showSegment() },
            ui.button("저장", Kind.TONAL, small = true) { saveSegment() },
            gap = 6, weights = true,
        )
        fun field(name: String, body: View) = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            addView(ui.text(name, 13, C.INK, MEDIUM), lp(ui.px(64), WC))
            addView(body, lp(0, WC, 1f))
        }
        val body = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            addView(field("구간", segChips), lp(MW, WC))
            addView(field("상세 범위", range.view), lp(MW, WC, top = ui.px(10)))
            addView(ui.text("구간을 정하면 번호판 식별과 구간 저장이 그 구간만 합니다. 상세 범위는 고른 번호판을 앞뒤로 추적할 프레임 수입니다.", 11.5, C.MUTED),
                lp(MW, WC, top = ui.px(10)))
            setPadding(ui.px(14), 0, ui.px(14), ui.px(14))
        }
        val head = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            addView(summary, lp(0, WC, 1f))
            addView(toggle, lp(WC, WC, start = ui.px(8)))
            setPadding(ui.px(14), ui.px(12), ui.px(14), ui.px(12))
            isClickable = true
            background = android.graphics.drawable.RippleDrawable(ColorStateList.valueOf(0x140F172A), null, ui.shape(Color.WHITE, 16))
            setOnClickListener {
                val open = body.visibility != View.VISIBLE
                body.visibility = if (open) View.VISIBLE else View.GONE
                toggle.text = if (open) "접기  ▴" else "설정  ▾"
            }
        }
        val options = ui.card(0).apply { addView(head, lp(MW, WC)); addView(body, lp(MW, WC)) }

        // 진행 상태
        progress = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            isIndeterminate = true
            indeterminateTintList = ColorStateList.valueOf(C.PRIMARY)
            visibility = View.GONE
        }
        status = ui.text("", 13, C.ON_SOFT).apply { maxLines = 3; ellipsize = TextUtils.TruncateAt.END }
        val statusBox = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = ui.shape(C.PRIMARY_SOFT, 12)
            setPadding(ui.px(12), ui.px(9), ui.px(12), ui.px(9))
            addView(progress, lp(MW, ui.px(4), bottom = ui.px(7)))
            addView(status, lp(MW, WC))
        }

        // 스캔 목록 / 분석 결과
        tabs = Segmented(ui, this, listOf("스캔 목록", "분석 결과"), 0) { showTab(it) }
        rows = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        empty = ui.text("", 13, C.MUTED).apply {
            gravity = Gravity.CENTER
            setPadding(ui.px(24), ui.px(36), ui.px(24), ui.px(36))
        }
        listCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = ui.shape(C.SURFACE, 16, C.OUTLINE)
            clipToOutline = true
            addView(rows, lp(MW, WC))
            addView(empty, lp(MW, WC))
        }
        result = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }

        content = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        scroller = ScrollView(this).apply { isVerticalScrollBarEnabled = false; clipToPadding = false; addView(content, ViewGroup.LayoutParams(MW, WC)) }
        root = LinearLayout(this).apply { setBackgroundColor(C.BG) }
        parts = Parts(appBar, tools, seekRow, nav, actions, options, statusBox)
        arrange()
        // 안드로이드 15부터는 화면이 상태 표시줄·내비게이션 막대 밑까지 그려진다. 위쪽은 어두운 머리가 덮고, 나머지는 안쪽으로 띄운다.
        if (Build.VERSION.SDK_INT >= 30) root.setOnApplyWindowInsetsListener { v, insets ->
            val bars = insets.getInsets(android.view.WindowInsets.Type.systemBars() or android.view.WindowInsets.Type.displayCutout())
            this.bars = intArrayOf(bars.left, bars.top, bars.right, bars.bottom)
            applyTop()
            insets
        }
        setContentView(root)
        setResult(null)
        showSegment()
        listChanged()
        showTab(0)
    }

    /** 세로: 위 어두운 플레이어, 아래 조작·목록. 가로: 왼쪽 플레이어, 오른쪽 조작·목록. */
    private fun arrange() {
        val landscape = resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE
        val all = listOf(parts.appBar, parts.tools, frameView, parts.seekRow, parts.nav, parts.actions, parts.options,
            parts.statusBox, tabs.view, listCard, result, header, scroller)
        for (v in all) if (v !== content) (v.parent as? ViewGroup)?.removeView(v)
        val gap = ui.px(10)
        header.addView(parts.appBar, lp(MW, WC))
        header.addView(parts.tools, lp(MW, WC))
        if (landscape) header.addView(frameView, lp(MW, 0, 1f))
        else header.addView(frameView, lp(MW, (resources.displayMetrics.widthPixels * 9 / 16f).roundToInt()))
        header.addView(parts.seekRow, lp(MW, WC))
        header.addView(parts.nav, lp(MW, WC))
        content.addView(parts.actions, lp(MW, WC))
        content.addView(parts.options, lp(MW, WC, top = gap))
        content.addView(parts.statusBox, lp(MW, WC, top = gap))
        content.addView(tabs.view, lp(MW, WC, top = gap))
        content.addView(listCard, lp(MW, WC, top = ui.px(8), bottom = ui.px(16)))
        content.addView(result, lp(MW, WC, top = ui.px(8)))
        if (landscape) {
            root.orientation = LinearLayout.HORIZONTAL
            root.addView(header, lp(0, MW, 1.5f))
            root.addView(scroller, lp(0, MW, 1f))
        } else {
            root.orientation = LinearLayout.VERTICAL
            root.addView(header, lp(MW, WC))
            root.addView(scroller, lp(MW, 0, 1f))
        }
        applyTop()
        showTab(tabs.index)
    }

    /** 시스템 막대 자리: 어두운 플레이어가 위(가로면 왼쪽)를 덮고, 밝은 쪽은 그만큼 안쪽으로 */
    private fun applyTop() {
        val (l, t, r, b) = bars.toList()
        val p = ui.px(12)
        content.setPadding(p, p, p, 0)
        if (root.orientation == LinearLayout.HORIZONTAL) {
            header.setPadding(l, t, 0, b)
            scroller.setPadding(0, t, r, b)
        } else {
            header.setPadding(l, t, r, 0)
            scroller.setPadding(l, 0, r, b)
        }
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        arrange()
    }

    private fun showTab(which: Int) {
        if (!::rows.isInitialized) return
        val changed = tabs.index != which
        tabs.select(which)
        listCard.visibility = if (which == 0) View.VISIBLE else View.GONE
        result.visibility = if (which == 1) View.VISIBLE else View.GONE
        // 결과로 넘어가면 탭이 위에 오도록 올려서 결과를 넓게 본다
        if (which == 1 && changed) scroller.post { scroller.smoothScrollTo(0, max(0, tabs.view.top - ui.px(8))) }
    }

    /** 목록 내용이 바뀌면: 목록, 탭의 개수, 빈 목록 안내 */
    private fun listChanged() {
        val c = channel
        rows.removeAllViews()
        val fps = c?.video?.fps ?: 30.0
        for ((k, t) in (c?.tracks ?: emptyList()).withIndex()) {
            val h = RowHolder()
            bindRow(h, t, fps)
            h.view.setOnClickListener { chooseTrack(t) }
            h.view.setOnLongClickListener { chooseTrack(t); startDetail(); true }
            if (k > 0) rows.addView(View(this).apply { setBackgroundColor(C.OUTLINE) }, lp(MW, 1))
            rows.addView(h.view, lp(MW, WC))
        }
        empty.visibility = if (rows.childCount == 0) View.VISIBLE else View.GONE
        val n = c?.tracks?.size
        tabs.label(0, if (n != null) "스캔 목록  $n" else "스캔 목록")
        empty.text = when {
            c == null -> "영상을 열고 '번호판 식별'을 누르면\n찾은 번호판이 여기에 나옵니다."
            c.scanning.get() && c.tracks == null -> "번호판을 찾는 중…"
            c.tracks?.isEmpty() == true -> "찾은 번호판이 없습니다."
            else -> "'번호판 식별'을 누르면\n찾은 번호판이 여기에 나옵니다."
        }
    }

    private fun updateBusy() {
        progress.visibility = if (running.get() > 0) View.VISIBLE else View.GONE
    }

    private fun enable(on: Boolean) {
        for (v in listOf(scanButton, detailButton, seek)) v.on(on)
        channelSpinner.on(on && channels.size > 1)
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
                    channelSpinner.adapter = channelAdapter(channels.map { it.video.label })
                    enable(true)
                    channelSpinner.on(channels.size > 1)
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
        shownFrame = -1
        pick++
        val c = channel ?: return
        seek.max = max(0, c.video.frameCount - 1)
        listChanged()
        updateScanButton()
        showFrame(frame.coerceIn(0, max(0, c.video.frameCount - 1)))
        val m = c.manual
        if (m != null) setResult(m) else setResult(null)
    }

    private fun switchChannel(k: Int) {
        val oldFps = channel?.video?.fps ?: 30.0
        val t = index / oldFps
        selected = null
        frameView.box = null
        val v = channels[k].video
        // 구간도 시각으로 옮긴다(채널마다 fps가 다를 수 있음). PC판 switch_channel과 같다.
        // 반올림은 파이썬 round와 같게(pyRound), 범위는 새 채널의 [0, 마지막 프레임]. PC판 switch_channel과 같다.
        val last = max(0, v.frameCount - 1)
        segment = Array(2) { j -> segment[j]?.let { pyRound(it / oldFps * v.fps).coerceIn(0, last) } }
        loadChannel(k, pyRound(t * v.fps).coerceIn(0, last))
        showSegment()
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
        if (i != index) syncBox(i)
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
                    // 그사이 다른 채널이나 다른 프레임을 요청했으면 버린다(최신 요청만 화면에)
                    if (channel !== c || index != i) { d.gray.release(); return@post }
                    gray?.release()
                    gray = d.gray
                    shownFrame = i
                    frameView.bitmap = d.bitmap
                    refreshMarks()
                }
            } catch (t: Throwable) {
                c.player?.close(); c.player = null
                main.post { status.text = "프레임을 읽지 못했습니다: ${t.message}" }
            }
        }
    }

    /** 프레임을 옮기면 박스를 그 프레임에 맞춘다. 고른 트랙이 그 프레임에 있으면 그 위치로, 아니면(직접 지정한
     *  영역 포함) 지운다. 이전 프레임의 박스로 다른 차를 분석하지 않게 한다(PC판 seek과 같음). */
    private fun syncBox(i: Int) {
        pick++
        val b = selected?.let { boxAt(it, i) }
        if (b == null && frameView.box != null) {
            frameView.boxText = ""
            status.text = "프레임을 옮겨 영역을 해제했습니다. 번호판을 다시 누르거나 지정하세요."
        }
        frameView.box = b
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
        if (shownFrame != index) { toast(LOADING); return }
        val hit = c.tracks?.firstOrNull { t ->
            val b = boxAt(t, index) ?: return@firstOrNull false
            val mx = max(b[2] * .3f, 24f); val my = max(b[3] * .6f, 24f)
            x >= b[0] - mx && x <= b[0] + b[2] + mx && y >= b[1] - my && y <= b[1] + b[3] + my
        }
        val frame = index
        val mine = ++pick
        val img = g.clone()
        // 늦게 끝난 요청이 그사이 바뀐 채널·프레임·선택을 덮지 않게
        fun current() = channel === c && index == frame && pick == mine
        workers.execute {
            try {
                if (hit != null) {
                    val b = refineBox(e, img, boxAt(hit, frame)!!)
                    main.post { if (current()) { selected = hit; frameView.box = b; showTrack(hit) } }
                } else {
                    val b = autoBox(e, img, x, y)
                    main.post {
                        if (!current()) return@post
                        if (b == null) status.text = "검출 실패 · 길게 누른 채 끌어서 직접 지정하세요."
                        else {
                            selected = null
                            frameView.box = b
                            frameView.boxText = ""
                            status.text = "자동 선택 영역을 확인한 뒤 개별 상세 식별을 누르세요."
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
        pick++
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
        listChanged()
        if (a != null) {
            setResult(a)
            status.text = "${clock(t.first / (channel?.video?.fps ?: 30.0))} 번호판 · 분석 결과 탭에서 근거를 확인하세요."
        } else {
            status.text = when (t.state) {
                "분석 중" -> "이 번호판을 상세 분석하는 중입니다."
                "실패" -> "상세 분석 실패: ${t.error}"
                else -> "예비 판독 ${t.label} · 아직 상세 분석 전입니다. 개별 상세 식별로 바로 분석할 수 있습니다."
            }
        }
    }

    // ---------------- 번호판 식별(전체) ----------------

    private fun updateScanButton() {
        val c = channel
        val busy = c?.scanning?.get() == true
        scanButton.text = if (busy) "■  식별 중지" else "번호판 식별"
        ui.style(scanButton, if (busy) Kind.STOP else Kind.FILLED)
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
        val n = radiusValue
        val fps = c.video.fps
        val first = segment[0] ?: 0
        val last = segment[1]
        c.stop = AtomicBoolean(false)
        val stop = c.stop
        c.scanning.set(true)
        c.tracks = null
        c.scanNote = ""
        updateScanButton()
        listChanged()
        refreshMarks()
        val started = System.currentTimeMillis()
        fun say(msg: String) { notice("${c.video.label} · $msg"); main.post { if (channel === c) status.text = msg } }
        jobStarted("번호판 식별 시작")
        workers.execute {
            try {
                val found = scan(e, c.video, progress = { say(it) }, stop = { stop.get() }, workers = 2, first = first, last = last)
                main.post { c.tracks = found; if (channel === c) { listChanged(); refreshMarks() } }
                for ((k, t) in found.withIndex()) {
                    if (stop.get()) break
                    t.state = "분석 중"
                    main.post { if (channel === c) listChanged() }
                    try {
                        t.analysis = analyze(e, c.video, t.best, t.box, n, { say("상세 분석 ${k + 1}/${found.size}  ·  $it") }, { stop.get() })
                        t.state = "완료"
                    } catch (x: Cancelled) {
                        t.state = "중지"
                        break
                    } catch (x: Throwable) {
                        t.state = "실패"; t.error = x.message
                    }
                    main.post { if (channel === c) { listChanged(); refreshMarks(); if (selected === t) showTrack(t) } }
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
                    if (channel === c) { status.text = c.scanNote; updateScanButton(); listChanged(); refreshMarks() }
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
        if (shownFrame != index) { toast(LOADING); return }
        if (!manualBusy.compareAndSet(false, true)) { toast("상세 식별 중입니다."); return }
        val n = radiusValue
        val frame = index
        // 고른 트랙이 이 프레임에 있을 때만 결과를 그 트랙에 붙인다
        val t = selected?.takeIf { boxAt(it, frame) != null }
        val mine = pick  // 시작한 뒤 선택·프레임·채널이 바뀌면 끝났을 때 화면을 덮지 않는다
        detailButton.on(false)
        status.text = "상세 식별 시작…"
        jobStarted("개별 번호판 상세 식별")
        workers.execute {
            try {
                val a = analyze(e, c.video, frame, b.copyOf(), n, { msg -> notice(msg); main.post { if (channel === c) status.text = msg } })
                main.post {
                    // 결과 보관(채널의 마지막 상세 식별, 고른 트랙)은 화면 상태와 상관없이 한다
                    c.manual = a
                    if (t != null && t.analysis == null) { t.analysis = a; t.state = "완료" }
                    if (channel === c && pick == mine && index == frame) {
                        setResult(a)
                        if (frameView.box?.contentEquals(b) == true) frameView.boxText = a.candidate
                        listChanged()
                        refreshMarks()
                        showTab(1)
                        status.text = "추적 ${a.frames.size}장  |  ? 미확인 글자 · … 앞자리 수 미확인  |  여러 장을 조합한 추정입니다. 원본과 대조하세요."
                    } else {
                        // 그사이 다른 번호판·프레임·채널을 골랐으면 지금 화면은 그대로 두고 알리기만 한다
                        val msg = if (t != null) "이전에 고른 번호판의 상세 식별이 끝났습니다. 목록에서 그 번호판을 누르면 결과가 보입니다."
                                  else "이전에 지정한 영역의 상세 식별이 끝났습니다."
                        if (channel === c) { listChanged(); refreshMarks(); status.text = msg } else toast(msg)
                    }
                }
            } catch (x: Throwable) {
                main.post { status.text = "상세 식별 실패: ${x.message}" }
            } finally {
                manualBusy.set(false)
                jobFinished()
                main.post { detailButton.on(true) }
            }
        }
    }

    // ---------------- 결과 표시 ----------------

    private fun setResult(a: Analysis?) {
        shown = a
        result.removeAllViews()
        if (a == null) {
            result.addView(ui.card(20).apply {
                gravity = Gravity.CENTER_HORIZONTAL
                addView(ui.plate("12가 3456", 18, final = false))
                addView(ui.text("번호판을 고르고 상세 식별을 하면\n판독 결과와 자리별 근거가 여기에 나옵니다.", 13, C.MUTED).apply { gravity = Gravity.CENTER },
                    lp(WC, WC, top = ui.px(12)))
            }, lp(MW, WC))
            return
        }
        val g = a.agreement
        fun pct(r: Double) = (r * 100).roundToInt()

        // 1. 요약: 번호, 일치율, 자리별 일치율, 판독 정보
        val head = ui.card(16)
        head.addView(LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            addView(ui.plate(a.candidate, 24), lp(WC, WC))
            addView(ui.spacer(), lp(0, 1, 1f))
            if (g != null) addView(LinearLayout(this@MainActivity).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.END
                addView(ui.text("일치율", 11.5, C.MUTED))
                addView(ui.text("${pct(g.rate)}%", 24, C.PRIMARY, BOLD).apply { fontFeatureSettings = "tnum" })
            }, lp(WC, WC))
        }, lp(MW, WC))
        if (g != null) {
            head.addView(LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                background = ui.shape(C.OUTLINE, 3)
                addView(View(this@MainActivity).apply { background = ui.shape(C.PRIMARY, 3) }, lp(0, MW, g.rate.toFloat()))
                addView(View(this@MainActivity), lp(0, MW, (1 - g.rate).toFloat().coerceAtLeast(0f)))
            }, lp(MW, ui.px(6), top = ui.px(12)))
            head.addView(LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                for ((k, s) in g.slots.withIndex()) addView(LinearLayout(this@MainActivity).apply {
                    orientation = LinearLayout.VERTICAL
                    gravity = Gravity.CENTER_HORIZONTAL
                    val known = s.char != '?'
                    background = ui.shape(if (known) ColorUtils.withAlpha(C.PRIMARY, .07 + .28 * s.rate) else C.BG, 8)
                    setPadding(0, ui.px(6), 0, ui.px(6))
                    addView(ui.text(s.char.toString(), 17, if (known) C.INK else C.SUBTLE, BOLD).apply { gravity = Gravity.CENTER })
                    addView(ui.text("${pct(s.rate)}", 11, C.MUTED).apply { gravity = Gravity.CENTER; fontFeatureSettings = "tnum" })
                }, lp(0, WC, 1f, start = if (k > 0) ui.px(4) else 0))
            }, lp(MW, WC, top = ui.px(10)))
            head.addView(ui.text("자리별 일치율(%) · 프레임별 판독이 최종 글자와 같은 비율", 11, C.SUBTLE), lp(MW, WC, top = ui.px(6)))
        }
        head.addView(View(this).apply { setBackgroundColor(C.OUTLINE) }, lp(MW, 1, top = ui.px(14), bottom = ui.px(10)))
        fun info(key: String, value: String) = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(ui.text(key, 12.5, C.MUTED), lp(ui.px(72), WC))
            addView(ui.text(value, 13.5, C.INK), lp(0, WC, 1f))
            setPadding(0, ui.px(3), 0, ui.px(3))
        }
        head.addView(info("기존 OCR", a.ocrCandidate))
        head.addView(info("프레임", "검사 ${a.frames.count { it.read != null }} · 추적 ${a.frames.size} · 정렬 합성 ${a.study.selected.size}"))
        Report.assistNote(a).trim().removePrefix("보조 모델").trim().takeIf { it.isNotEmpty() }?.let { head.addView(info("보조 모델", it)) }
        val warning = Report.warning(a)
        val conflict = warning.startsWith("모델 불일치")
        head.addView(ui.text(warning, 12.5, if (conflict) C.WARN else C.MUTED).apply {
            background = ui.shape(if (conflict) C.WARN_SOFT else C.BG, 10)
            setPadding(ui.px(10), ui.px(8), ui.px(10), ui.px(8))
        }, lp(MW, WC, top = ui.px(10)))
        result.addView(head, lp(MW, WC))

        // 2. 영상 근거
        val images = ui.card(14)
        images.addView(ui.text("기준 프레임  #${a.reference}", 12.5, C.MUTED, MEDIUM))
        images.addView(image(a.referenceCrop), lp(MW, WC, top = ui.px(6)))
        images.addView(ui.text("정렬 합성 (보기용)", 12.5, C.MUTED, MEDIUM), lp(MW, WC, top = ui.px(12)))
        images.addView(image(a.study.average), lp(MW, WC, top = ui.px(6)))
        result.addView(images, lp(MW, WC, top = ui.px(10)))

        // 3. 자리별 근거 표(가로로 밀어 볼 수 있게)
        val table = ui.card(14)
        table.addView(ui.text("자리별 근거", 14, C.INK, MEDIUM))
        table.addView(HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            addView(ui.text(Report.slotTable(a), 12, C.INK).apply { typeface = Typeface.MONOSPACE; setLineSpacing(0f, 1.3f) })
        }, lp(MW, WC, top = ui.px(8)))
        result.addView(table, lp(MW, WC, top = ui.px(10)))
        result.addView(ui.text("검출 점수와 일치율은 정답 확률이 아닙니다. 원본 영상과 대조하세요.", 12, C.MUTED),
            lp(MW, WC, top = ui.px(10), bottom = ui.px(16)))
    }

    private fun image(m: Mat): ImageView {
        val bmp = Bitmap.createBitmap(m.cols(), m.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(m, bmp)
        return ImageView(this).apply {
            setImageBitmap(bmp)
            adjustViewBounds = true
            scaleType = ImageView.ScaleType.FIT_CENTER
            background = ui.shape(C.DARK, 10)
            clipToOutline = true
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
        val seg = if (a == null && b == null) "전체 영상" else "${a?.let { clock(it / fps) } ?: "처음"} ~ ${b?.let { clock(it / fps) } ?: "끝"}"
        summary.text = "구간  $seg   ·   상세 범위  ±$radiusValue"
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

    private inner class RowHolder {
        val time = ui.text("", 12.5, C.MUTED).apply { fontFeatureSettings = "tnum" }
        val plate = ui.plate("", 16)
        val badge = ui.text("", 12.5, C.ON_SOFT, MEDIUM).apply { setPadding(ui.px(9), ui.px(4), ui.px(9), ui.px(4)) }
        val view = LinearLayout(this@MainActivity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(ui.px(14), ui.px(11), ui.px(14), ui.px(11))
            addView(time, lp(ui.px(60), WC))
            addView(plate, lp(WC, WC))
            addView(ui.spacer(), lp(0, 1, 1f))
            addView(badge, lp(WC, WC))
            isClickable = true
        }
    }

    private fun bindRow(h: RowHolder, t: PlateTrack, fps: Double) {
        val a = t.analysis
        h.time.text = clock(t.first / fps)
        h.plate.text = a?.candidate ?: t.label
        ui.stylePlate(h.plate, final = a != null)
        val (text, fg, bg) = when {
            a?.agreement != null -> Triple("일치 ${(a.agreement!!.rate * 100).roundToInt()}%", C.ON_SOFT, C.PRIMARY_SOFT)
            a != null -> Triple("완료", C.ON_SOFT, C.PRIMARY_SOFT)
            t.state == "분석 중" -> Triple("분석 중…", C.PRIMARY, 0)
            t.state == "실패" -> Triple("실패", C.DANGER, 0xFFFEE2E2.toInt())
            else -> Triple(t.state, C.SUBTLE, 0)
        }
        h.badge.text = text
        h.badge.setTextColor(fg)
        h.badge.background = if (bg != 0) ui.shape(bg, 10) else null
        val ripple = android.graphics.drawable.RippleDrawable(ColorStateList.valueOf(0x140F172A),
            if (t === selected) ColorDrawable(0xFFF0FAF8.toInt()) else null, ColorDrawable(Color.WHITE))
        h.view.background = ripple
    }

    companion object {
        const val LOADING = "영상을 불러오는 중입니다. 잠시 뒤 다시 하세요."
        const val SCAN_HELP = "번호판 식별: 영상 전체에서 번호판을 찾아 상세 분석까지 합니다. " +
            "개별 상세 식별: 영상 속 번호판을 눌러 고른 뒤 그 번호판만 정밀 판독합니다."
    }
}

