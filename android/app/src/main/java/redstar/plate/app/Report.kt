package redstar.plate.app

import redstar.plate.Analysis
import kotlin.math.roundToInt

/** 결과 문구(PC판 review_ui·evidence_png와 같은 표현) */
object Report {
    private fun pct(r: Double) = (r * 100).roundToInt()

    fun agreementNote(a: Analysis): String {
        val g = a.agreement ?: return ""
        val per = g.slots.joinToString(" · ") { "${it.char} ${pct(it.rate)}" }
        return "일치율 ${pct(g.rate)}%   (자리별 % : $per)\n"
    }

    fun assistNote(a: Analysis): String {
        val info = a.assist ?: return ""
        val parts = info.filled.map { (j, c) -> "${j + 1}번째 ?→$c" } + info.disagree.map { (j, c) -> "${j + 1}번째 ${c}로 읽음(원본 확인)" }
        return "\n보조 모델   " + if (parts.isNotEmpty()) parts.joinToString(", ") else "추가 정보 없음 (유효 ${info.reads}장)"
    }

    fun warning(a: Analysis): String {
        val conflicts = a.slots.filter { it.conflict }.map { row ->
            val chars = mutableListOf(row.ocr.toString(), (row.stripChoice ?: '?').toString())
            if (row.stats.isNotEmpty()) chars.add(row.stats.keys.maxBy { row.stats[it]!!.sum() })
            "${row.index}번째 " + chars.filter { it != "?" }.distinct().joinToString(" / ")
        }
        return if (conflicts.isNotEmpty()) "모델 불일치 · " + conflicts.joinToString(", ") + "  (원본 확인)"
        else "여러 프레임의 추정 결과입니다. 원본과 대조하세요."
    }

    /** 자리별 근거: 위치 · 종합 · 기존 OCR · 숫자 분리 판독 · 전용 모델 후보 */
    fun slotTable(a: Analysis): String {
        if (a.slots.isEmpty()) return "자리를 나누지 못했습니다(글자 검출 부족)."
        val sb = StringBuilder("자리 종합 OCR  숫자분리      전용모델(장·평균)\n")
        for (row in a.slots) {
            val strips = row.stripVotes.entries.sortedByDescending { it.value.size }.take(3).joinToString(" ") { "${it.key}(${it.value.size})" }
            val stats = row.stats.entries.sortedByDescending { it.value.sum() }.take(3)
                .joinToString(" ") { "${it.key} ${it.value.size} ${"%.2f".format(it.value.average())}" }
            val flag = if (row.conflict) " ⚠" else ""
            sb.append("%2d   %s    %s    %-12s %s%s\n".format(row.index, row.choice, row.ocr, strips.ifEmpty { "—" }, stats.ifEmpty { "검출 없음" }, flag))
        }
        return sb.toString().trimEnd()
    }
}
