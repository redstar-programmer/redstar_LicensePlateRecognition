"""실제 영상 회귀 테스트.

python -X utf8 regression/run.py            # 전체 실행, baseline과 비교
python -X utf8 regression/run.py A1 B2      # 일부 사례만
python -X utf8 regression/run.py --update   # 현재 결과를 baseline으로 저장

cases.json의 expected에서 ?는 정답을 모르는 자리이며 채점하지 않습니다.
confirmed가 false인 정답은 사람이 원본으로 확인하기 전의 잠정값입니다.
가장 중요한 지표는 '오답'(?가 아닌데 틀린 글자)입니다. 기권(?)은 오답보다 낫습니다.
"""
from pathlib import Path
import json, sys, tempfile, time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from analysis_plate import analyze  # noqa: E402

CASES = HERE / 'cases.json'
BASELINE = HERE / 'baseline.json'


def score(candidate, expected):
    """Return per-slot counts. Unknown expected slots are skipped."""
    out = dict(correct=0, wrong=0, abstain=0, format=False)
    if not expected:
        return out
    if candidate.startswith('…'):
        body = candidate[1:]
        candidate = '?' * (len(expected) - len(body)) + body if len(body) <= len(expected) else candidate
    if len(candidate) != len(expected):
        out['format'] = True
        out['abstain'] = sum(c != '?' for c in expected)
        return out
    for got, want in zip(candidate, expected):
        if want == '?':
            continue
        if got == '?':
            out['abstain'] += 1
        elif got == want:
            out['correct'] += 1
        else:
            out['wrong'] += 1
    return out


def run(case):
    video = ROOT / case['video']
    if not video.exists():
        return dict(error=f'영상 없음: {case["video"]}')
    started = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            data, _ = analyze(video, case['frame'], tuple(case['box']), case.get('radius', 30),
                              lambda _: None, root=tmp)
        except Exception as exc:  # 회귀 결과로 기록
            return dict(error=f'{type(exc).__name__}: {exc}')
    study = data['comparison']
    return dict(candidate=data['candidate'], ocr=data['ocr_candidate'], tracked=len(data['frames']),
                aligned=study['used'],
                conflicts=[r['index'] for r in study['slots'] if r.get('conflict')],
                seconds=round(time.time() - started, 1))


def main(argv):
    update = '--update' in argv
    names = [a for a in argv if not a.startswith('--')]
    if not CASES.exists():
        print(f'{CASES.name}가 없습니다. cases.example.json을 cases.json으로 복사해 자신의 영상과 정답으로 채우세요.\n'
              '(실제 차량 번호가 들어가므로 cases.json과 baseline.json은 git에 올리지 않습니다.)')
        return 2
    cases = json.loads(CASES.read_text(encoding='utf8'))['cases']
    if names:
        cases = [c for c in cases if c['name'] in names]
    baseline = json.loads(BASELINE.read_text(encoding='utf8')) if BASELINE.exists() else {}
    results, totals, changed = {}, dict(correct=0, wrong=0, abstain=0, format=0), []
    print(f'{"사례":<5}{"정답":<11}{"결과":<12}{"정/오/기권":<11}{"추적":>4}{"정렬":>4}  비고')
    for case in cases:
        r = run(case)
        results[case['name']] = r
        expected = case.get('expected')
        note = []
        if 'error' in r:
            got, s = 'ERROR', score('', expected)
            note.append(r['error'])
        else:
            got, s = r['candidate'], score(r['candidate'], expected)
            if r['conflicts']:
                note.append('불일치 ' + ','.join(map(str, r['conflicts'])))
        for k in ('correct', 'wrong', 'abstain'):
            totals[k] += s[k]
        totals['format'] += s['format']
        if s['format']:
            note.append('형식 불일치')
        if expected and not case.get('confirmed'):
            note.append('정답 미확인')
        old = baseline.get(case['name'], {}).get('candidate')
        if old is not None and old != r.get('candidate'):
            changed.append(case['name'])
            note.append(f'baseline {old} → 변경')
        counts = f"{s['correct']}/{s['wrong']}/{s['abstain']}" if expected else '—'
        print(f"{case['name']:<5}{expected or '—':<11}{got:<12}{counts:<11}"
              f"{r.get('tracked', 0):>4}{r.get('aligned', 0):>4}  {' · '.join(note)}", flush=True)
    print(f"\n합계  정답 {totals['correct']}  오답 {totals['wrong']}  기권 {totals['abstain']}"
          f"  형식 불일치 {totals['format']}  baseline 변경 {len(changed)}")
    if update:
        baseline.update(results)
        BASELINE.write_text(json.dumps(baseline, ensure_ascii=False, indent=2), encoding='utf8')
        print('baseline.json 갱신')
        return 0
    return 1 if totals['wrong'] or changed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
