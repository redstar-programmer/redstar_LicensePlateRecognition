"""다채널 영상의 채널 전환, 구간 지정, 구간 인식, 구간 영상 저장을 실제 화면으로 점검."""
from app import *
import time
from tempfile import TemporaryDirectory
from unittest.mock import patch
root=tk.Tk()
root.geometry('1300x820')
a=App(root)
root.update()
src=str(next(Path.cwd().glob('*.AVI')))
filedialog.askopenfilename=lambda **kw:src
a.open()
root.update()
names=a.channel['values']
print('채널', names)
assert len(names)==2 and str(a.channel['state'])=='readonly'

# 채널 전환: 같은 시각 유지, 다른 화면
a.seek(450)
front=np.asarray(a.frame).copy()
a.channel.current(1);a.switch_channel();root.update()
assert a.index==450 and a.path!=src and a.stream==1
rear=np.asarray(a.frame)
assert float(np.abs(front.astype(int)-rear).mean())>10
a.channel.current(0);a.switch_channel();root.update()
assert a.index==450 and a.path==src and np.array_equal(np.asarray(a.frame),front)
print('채널 전환 OK')

# 구간 지정 (끝을 먼저 찍어도 순서를 맞춘다)
a.seek(450);a.mark_segment(1)
a.seek(300);a.mark_segment(0)
assert a.segment==[300,450] and str(a.seg_save['state'])=='normal'
assert a.canvas.find_withtag('seg')
print('구간', a.seg_label['text'])

# 구간만 번호판 식별
a.toggle_scan()
t=time.time()
while a.scanning and time.time()-t<120:root.update();time.sleep(.05)
root.update()
print(a.scan_info['text'],[(r['frames'],r['label']) for r in a.tracks])
assert a.tracks and all(300<=r['frames'][0] and r['frames'][1]<=450 for r in a.tracks)

# 채널을 바꿔도 구간은 같은 시각으로 유지, 인식 목록은 채널별
found=list(a.tracks)
a.channel.current(1);a.switch_channel();root.update()
assert a.segment==[300,450] and not a.tracks
a.channel.current(0);a.switch_channel();root.update()
assert a.tracks==found, '원래 채널로 돌아오면 번호판 식별 결과가 남아 있어야 한다'
print('채널 왕복 후 인식 목록 유지 OK')

# 개별 번호판 상세 식별 결과도 채널별로 유지
a.scan_table.selection_set('0');root.update()
a.run.invoke()
t=time.time()
while a.busy and time.time()-t<120:root.update();time.sleep(.05)
root.update()
result=a.result['text']
a.channel.current(1);a.switch_channel();root.update()
assert a.result['text']=='판독 대기'
a.channel.current(0);a.switch_channel();root.update()
assert a.result['text']==result and a.data, (result,a.result['text'])
print('개별 번호판 상세 식별 결과 유지', result)

# 인식 중에 채널을 바꿔도 뒤에서 계속되고, 두 채널을 동시에 인식할 수 있다
a.clear_segment()
a.toggle_scan();root.update()
a.channel.current(1);a.switch_channel();root.update()
assert not a.scanning and a.scan_jobs
a.toggle_scan();root.update()
t=time.time()
while a.scan_jobs and time.time()-t<240:root.update();time.sleep(.05)
root.update()
rear=list(a.tracks)
print('채널 2', len(rear),'개 ·', a.status['text'])
a.channel.current(0);a.switch_channel();root.update()
print('채널 1', len(a.tracks),'개')
assert len(a.tracks)>=5 and str(a.scan_all['text'])=='번호판 식별'
a.channel.current(1);a.switch_channel();root.update()
assert a.tracks==rear
a.seek(450);a.mark_segment(1);a.seek(300);a.mark_segment(0)

# 구간 영상 저장: 모든 채널 원본 그대로
with TemporaryDirectory() as tmp:
    out=Path(tmp)/'구간.avi'
    with patch.object(filedialog,'asksaveasfilename',return_value=str(out)):
        a.save_segment()
    t=time.time()
    while not a.status['text'].startswith('구간 영상 저장 완료') and time.time()-t<60:root.update();time.sleep(.05)
    print(a.status['text'])
    info=channels.parse(out)
    counts={k:len(v) for k,v in info['by_stream'].items()}
    print('저장 파일 트랙', counts)
    assert len(channels.video_streams(info))==2 and counts[0]==counts[1]>=151
a.clear_segment()
assert a.segment==[None,None] and str(a.seg_save['state'])=='disabled'
root.destroy()
print('OK')
