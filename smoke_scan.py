"""영상 열기 → 번호판 식별 → 목록/박스 클릭 선택 → 확대 후 드래그 이동 → 개별 번호판 상세 식별까지 실제 화면으로 점검."""
from app import *
import time
from types import SimpleNamespace as Ev
root=tk.Tk()
root.geometry('1300x820')
a=App(root)
root.update()
filedialog.askopenfilename=lambda **kw:str(next(Path.cwd().glob('*.AVI')))
a.open()
root.update()
time.sleep(1);root.update()
assert not a.tracks and not a.scanning, '영상을 열기만 해서는 인식하지 않는다'
assert a.run['text']=='개별 번호판 상세 식별' and str(a.run['state'])=='normal'

# 번호판 식별 시작 → 중지 → 다시 시작
a.toggle_scan();root.update()
assert a.scanning and a.scan_all['text']=='식별 중지'
time.sleep(1);root.update()
a.toggle_scan();root.update()
assert not a.scanning and a.scan_all['text']=='번호판 식별'
a.toggle_scan()
t=time.time()
while not a.tracks and time.time()-t<180:root.update();time.sleep(.05)
root.update()
print(a.scan_info['text'],f'{time.time()-t:.0f}초')
for k,r in enumerate(a.tracks):print(k+1,r['frames'],r['best'],r['box'],r['label'])
assert len(a.tracks)>=4 and a.scan_table.get_children()
assert '번호판 분석' in root.title() and not hasattr(a,'import_btn')

# 번호판 식별은 찾은 번호판마다 상세 분석까지 이어서 한다
while a.scanning and time.time()-t<400:root.update();time.sleep(.05)
root.update()
print(a.scan_info['text'],f'{time.time()-t:.0f}초')
for k,r in enumerate(a.tracks):print(k+1,r['frames'],r['label'],'→',r.get('result'),r.get('status'))
assert all(r.get('status')=='완료' and r.get('result') for r in a.tracks)
assert a.scan_table.item('0')['values'][1]==a.tracks[0]['result']
a.scan_table.selection_set('2');root.update()
assert a.result['text']==a.tracks[2]['result'] and a.dest==a.tracks[2]['analysis'][1]
assert (a.dest/'evidence.png').exists()
print('목록 선택 → 상세 분석 결과', a.result['text'])

# 목록 선택: 가장 잘 보인 프레임으로 이동하고 박스를 잡는다
a.scan_table.selection_set('0')
root.update()
first=a.tracks[0]
assert a.index==first['best'] and a.box==tuple(first['box']) and a.chosen==0
assert a.canvas.find_withtag('scan')

# 영상 속 박스 클릭: 다른 번호판을 화면에서 직접 고른다 (검출 사이 프레임이면 다시 검출해 정확히 맞춘다)
k=len(a.tracks)-1
other=a.tracks[k]
middle=(other['hits'][0]['frame']+other['hits'][1]['frame'])//2
a.seek(middle)
bx,by,bw,bh=scan.box_at(other,middle)
sx,sy=a.dx+(bx+bw/2-a.x)*a.s,a.dy+(by+bh/2-a.y)*a.s
a.press(Ev(x=sx,y=sy));a.release(Ev(x=sx,y=sy))
root.update()
assert a.chosen==k and a.box and a.index==middle, (a.chosen,a.box)
print('박스 클릭 선택', middle, a.box)

# 확대 후 드래그는 화면만 이동하고 선택 박스는 바꾸지 않는다
box=a.box
a.cx,a.cy=1280,720
a.zoom=4;a.draw()
before=a.x,a.y
a.press(Ev(x=600,y=400));a.pan(Ev(x=500,y=350));a.pan(Ev(x=400,y=300));a.release(Ev(x=400,y=300))
assert (a.x,a.y)!=before and a.x>before[0] and a.y>before[1], (before,(a.x,a.y))
assert a.box==box
print('드래그 이동', before,'→',(a.x,a.y))

# Shift+드래그로 직접 지정
a.reset()
a.press_box(Ev(x=100,y=100));a.drag(Ev(x=200,y=140))
assert a.box and a.box[2]>20
a.box=box

# 개별 번호판 상세 식별 (번호판 식별 목록에서 고른 번호판)
a.run.invoke()
t=time.time()
while a.busy and time.time()-t<120:root.update();time.sleep(.05)
root.update()
print(a.result['text'])
assert a.dest and a.tabs.index('current')==1
root.destroy()
print('OK')
