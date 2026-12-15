import tkinter as tk
from tkinter import ttk

from pathlib import Path
import numpy as np
from PIL import Image,ImageTk
import korean
from evidence_png import warning

def agreement_note(info):
    """'일치율 87%   (3 92 · 1 40 · …)' 한 줄. 자리별은 프레임 판독 중 최종 글자와 같은 비율."""
    if not info:return ''
    per=' · '.join(f"{r['char']} {r['rate']:.0%}".replace('%','') for r in info['slots'])
    return f"일치율 {info['rate']:.0%}   (자리별 % : {per})\n"

def assist_note(info):
    """One line about the assist model: which ? slots it filled and where it disagrees."""
    if not info:return ''
    parts=[f"{int(j)+1}번째 ?→{c}" for j,c in info['filled'].items()]
    parts+=[f"{int(j)+1}번째 {c}로 읽음(원본 확인)" for j,c in info['disagree'].items()]
    return '\n보조 모델   '+(', '.join(parts) if parts else f"추가 정보 없음 (유효 {info['reads']}장)")

def auto(app,e):
    if app.frame is None or app.busy:return
    x,y=app.point(e)
    l,t=max(0,x-300),max(0,y-200)
    W,H=app.frame.size
    roi=app.frame.crop((l,t,min(W,x+300),min(H,y+200)))
    choices=[]
    for hit in korean.detect(np.asarray(roi.convert('L')),plate=True):
        a,b,w,h=hit['box']
        dist=((a+w/2+l-x)/w)**2+((b+h/2+t-y)/h)**2
        if hit['score']>=.35 and w>=18 and h>=7 and dist<1.5:
            left,top=max(0,round(l+a)),max(0,round(t+b))
            choices.append((dist,(left,top,min(round(w),W-left),min(round(h),H-top))))
    if not choices:
        app.status.config(text='검출 실패 · Shift+드래그로 직접 지정하세요.')
        return
    app.box=min(choices)[1]
    app.rect()
    app.status.config(text='자동 선택 영역을 확인한 뒤 분석하세요.')

def evidence(app,study=None):
    win=tk.Toplevel(app.root)
    win.title('자리별 검출 근거')
    study=study or app.study
    slots=study['slots']
    ttk.Label(win,text=warning(study),padding=8).pack()
    table=ttk.Treeview(win,columns=('n','final','ocr','strips','scores'),show='headings',height=8)
    table.tag_configure('check',foreground='#92400e',background='#fef3c7')
    for k,title,w in zip(table['columns'],['위치','종합','기존 OCR','숫자 분리 판독 · 장수','전용 모델 후보 · 검출 수 · 평균 점수'],[55,70,90,190,340]):
        table.heading(k,text=title)
        table.column(k,width=w,anchor='center')
    table.pack(fill='x',padx=8)
    for i,row in enumerate(slots):
        scores=sorted(row['stats'].items(),key=lambda x:-sum(x[1]))
        line='   '.join(f'{c}  {len(v)}장  {np.mean(v):.2f}' for c,v in scores)
        groups=sorted(row.get('strip_votes',{}).items(),key=lambda pair:-len(pair[1]))
        grouped='   '.join(f'{c} ({len(v)}장)' for c,v in groups[:3])
        table.insert('','end',iid=str(i),values=(i+1,row['choice'],row['ocr'],grouped or '—',line or '검출 없음'),
                     tags=('check',) if row.get('conflict') else ())
    ttk.Label(win,text='검출 점수는 정답 확률이 아닙니다. 행을 눌러 각 모델의 근거를 확인하세요.',style='Muted.TLabel').pack()
    info=ttk.Label(win,wraplength=615,padding=10)
    info.pack()
    preview=ttk.Label(win)
    preview.pack()
    def select(event):
        if not table.selection():return
        row=slots[int(table.selection()[0])]
        hits=sorted(row['evidence'],key=lambda h:-h['score'])
        separate=[dict(char=c,**r) for c,votes in row.get('strip_votes',{}).items() for r in votes]
        separate.sort(key=lambda r:-r['score'])
        def observations(group):
            return '   '.join(f"{Path(h['file']).name}  {h['char']} {h['score']:.2f}" for h in group[:10]) or '—'
        group=separate or hits
        source='아래 원본   '+Path(group[0]['file']).name if group else ''
        info.config(text='전용 모델   '+observations(hits)+'\n숫자 분리   '+observations(separate)+'\n'+source)
        preview.config(image='')
        if group and Path(group[0]['file']).exists():
            with Image.open(group[0]['file']) as im:
                preview.pic=ImageTk.PhotoImage(im.resize((640,160)))
                preview.config(image=preview.pic)
    table.bind('<<TreeviewSelect>>',select)
    first=next((i for i,row in enumerate(slots) if row.get('conflict')),len(slots)-5)
    table.selection_set(str(first))

