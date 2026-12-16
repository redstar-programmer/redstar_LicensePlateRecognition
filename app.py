import layout
import review_ui
import evidence_png
import shutil
import os, queue, threading
from functools import partial
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
from analysis_plate import analyze, cv, Path
import scan
import channels
from version import __version__

class App:
    def __init__(self,root):
        self.root=root
        root.title(f'번호판 분석 v{__version__}  |  로컬 영상 분석')
        icon=Path(__file__).parent/'assets'
        try:
            root.iconbitmap(default=str(icon/'icon.ico'))  # 작업 표시줄·창 (Windows)
            self.icon=tk.PhotoImage(file=str(icon/'icon.png'))
            root.iconphoto(True,self.icon)
        except tk.TclError:pass  # 아이콘 파일이 없어도 앱은 실행
        self.cap=self.frame=self.box=self.dest=None
        self.rows={}
        self.candidate=''
        self.busy=False
        self.zoom=1
        self.tracks=[]
        self.chosen=None
        self.source=None  # 사용자가 연 원본 파일. self.path는 현재 채널 파일
        self.channels=[]
        self.stream=None
        self.segment=[None,None]  # 현재 채널 프레임 번호
        # 채널(파일)별: 진행 중인 번호판 식별, 끝난 인식 목록, 마지막 개별 번호판 상세 식별 결과
        self.scan_jobs,self.scan_cache,self.results,self.path_names={},{},{},{}
        self.segment_job=0  # 구간 저장 작업 번호(늦게 온 이전 작업 메시지 구분)
        self.q=queue.Queue()
        layout.layout(self)
        c=self.canvas
        c.bind('<Configure>',lambda e:self.draw())
        c.bind('<MouseWheel>',self.wheel)
        c.bind('<Button-3>',lambda e:self.reset())
        c.bind('<Button-1>',self.press)
        c.bind('<B1-Motion>',self.pan)
        c.bind('<ButtonRelease-1>',self.release)
        # 직접 영역 지정은 Shift+드래그. 일반 드래그는 확대 화면 이동.
        c.bind('<Shift-Button-1>',self.press_box)
        c.bind('<Shift-B1-Motion>',self.drag)
        c.bind('<Double-Button-1>',lambda e:review_ui.auto(self,e))
        self.fps=30
        self.poll()

    def evidence(self):
        review_ui.evidence(self)

    def open_results(self):
        if self.dest:os.startfile(self.dest)

    def save_evidence(self, data=None, dest=None, parent=None):
        if data is None:
            data,dest=self.data,self.dest
        parent=parent or self.root
        target=filedialog.asksaveasfilename(parent=parent,title='판독 근거 이미지 저장',
            initialfile=f'번호판_판독근거_{dest.name}.png',defaultextension='.png',
            filetypes=[('PNG 이미지','*.png')])
        if not target:return
        path=Path(target)
        if path.suffix.lower()!='.png':
            return messagebox.showerror('저장 오류','PNG 확장자로 저장하세요.',parent=parent)
        try:
            source=dest/evidence_png.FILENAME
            if not source.exists():
                evidence_png.generate(data,dest)
            if path.resolve()!=source.resolve():
                study=data.get('comparison',data)
                protected={Path(m['file']).resolve() for m in study['inputs']}
                if path.resolve() in protected or path.resolve().parent==dest.resolve() and path.exists():
                    return messagebox.showerror('저장 오류','원본 또는 분석 이미지와 다른 이름을 선택하세요.',parent=parent)
                shutil.copyfile(source,path)
        except OSError as exc:
            return messagebox.showerror('PNG 저장 실패',str(exc),parent=parent)
        self.status.config(text=f'판독 근거 이미지 저장 완료   ·   {path}')

    def open(self):
        if self.busy:return
        path=filedialog.askopenfilename(filetypes=[('영상','*.avi *.mp4 *.mov *.mkv *.ts'),('모든 파일','*.*')])
        if not path:return
        found=channels.describe(path)
        for stop in self.scan_jobs.values():stop.set()  # 다른 영상: 이전 영상의 인식은 멈추고 결과도 버린다
        self.scan_jobs,self.scan_cache,self.results={},{},{}
        self.path_names={path:found[0][1]}
        if not self.load(path,0):return
        self.source,self.channels,self.stream=path,found,found[0][0]
        self.channel.config(values=[name for _,name in found],state='readonly' if len(found)>1 else 'disabled')
        self.channel.current(0)
        self.segment=[None,None]
        self.show_segment()
        self.status.config(text=Path(path).name+(f'   |   채널 {len(found)}개' if len(found)>1 else '')+
                           '   |   번호판 식별 또는 개별 번호판 상세 식별로 번호판을 찾으세요.')

    def load(self,path,index):
        """Open one channel file and show `index`. That channel's scan list and last analysis come back."""
        cap=cv.VideoCapture(path)
        if not cap.isOpened() or cap.get(7)<1:
            cap.release()
            messagebox.showerror('영상 오류','영상 길이 또는 코덱을 확인하세요.')
            return False
        if self.cap:self.cap.release()
        self.path,self.cap=path,cap
        self.fps=cap.get(5) or 30
        self.slider.configure(to=int(cap.get(7))-1)
        self.index=-1
        for b in (self.scan_all,self.run,*self.seg_buttons[:2]):b.config(state='normal')
        self.clear()
        self.set_tracks(self.scan_cache.get(path,[]))
        self.scan_all.config(text='식별 중지' if self.scanning else '번호판 식별')
        self.scan_info.config(text=self.scan_note(self.tracks) if path in self.scan_cache else
                              '번호판 식별 중…' if self.scanning else layout.SCAN_HELP)
        self.seek(index)
        self.tabs.select(0)
        if path in self.results:self.show(*self.results[path],remember=False)
        return True

    def switch_channel(self):
        """같은 시각을 유지한 채 다른 채널(전방·후방 등)로 바꾼다."""
        k=self.channel.current()
        stream=self.channels[k][0]
        if self.busy or stream==self.stream:
            self.channel.current([s for s,_ in self.channels].index(self.stream))
            return
        seconds=max(0,self.index)/self.fps
        try:
            self.status.config(text='채널 준비 중…')
            self.root.update_idletasks()
            path=channels.channel_path(self.source,stream)
        except Exception as exc:
            self.channel.current([s for s,_ in self.channels].index(self.stream))
            return messagebox.showerror('채널 전환 실패',str(exc))
        segment=[None if f is None else f/self.fps for f in self.segment]
        self.path_names[path]=self.channels[k][1]
        if not self.load(path,0):return
        self.stream=stream
        last=int(self.slider['to'])  # 안드로이드와 같이 새 채널의 [0, 마지막 프레임]으로 제한
        self.segment=[None if s is None else min(max(round(s*self.fps),0),last) for s in segment]
        self.show_segment()
        self.seek(round(seconds*self.fps))
        self.status.config(text=f'{Path(self.source).name}   |   {self.channels[k][1]}')

    def mark_segment(self,which):
        if self.frame is None:return
        self.segment[which]=self.index
        a,b=self.segment
        if a is not None and b is not None and a>b:self.segment=[b,a]
        self.show_segment()

    def clear_segment(self):
        self.segment=[None,None]
        self.show_segment()

    def show_segment(self):
        a,b=getattr(self,'segment',[None,None])
        def t(f):return '—' if f is None else f'{f/self.fps:.2f}초 (#{f})'
        if a is None and b is None:text='지정 안 됨'
        else:text=f'{t(a)}  ~  {t(b)}'+(f'   ·   {(b-a+1)/self.fps:.1f}초 길이' if a is not None and b is not None else '')
        self.seg_label.config(text=text)
        whole=a is not None and b is not None
        self.seg_save.config(state='normal' if whole else 'disabled')
        self.seg_clear.config(state='normal' if a is not None or b is not None else 'disabled')
        self.draw()

    def save_segment(self):
        a,b=self.segment
        if a is None or b is None:return
        start,end=a/self.fps,b/self.fps
        src=Path(self.source)
        ext=src.suffix if src.suffix.lower()=='.avi' else '.mp4'
        target=filedialog.asksaveasfilename(parent=self.root,title='구간 영상 저장',defaultextension=ext,
            initialfile=f'{src.stem}_{start:.1f}-{end:.1f}s{ext}',filetypes=[('영상',f'*{ext}')])
        if not target:return
        if Path(target).resolve()==src.resolve():
            return messagebox.showerror('저장 오류','원본과 다른 이름을 고르세요.')
        self.seg_save.config(state='disabled')
        self.status.config(text='구간 영상 저장 중…')
        source,path=self.source,self.path  # 저장 중에 다른 영상을 열어도 시작할 때의 원본으로 저장한다
        self.segment_job+=1
        job=self.segment_job
        def work():
            try:
                how=channels.export(source,target,start,end,progress=lambda s:self.q.put(('segment_progress',path,s,job)))
                self.q.put(('segment_done',path,f'구간 영상 저장 완료 · {how}   ·   {target}',job))
            except Exception as exc:self.q.put(('segment_done',path,exc,job))
        threading.Thread(target=work,daemon=True).start()

    def set_tracks(self,tracks):
        self.tracks,self.chosen=tracks,None
        self.scan_table.delete(*self.scan_table.get_children())
        for k,t in enumerate(tracks):
            self.scan_table.insert('','end',iid=str(k),values=self.row(t),tags=self.row_tags(t))

    def row(self,t):
        a,b=t['frames']
        when=f'{a/self.fps:.1f}~{b/self.fps:.1f}초' if a!=b else f'{a/self.fps:.2f}초'
        rate=(t.get('analysis') or [{}])[0].get('agreement')
        return when,t.get('result') or t['label'],f"{rate['rate']:.0%}" if rate else '',t.get('status','')

    @staticmethod
    def row_tags(t):
        return () if 'result' in t else ('prelim',)  # 예비 판독은 흐리게

    def update_row(self,k):
        t=self.tracks[k]
        if self.scan_table.exists(str(k)):
            self.scan_table.item(str(k),values=self.row(t),tags=self.row_tags(t))

    @property
    def scanning(self):
        """현재 채널의 번호판 식별이 진행 중인지. 다른 채널의 인식은 뒤에서 계속된다."""
        job=self.scan_jobs.get(getattr(self,'path',None))
        return job is not None and not job.is_set()

    def stop_scan(self):
        job=self.scan_jobs.pop(getattr(self,'path',None),None)
        if job:job.set()
        for k,t in enumerate(self.tracks):  # 상세 분석 전에 멈춘 번호판
            if t.get('status') in ('대기','분석 중'):
                t['status']='중지'
                self.update_row(k)
        self.scan_all.config(text='번호판 식별')
        self.update_progress()

    def update_progress(self):
        if self.busy or any(not j.is_set() for j in self.scan_jobs.values()):self.progress.start(14)
        else:self.progress.stop()

    @staticmethod
    def scan_note(tracks):
        if not tracks:
            return '번호판을 찾지 못했습니다. 번호판을 더블클릭하거나 Shift+드래그로 지정해 개별 번호판 상세 식별하세요.'
        done=sum('result' in t for t in tracks)
        if done==len(tracks):
            return f'번호판 {len(tracks)}개 · 상세 분석 완료. 고르면 분석 결과가 보입니다(분석 결과 탭).'
        return f'번호판 {len(tracks)}개 · 상세 분석 {done}개 완료. 흐린 글씨는 빠른 예비 판독입니다.'

    def source_label(self):
        return self.source if len(self.channels)<2 else f'{self.source} · {self.path_names.get(self.path,"").split("  ")[0]}'

    def toggle_scan(self):
        """번호판 식별: 현재 채널을 백그라운드로 스캔. 진행 중에 다시 누르면 중지."""
        if self.frame is None:return
        if self.scanning:
            self.stop_scan()
            self.scan_info.config(text='번호판 식별을 중지했습니다.')
            return
        path=self.path
        stop=self.scan_jobs[path]=threading.Event()
        self.scan_cache.pop(path,None)
        a,b=self.segment
        first,last=(a,b) if a is not None and b is not None else (0,None)  # 구간을 지정했으면 그 구간만
        self.set_tracks([])
        self.scan_all.config(text='식별 중지')
        self.scan_info.config(text='지정 구간 식별 중…' if last is not None else '번호판 식별 중…')
        self.tabs.select(0)
        self.update_progress()
        radius,source=int(self.radius.get()),self.source_label()
        def say(kind,value):self.q.put((kind,path,value,stop))
        def work():
            # 1) 번호판 찾기  2) 찾은 번호판마다 상세 분석(개별 번호판 상세 식별과 같은 analyze)
            try:
                found=scan.scan(path,lambda s:say('scan_progress',s),stop=stop.is_set,first=first,last=last)
            except Exception as exc:
                return say('scan_done',exc)
            if found is None:return
            for t in found:t['status']='대기'
            say('scan_done',found)
            for k,t in enumerate(found):
                if stop.is_set():return
                say('scan_item',(k,'분석 중',None))
                try:
                    data,dest=analyze(path,t['best'],tuple(t['box']),radius,
                                      lambda s,k=k:say('scan_progress',f'상세 분석   {k+1} / {len(found)}   ·   {s}'),
                                      source=source)
                    try:evidence_png.generate(data,dest)
                    except OSError as exc:data['export_error']=str(exc)
                    say('scan_item',(k,data,dest))
                except Exception as exc:
                    say('scan_item',(k,exc,None))
            say('scan_finished',None)
        threading.Thread(target=work,daemon=True).start()

    def scan_message(self,kind,path,value,job=None):
        if kind=='segment_progress':  # 지금 보는 영상의 마지막 저장 작업만 상태 줄에
            if job==self.segment_job and path==self.path:self.status.config(text=value)
            return
        if kind=='segment_done':
            latest=job==self.segment_job
            if latest:self.show_segment()  # 그 뒤에 시작한 저장이 있으면 버튼은 그쪽이 정한다
            shown=latest and path==self.path  # 상태 줄은 지금 보는 영상의 마지막 저장 작업만
            if isinstance(value,Exception):
                if shown:self.status.config(text='구간 영상 저장 실패')
                return messagebox.showerror('구간 저장 실패',str(value))  # 실패는 다른 영상을 보는 중이어도 알린다
            if shown:self.status.config(text=value)
        if self.scan_jobs.get(path) is not job:return  # 중지했거나 다시 시작했거나 다른 영상을 연 뒤의 메시지
        current=path==self.path
        name=self.path_names.get(path,'다른 채널').split('  ')[0]
        if kind=='scan_progress':
            if current:self.scan_info.config(text=value)
            return
        if kind=='scan_item':
            k,data,dest=value
            t=self.scan_cache[path][k]
            if data=='분석 중':t['status']='분석 중'
            elif isinstance(data,Exception):t['status'],t['error']='실패',str(data)
            else:
                t['analysis'],t['result'],t['status']=(data,dest),data['candidate'],'완료'
            if current:
                self.update_row(k)
                if self.chosen==k and 'analysis' in t:self.show_track(k)
            return
        if kind=='scan_finished':
            self.scan_jobs.pop(path)
            self.update_progress()
            tracks=self.scan_cache[path]
            if current:
                self.scan_all.config(text='번호판 식별')
                self.scan_info.config(text=self.scan_note(tracks))
                self.status.config(text=Path(self.source).name+f'   |   번호판 {len(tracks)}개 · 상세 분석 완료')
            else:
                self.status.config(text=f'{name} 번호판 식별 완료 · 번호판 {len(tracks)}개 (그 채널로 바꾸면 보입니다)')
            return
        # scan_done: 번호판 목록이 나왔다. 상세 분석은 이어서 진행된다
        if isinstance(value,Exception):
            self.scan_jobs.pop(path)
            self.update_progress()
            if current:
                self.scan_all.config(text='번호판 식별')
                self.scan_info.config(text=f'번호판 식별 실패 · 개별 번호판 상세 식별이나 Shift+드래그를 쓰세요.  ({value})')
            return
        self.scan_cache[path]=value  # 채널을 바꿨다 돌아와도 남는다
        if not value:
            self.scan_jobs.pop(path)
            self.update_progress()
        if not current:return
        if not value:self.scan_all.config(text='번호판 식별')
        self.set_tracks(value)
        self.scan_info.config(text=self.scan_note(value))
        self.status.config(text=Path(self.source).name+f'   |   번호판 {len(value)}개 발견 · 상세 분석 중')
        self.draw()

    def choose_scan(self):
        if not self.scan_table.selection():return
        k=int(self.scan_table.selection()[0])
        if k==self.chosen and self.box:return
        t=self.tracks[k]
        self.chosen=k
        self.seek(t['best'])
        self.box=tuple(t['box'])
        self.show_track(k)

    def show_track(self,k):
        """스캔 목록의 번호판 하나: 상세 분석이 끝났으면 그 결과를 분석 결과 탭에 띄운다."""
        t=self.tracks[k]
        if 'analysis' in t and not self.busy:
            self.clear()
            self.show(*t['analysis'],remember=False)
            self.status.config(text=f"번호판 {k+1}   ·   상세 분석 {t['result']}   ·   분석 결과 탭에서 근거를 확인하세요.")
        else:
            note={'실패':'상세 분석 실패 · 개별 번호판 상세 식별을 눌러 다시 시도하세요.','중지':"상세 분석 전 중지 · '개별 번호판 상세 식별'을 누르세요."}
            self.status.config(text=f"번호판 {k+1}   ·   예비 판독 {t['label']}   ·   "+
                               note.get(t.get('status'),"상세 분석을 기다리는 중입니다. 바로 보려면 '개별 번호판 상세 식별'을 누르세요."))
        self.draw()

    def open_track(self):
        """목록 더블클릭: 분석이 끝났으면 결과 탭, 아니면 바로 개별 번호판 상세 식별."""
        if self.chosen is not None and 'analysis' in self.tracks[self.chosen]:self.tabs.select(1)
        else:self.start()

    def scan_boxes(self):
        """(track index, box) visible on the current frame."""
        out=[]
        for k,t in enumerate(self.tracks):
            b=scan.box_at(t,self.index)
            if b:out.append((k,b))
        return out

    def clear(self):
        self.export.config(state='disabled')
        self.data=None
        self.folder.config(state='disabled')
        self.view.config(state='disabled',values=())
        self.view.set('합성 이미지')
        self.details.config(state='disabled')
        self.compare.config(state='disabled')
        self.rows={}
        self.candidate=''
        self.result.config(text='판독 대기')
        self.rect()
        self.table.delete(*self.table.get_children())
        self.dest=None
        self.summary.config(text='분석 후 번호 후보와 근거가 표시됩니다.')
        self.info.config(text='')
        for label in (self.merge,self.sample):label.config(image='')

    def move(self,n):
        if self.cap:self.seek(self.index+round(n))

    def seek(self,value):
        if not self.cap:return
        i=max(0,min(int(value),int(self.slider['to'])))
        self.slider.set(i)
        if i==self.index:return
        self.cap.set(1,i)
        ok,a=self.cap.read()
        if not ok:
            self.slider.set(max(self.index,0))
            self.status.config(text='프레임 읽기 실패')
            return
        self.frame=Image.fromarray(cv.cvtColor(a,cv.COLOR_BGR2RGB))
        self.index,self.box=i,self.rows.get(str(i),{}).get('box')
        if self.box is None and self.chosen is not None and self.tracks:
            t=self.tracks[self.chosen]
            # 스캔이 검출한 정확한 프레임이면 그 박스를 유지한다. 그 사이 프레임은 박스를 다시 클릭한다.
            self.box=next((tuple(h['box']) for h in t['hits'] if h['frame']==i),None)
        self.draw()

    def reset(self):
        self.zoom=1
        self.draw()

    def draw(self):
        if self.frame is None:return layout.empty(self)
        c=self.canvas
        W,H=c.winfo_width(),c.winfo_height()
        w,h=self.frame.size
        if self.zoom==1:self.cx,self.cy=w/2,h/2
        s=self.s=min(W/w,H/h)*self.zoom
        a,b=min(w,max(1,round(W/s))),min(h,max(1,round(H/s)))
        x=self.x=max(0,min(w-a,round(self.cx-a/2)))
        y=self.y=max(0,min(h-b,round(self.cy-b/2)))
        self.cx,self.cy=x+a/2,y+b/2  # 화면 밖으로 끌려 나가지 않도록 실제 중심으로 맞춘다
        self.dx,self.dy=(W-a*s)/2,(H-b*s)/2
        img=self.frame.crop((x,y,x+a,y+b)).resize((max(1,round(a*s)),max(1,round(b*s))),Image.Resampling.BILINEAR)
        self.photo=ImageTk.PhotoImage(img)
        c.delete('all')
        c.create_image(self.dx,self.dy,image=self.photo,anchor='nw')
        c.config(cursor='fleur' if self.zoom>1 else '')
        for k,(bx,by,bw,bh) in self.scan_boxes():
            l,t=self.dx+(bx-self.x)*s,self.dy+(by-self.y)*s
            color='#ffd166' if k!=self.chosen else '#45ffbd'
            c.create_rectangle(l,t,l+bw*s,t+bh*s,outline=color,width=1,dash=(4,3),tags='scan')
            c.create_text(l,t-3,text=f'{k+1}  {self.tracks[k]["label"]}',anchor='sw',fill=color,
                          font=('맑은 고딕',9,'bold'),tags='scan')
        a,b=self.segment
        if a is not None or b is not None:
            # 지정 구간을 화면 아래 얇은 막대로 표시 (흰 선은 현재 위치)
            n=max(1,int(self.slider['to']))
            lo,hi=(a if a is not None else b),(b if b is not None else a)
            c.create_rectangle(0,H-6,W,H,fill='#1d3346',width=0,tags='seg')
            c.create_rectangle(lo/n*W,H-6,max(lo/n*W+3,hi/n*W),H,fill='#ffd166',width=0,tags='seg')
            c.create_rectangle(self.index/n*W-1,H-9,self.index/n*W+1,H,fill='white',width=0,tags='seg')
        self.rect()
        self.time.config(text=f'#{self.index}   {self.index/self.fps:.3f}초    |    휠 확대 · 드래그 이동 · 번호판 클릭 선택 · Shift+드래그 직접 지정 · 우클릭 맞춤')

    def point(self,e):
        return tuple(max(0,min(limit,round(v))) for limit,v in zip(self.frame.size,
            (self.x+(e.x-self.dx)/self.s,self.y+(e.y-self.dy)/self.s)))

    def wheel(self,e):
        if self.frame is None:return
        self.cx,self.cy=self.point(e)
        self.zoom=max(1,min(12,self.zoom*(1.5 if e.delta>0 else 1/1.5)))
        self.draw()

    def press(self,e):
        if self.frame is not None:self.grab=(e.x,e.y,self.cx,self.cy,False)

    def pan(self,e):
        if self.frame is None or not getattr(self,'grab',None):return
        x,y,cx,cy,_=self.grab
        if abs(e.x-x)+abs(e.y-y)>4:self.grab=(x,y,cx,cy,True)
        if self.zoom>1 and self.grab[4]:
            self.cx,self.cy=cx-(e.x-x)/self.s,cy-(e.y-y)/self.s
            self.draw()

    def release(self,e):
        grab,self.grab=getattr(self,'grab',None),None
        if self.frame is None or not grab or grab[4]:return
        # 끌지 않은 클릭: 영상 속 스캔 박스를 선택한다.
        u,v=self.point(e)
        hits=[(k,b) for k,b in self.scan_boxes() if b[0]-4<=u<=b[0]+b[2]+4 and b[1]-4<=v<=b[1]+b[3]+4]
        if not hits:return
        k,b=min(hits,key=lambda h:h[1][2])
        exact=next((h['box'] for h in self.tracks[k]['hits'] if h['frame']==self.index),None)
        gray=cv.cvtColor(np.asarray(self.frame),cv.COLOR_RGB2GRAY)
        self.chosen=k
        self.box=tuple(exact or scan.refine(gray,b))
        self.scan_table.selection_set(str(k))
        self.scan_table.see(str(k))
        self.show_track(k)

    def press_box(self,e):
        if self.frame is not None:
            self.origin=self.point(e)
            self.grab=None

    def drag(self,e):
        if self.frame is None:return
        x,y=self.origin
        u,v=self.point(e)
        self.box=min(x,u),min(y,v),abs(x-u),abs(y-v)
        self.rect()

    def rect(self):
        self.canvas.delete('box')
        if self.box:
            x,y,w,h=self.box
            l,t=self.dx+(x-self.x)*self.s,self.dy+(y-self.y)*self.s
            self.canvas.create_rectangle(l,t,l+w*self.s,t+h*self.s,outline='#45ffbd',width=2,tags='box')
            if self.candidate and self.rows.get(str(self.index),{}).get('box')==self.box:
                c=self.canvas
                left=max(0,min(l,c.winfo_width()-165))
                top=max(0,min(t-42 if t>=42 else t+h*self.s+3,c.winfo_height()-40))
                c.create_rectangle(left,top,left+162,top+38,fill='#08262b',outline='#45ffbd',tags='box')
                c.create_text(left+9,top+19,text=self.candidate,anchor='w',
                              font=('맑은 고딕',15,'bold'),fill='#80ffca',tags=('box','candidate'))

    def start(self):
        if self.busy or self.frame is None:return
        if not self.box or self.box[2]<18 or self.box[3]<7:
            return messagebox.showinfo('개별 번호판 상세 식별','식별할 번호판을 먼저 고르세요.\n'
                                       '· 번호판 식별 목록이나 영상 속 박스 클릭\n· 번호판 더블클릭(자동 검출)\n'
                                       '· Shift+드래그로 직접 지정(가로 18, 세로 7픽셀 이상)')
        x,y,w,h=self.box
        # The exact pixels shown on screen, to verify the analysis reads the same frame.
        view=cv.cvtColor(np.asarray(self.frame)[y:y+h,x:x+w],cv.COLOR_RGB2GRAY)
        args=self.path,self.index,self.box,int(self.radius.get())
        source=self.source if len(self.channels)<2 else f'{self.source} · {self.channel.get().split("  ")[0]}'
        self.launch(partial(analyze,view=view,source=source),args)

    def launch(self,task,args):
        self.clear()
        self.busy=True
        self.progress.start(14)
        self.result.config(text='분석 중')
        for b in (self.open_btn,self.run):b.config(state='disabled')
        self.tabs.select(1)
        self.status.config(text='분석 준비 중…')
        def work():
            try:
                data,dest=task(*args,self.q.put)
                self.q.put('판독 근거 이미지 생성 중…')
                try:evidence_png.generate(data,dest)
                except OSError as exc:data['export_error']=str(exc)
                self.q.put((data,dest))
            except Exception as exc:self.q.put(exc)
        threading.Thread(target=work,daemon=True).start()

    def poll(self):
        while not self.q.empty():
            item=self.q.get()
            if isinstance(item,str):self.status.config(text=item)
            elif isinstance(item,tuple) and isinstance(item[0],str):self.scan_message(*item)
            else:
                self.busy=False
                self.update_progress()  # 번호판 식별이 아직 돌면 진행 표시 유지
                self.open_btn.config(state='normal')
                if self.frame is not None:self.run.config(state='normal')
                if isinstance(item,Exception):
                    self.result.config(text='분석 실패')
                    self.status.config(text='분석 실패')
                    messagebox.showerror('분석 오류',str(item))
                else:self.show(*item)
        self.root.after(80,self.poll)

    def show(self,data,dest,remember=True):
        self.dest=dest
        self.data=data
        self.export.config(state='normal')
        if data.get('export_error'):
            messagebox.showwarning('PNG 자동 저장 실패',data['export_error'],parent=self.root)
        self.study=data.get('comparison',data)
        self.folder.config(state='normal')
        views=self.study['views']
        self.view_keys=list(views)
        titles=[v['title']+'   ·   '+self.reading(v) for v in views.values()]
        self.view_keys.insert(0,'merged')
        titles.insert(0,'정렬 합성   ·   '+self.reading(data['merged']))
        self.view.config(state='readonly',values=titles)
        self.view.current(0)
        self.compare.config(state='normal')
        self.details.config(state='normal' if self.study['slots'] else 'disabled')
        self.candidate=data['candidate']
        self.result.config(text=self.candidate)
        self.rows={str(r['frame']):r for r in data['frames']}
        def rank(c):
            return '  '.join(f'{s} ({v}표)' for s,v in c.most_common(3)) or '판독 보류'
        full,tail=data['votes']
        self.summary.config(text=review_ui.agreement_note(data.get('agreement'))+f"기존 OCR   {data['ocr_candidate']}\n뒤 4자리   {rank(tail)}\n검사 {data['count']}장 · 중앙값 합성 {data['merged_count']}장\n"+review_ui.warning(self.study)+review_ui.assist_note(data.get('assist')))
        self.picture(self.merge,'merged')
        for key,r in self.rows.items():
            if 'reads' in r:
                partial=r['head']+'?'+(r['tail'] or '????') if r['head'] else '—'
                self.table.insert('','end',iid=key,values=(key,r['full'] or partial,r['tail'] or '—'))
        if remember:
            self.results[self.path]=(data,dest)  # 채널을 바꿨다 돌아오면 다시 보여 준다
            self.table.selection_set(str(data['start']))  # 선택하면 그 프레임으로 이동한다
            self.table.see(str(data['start']))
        else:
            self.rect()
        self.status.config(text=f'추적 {len(self.rows)}장  |  ? 미확인 글자 · … 앞자리 수 미확인  |  여러 장을 조합한 추정입니다. 원본과 대조하세요.')

    @staticmethod
    def reading(row):
        if row['full']:return row['full']
        if row['head'] or row['tail']:return (row['head'] or '…')+'?'+(row['tail'] or '????')
        return '판독 보류'

    def compare_window(self):
        win=tk.Toplevel(self.root)
        win.title('로컬 판독  |  한국 번호판 AI · PP-OCRv5 · PP-OCRv6')
        study,dest=self.study,self.dest
        head=ttk.Frame(win,padding=(12,8))
        head.pack(fill='x')
        ttk.Label(head,text='종합 후보   '+study['candidate'],style='Title.TLabel',foreground='#006b61').pack(side='left')
        if study['slots']:
            ttk.Button(head,text='자리별 근거',command=lambda:review_ui.evidence(self,study)).pack(side='right')
        ttk.Label(win,text=f"정렬 {study['used']}장   ·   "+review_ui.warning(study),
                  foreground='#92400e' if any(r.get('conflict') for r in study['slots']) else '#536879').pack()
        preview=ttk.Label(win)
        preview.pack()
        pane=ttk.Frame(win)
        pane.pack(padx=10,pady=8,fill='x')
        table=ttk.Treeview(pane,columns=('method','candidate','v5','v6'),show='headings',
                           height=min(len(study['views']),max(5,(win.winfo_screenheight()-515)//27)))
        for key,title,width in zip(table['columns'],['보정 방식','합성본 OCR','v5 원문 예시','v6 원문 예시'],[160,145,180,180]):
            table.heading(key,text=title)
            table.column(key,width=width,anchor='center')
        scroll=ttk.Scrollbar(pane,command=table.yview)
        scroll.pack(side='right',fill='y')
        table.config(yscrollcommand=scroll.set)
        table.pack(side='left')
        def raw(row,model):
            choices=[(p,s) for label,(s,p) in zip(row['variants'],row['reads'])
                     if label.startswith(model) and not label.endswith('/150')]
            return max(choices)[1] if choices else '—'
        for key,row in study['views'].items():
            table.insert('','end',iid=key,values=(row['title'],self.reading(row),raw(row,'v5'),raw(row,'v6')))
        def display(event):
            if not table.selection():return
            with Image.open(dest/(table.selection()[0]+'.png')) as img:
                preview.pic=ImageTk.PhotoImage(img)
                preview.config(image=preview.pic)
        table.bind('<<TreeviewSelect>>',display)
        table.selection_set('weighted')
        ttk.Label(win,text='표는 보정본별 OCR입니다. 종합 후보는 원본 프레임에서 한글과 앞뒤 숫자를 따로 읽어 조합합니다.',
                  style='Muted.TLabel').pack()
        actions=ttk.Frame(win,padding=8)
        actions.pack()
        ttk.Button(actions,text='결과 폴더 열기',command=lambda:os.startfile(dest)).pack(side='left',padx=5)
        ttk.Button(actions,text='판독 근거 PNG 저장',style='Primary.TButton',
                   command=lambda data=self.data:self.save_evidence(data,dest,win)).pack(side='left',padx=5)

    def picture(self,label,key):
        img=Image.open(self.dest/f'{key}.png').resize((320,80))
        label.pic=ImageTk.PhotoImage(img)
        label.config(image=label.pic)

    def pick(self,event):
        if not self.table.selection():return
        key=self.table.selection()[0]
        r=self.rows[key]
        self.seek(int(key))
        self.box=r['box']
        self.rect()
        self.picture(self.sample,key)
        raw=list(dict.fromkeys(s for s,p in r['reads'] if p>=.5))
        self.info.config(text=f'#{key} 개별 OCR   '+' / '.join(raw[:4]))

if __name__=='__main__':
    try:  # 작업 표시줄에 python 아이콘 대신 앱 아이콘이 보이도록 별도 앱으로 등록
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('redstar.LicensePlateRecognition')
    except (AttributeError,OSError):pass
    channels.prune()
    root=tk.Tk()
    app=App(root)
    try:
        root.mainloop()
    finally:
        if app.cap:app.cap.release()  # 임시 채널 파일을 지울 수 있게 먼저 닫는다
        channels.cleanup()


