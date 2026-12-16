import tkinter as tk
from tkinter import ttk

BG='#edf2f6'
INK='#16293b'
TEAL='#006b61'
FONT='맑은 고딕'
SCAN_HELP=('번호판 식별: 영상 전체에서 번호판을 찾고, 찾은 번호판마다 상세 분석까지 합니다.\n'
           '개별 번호판 상세 식별: 고른 번호판 하나를 앞뒤 프레임까지 추적해 정밀 판독합니다.')

def style(root):
    root.configure(bg=BG)
    s=ttk.Style(root)
    s.theme_use('clam')
    s.configure('.',font=(FONT,10),background=BG,foreground=INK)
    s.configure('TButton',padding=(11,7),background='white',bordercolor='#d2dde6',
                lightcolor='white',darkcolor='white',focuscolor='#d2dde6')
    s.map('TButton',background=[('active','#def3f0')],foreground=[('disabled','#8797a6')])
    s.configure('Primary.TButton',background=TEAL,foreground='white',font=(FONT,10,'bold'),
                bordercolor=TEAL,lightcolor=TEAL,darkcolor=TEAL,focuscolor=TEAL)
    s.map('Primary.TButton',background=[('disabled','#c4cfd8'),('active','#008777')])
    s.configure('Card.TFrame',background='white')
    s.configure('Card.TLabel',background='white')
    s.configure('Title.TLabel',font=(FONT,15,'bold'))
    s.configure('Muted.TLabel',foreground='#536879',font=(FONT,9))
    s.configure('Treeview',rowheight=27,fieldbackground='white',background='white',borderwidth=0)
    s.configure('Treeview.Heading',background='#e9f1f5',font=(FONT,9,'bold'),padding=5)
    s.map('Treeview',background=[('selected','#c9f2e9')],foreground=[('selected','#004c47')])
    s.configure('Horizontal.TProgressbar',background='#13a193',troughcolor=BG,borderwidth=0)

def layout(a):
    root=a.root
    style(root)
    root.geometry(f'{min(1330,root.winfo_screenwidth()-40)}x{min(850,root.winfo_screenheight()-90)}')
    root.minsize(960,620)
    top=ttk.Frame(root,padding=(16,12))
    top.pack(fill='x')
    ttk.Label(top,text='번호판 분석',style='Title.TLabel').pack(side='left')
    from version import __version__
    ttk.Label(top,text=f'v{__version__}',style='Muted.TLabel').pack(side='left',padx=(5,22),pady=(6,0))
    a.open_btn=ttk.Button(top,text='영상 열기',command=a.open)
    a.open_btn.pack(side='left')
    a.channel=ttk.Combobox(top,state='disabled',width=17,font=(FONT,9))
    a.channel.set('채널')
    a.channel.pack(side='left',padx=(7,0))
    a.channel.bind('<<ComboboxSelected>>',lambda e:a.switch_channel())
    a.scan_all=ttk.Button(top,text='번호판 식별',state='disabled',command=a.toggle_scan)
    a.scan_all.pack(side='left',padx=(7,0))
    a.run=ttk.Button(top,text='개별 번호판 상세 식별',state='disabled',command=a.start,style='Primary.TButton')
    a.run.pack(side='left',padx=(4,0))
    a.export=ttk.Button(top,text='판독 근거 PNG 저장',style='Primary.TButton',
                        state='disabled',command=a.save_evidence)
    a.export.pack(side='right')
    import about
    ttk.Button(top,text='ⓘ 정보 · 출처',command=lambda:about.show(root)).pack(side='right',padx=(0,7))
    a.status=ttk.Label(root,text='영상을 여세요.',padding=(16,8),style='Muted.TLabel')
    a.status.pack(side='bottom',fill='x')
    a.progress=ttk.Progressbar(root,mode='indeterminate',length=1)
    a.progress.pack(side='bottom',fill='x',ipady=0)
    side=ttk.Frame(root,style='Card.TFrame',padding=(14,10),width=378)
    side.pack(side='right',fill='y',padx=(0,14),pady=(0,6))
    side.pack_propagate(False)
    a.tabs=ttk.Notebook(side)
    a.tabs.pack(fill='both',expand=True)
    found=ttk.Frame(a.tabs,style='Card.TFrame',padding=(0,8))
    a.tabs.add(found,text='  스캔 목록  ')
    a.scan_info=ttk.Label(found,text=SCAN_HELP,style='Card.TLabel',
                          wraplength=345,font=(FONT,9))
    a.scan_info.pack(anchor='w',pady=(0,6))
    ttk.Label(found,text='목록이나 영상 속 박스를 클릭해 고른 뒤 개별 번호판 상세 식별을 누르세요. 목록을 더블클릭해도 됩니다.',
              style='Muted.TLabel',wraplength=345).pack(side='bottom',anchor='w')
    bar=ttk.Scrollbar(found)
    bar.pack(side='right',fill='y')
    a.scan_table=ttk.Treeview(found,columns=('time','label','rate','state'),show='headings',selectmode='browse',yscrollcommand=bar.set)
    bar.config(command=a.scan_table.yview)
    for key,name,w in zip(a.scan_table['columns'],['시간','판독','일치율','상세 분석'],[82,112,55,66]):
        a.scan_table.heading(key,text=name)
        a.scan_table.column(key,width=w,anchor='center')
    a.scan_table.pack(fill='both',expand=True)
    a.scan_table.bind('<<TreeviewSelect>>',lambda e:a.choose_scan())
    a.scan_table.bind('<Double-Button-1>',lambda e:a.open_track())
    a.scan_table.tag_configure('prelim',foreground='#8797a6')
    side=ttk.Frame(a.tabs,style='Card.TFrame',padding=(0,8))
    a.tabs.add(side,text='  분석 결과  ')
    a.result=ttk.Label(side,text='판독 대기',style='Card.TLabel',font=(FONT,19,'bold'),foreground=TEAL)
    a.result.pack(anchor='w')
    a.summary=ttk.Label(side,text='분석 후 번호 후보와 근거가 표시됩니다.',style='Card.TLabel',wraplength=345,font=(FONT,9))
    a.summary.pack(anchor='w',pady=(3,8))
    row=ttk.Frame(side,style='Card.TFrame')
    row.pack(fill='x')
    a.details=ttk.Button(row,text='자리별 AI 근거',state='disabled',command=a.evidence)
    a.details.pack(side='left',expand=True,fill='x')
    a.compare=ttk.Button(row,text='로컬 판독 · 합성 비교',state='disabled',command=a.compare_window)
    a.compare.pack(side='right',expand=True,fill='x',padx=(6,0))
    a.view=ttk.Combobox(side,state='disabled',font=(FONT,9))
    a.view.set('합성 이미지')
    a.view.pack(fill='x',pady=(10,4))
    a.view.bind('<<ComboboxSelected>>',lambda e:a.picture(a.merge,a.view_keys[a.view.current()]))
    a.merge=ttk.Label(side,style='Card.TLabel')
    a.merge.pack()
    a.info=ttk.Label(side,text='프레임을 선택하면 원본을 확대합니다.',style='Card.TLabel',font=(FONT,9),wraplength=345)
    a.info.pack(anchor='w',pady=(8,3))
    a.sample=ttk.Label(side,style='Card.TLabel')
    a.sample.pack(pady=(0,6))
    a.folder=ttk.Button(side,text='결과 폴더 열기',command=a.open_results,state='disabled')
    a.folder.pack(side='bottom',fill='x',pady=(6,0))
    scroll=ttk.Scrollbar(side)
    scroll.pack(side='right',fill='y')
    a.table=ttk.Treeview(side,columns=('frame','full','tail'),show='headings',selectmode='browse',yscrollcommand=scroll.set)
    scroll.config(command=a.table.yview)
    for key,name,w in zip(a.table['columns'],['프레임','개별 판독','뒤 4자리'],[76,145,90]):
        a.table.heading(key,text=name)
        a.table.column(key,width=w,anchor='center')
    a.table.pack(fill='both',expand=True)
    a.table.bind('<<TreeviewSelect>>',a.pick)
    left=ttk.Frame(root)
    left.pack(fill='both',expand=True,padx=14,pady=(0,6))
    seg=ttk.Frame(left,padding=(9,0,9,9),style='Card.TFrame')
    seg.pack(side='bottom',fill='x')
    ttk.Label(seg,text='구간',style='Card.TLabel',font=(FONT,9,'bold')).pack(side='left',padx=(2,6))
    a.seg_buttons=[ttk.Button(seg,text='[ 시작 지정',command=lambda:a.mark_segment(0)),
                   ttk.Button(seg,text='끝 지정 ]',command=lambda:a.mark_segment(1))]
    for b in a.seg_buttons:b.pack(side='left',padx=2)
    a.seg_label=ttk.Label(seg,text='지정 안 됨',style='Card.TLabel',font=(FONT,9),foreground='#536879')
    a.seg_label.pack(side='left',padx=8)
    a.seg_save=ttk.Button(seg,text='구간 영상 저장',state='disabled',command=a.save_segment)
    a.seg_save.pack(side='right')
    a.seg_clear=ttk.Button(seg,text='해제',width=5,state='disabled',command=a.clear_segment)
    a.seg_clear.pack(side='right',padx=4)
    a.seg_buttons+= [a.seg_save,a.seg_clear]
    controls=ttk.Frame(left,padding=(9,9),style='Card.TFrame')
    controls.pack(side='bottom',fill='x')
    ttk.Label(controls,text='프레임',style='Card.TLabel').pack(side='right')
    a.radius=ttk.Combobox(controls,values=[10,30,45,60],width=3,state='readonly')
    a.radius.set(30)
    a.radius.pack(side='right',padx=6)
    ttk.Label(controls,text='상세 식별 범위  앞뒤 각',style='Card.TLabel').pack(side='right')
    for name,n in [('−1초',-1),('◀',-2),('▶',2),('+1초',1)]:
        ttk.Button(controls,text=name,width=4,command=lambda n=n:a.move(n*a.fps if abs(n)==1 else n//2)).pack(side='left',padx=2)
    ttk.Button(controls,text='맞춤',width=4,command=a.reset).pack(side='left',padx=2)
    a.slider=tk.Scale(left,orient='horizontal',showvalue=False,command=a.seek,highlightthickness=0,
                      bg='white',troughcolor='#cedce4',activebackground=TEAL,sliderlength=22,bd=0)
    a.slider.pack(side='bottom',fill='x')
    a.time=ttk.Label(left,anchor='center',text='휠 확대   ·   드래그 이동   ·   번호판 클릭 선택   ·   Shift+드래그 직접 지정',padding=7,style='Card.TLabel',font=(FONT,9))
    a.time.pack(side='bottom',fill='x')
    a.canvas=tk.Canvas(left,bg='#101c2a',highlightthickness=0)
    a.canvas.pack(fill='both',expand=True)

def empty(a):
    c=a.canvas
    c.delete('all')
    x,y=c.winfo_width()//2,c.winfo_height()//2
    for i,j in [(-1,-1),(1,-1),(-1,1),(1,1)]:
        u,v=x+i*57,y-56+j*26
        c.create_line(u-i*14,v,u,v,u,v-j*12,width=3,fill='#55d6be')
    c.create_text(x,y-56,text='123가 4567',font=(FONT,13,'bold'),fill='#e4faf8')
    c.create_text(x,y+8,text='분석할 영상을 열어 주세요',font=(FONT,15,'bold'),fill='white')
    c.create_text(x,y+42,text='영상을 연 뒤 번호판 식별 또는 개별 번호판 상세 식별로 번호판을 찾습니다.',font=(FONT,10),fill='#b2c9db')
    if not hasattr(a,'welcome'):
        a.welcome=ttk.Button(c,text='영상 열기',style='Primary.TButton',command=a.open)
    c.create_window(x,y+94,window=a.welcome)
