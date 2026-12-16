from pathlib import Path
from collections import Counter
from datetime import datetime
import json, re, hashlib, sys
import cv2 as cv
import numpy as np
import korean
import local_ocr

def crop(img, box, margin=0):
    x,y,w,h=box
    return img[max(0,y-margin):y+h+margin,max(0,x-margin):x+w+margin].copy()

def match(img, prev, box, anchor):
    x,y,w,h=box
    m=h//3
    # Near the left or top edge the context margin is clipped, so track its real size.
    ml,mt=min(m,x),min(m,y)
    tpl=prev[y-mt:y+h+m,x-ml:x+w+m]
    d=max(24,h)
    left,top=max(0,x-m-d),max(0,y-m-d)
    area=img[top:y+h+m+d,left:x+w+m+d]
    best=None
    for scale in (1,.96,1.04):
        t=cv.resize(tpl,None,fx=scale,fy=scale)
        if any(a<b for a,b in zip(area.shape,t.shape)): continue
        _,score,_,(u,v)=cv.minMaxLoc(cv.matchTemplate(area,t,cv.TM_CCOEFF_NORMED))
        candidate=(left+u+round(ml*scale),top+v+round(mt*scale),round(w*scale),round(h*scale))
        if best is None or score>best[0]: best=score,candidate
    if not best or best[0]<.58: return
    X,Y,W,H=best[1]
    if W<18 or H<7 or X+W>img.shape[1] or Y+H>img.shape[0]: return
    ref=cv.resize(crop(img,best[1]),anchor.shape[::-1])
    if cv.matchTemplate(ref,anchor,cv.TM_CCOEFF_NORMED).item()<.32: return
    return best

def same_view(a,b):
    """True when two grayscale crops come from the same decoded frame."""
    return a.shape==b.shape and float(np.abs(a.astype(np.int16)-b).mean())<4

def track(path,start,box,n,progress,view=None):
    cap=cv.VideoCapture(str(path))
    def read():
        ok,img=cap.read()
        return cv.cvtColor(img,cv.COLOR_BGR2GRAY) if ok else None
    try:
        first=max(0,start-n)
        cap.set(1,first)
        before=[read() for _ in range(first,start)]
        seed=read()
        if seed is None: raise ValueError('기준 프레임 읽기 실패')
        anchor=crop(seed,box)
        # Some codecs seek inexactly. Never analyze a different frame than the one shown.
        if view is not None and not same_view(anchor,view):
            raise ValueError(f'#{start} 프레임 위치가 화면과 다릅니다. 이 영상은 프레임 이동이 부정확할 수 있습니다. '
                             'tools/check_seek.py로 확인하거나 다른 형식으로 변환하세요.')
        if anchor.std()<6: raise ValueError('대비가 낮습니다. 다른 프레임을 선택하세요.')
        rows=[(start,box,1.,anchor)]
        for step in (-1,1):
            prev,b=seed,box
            for k in range(1,(len(before) if step<0 else n)+1):
                img=before.pop() if step<0 else read()
                if img is None: break
                hit=match(img,prev,b,anchor)
                if not hit: break
                score,b=hit
                rows.append((start+step*k,b,score,crop(img,b)))
                prev=img
                progress(f'번호판 추적 중   {len(rows)}장')
        return sorted(rows)
    finally: cap.release()

def enhance(a):
    lo,hi=np.percentile(a,[3,97])
    z=np.clip((a.astype(float)-lo)*255/max(hi-lo,10),0,255).astype('uint8')
    return cv.addWeighted(z,1.8,cv.GaussianBlur(z,(0,0),2),-.8,0)

def straighten(a):
    def rotate(angle):
        return cv.warpAffine(a,cv.getRotationMatrix2D((160,40),angle,1),
                             (320,80),borderMode=cv.BORDER_REPLICATE)
    def score(z):
        profile=z[:,12:-12].mean(axis=1)
        return np.sum(np.diff(profile)**2)
    return max((rotate(i) for i in range(-6,7)),key=score)

def winner(counts,minimum=1):
    best=counts.most_common(2)
    if not best or best[0][1]<minimum:return ''
    if len(best)>1 and best[0][1]==best[1][1]:return ''
    return best[0][0]

def read_plate(a):
    b=straighten(a)[10:64,10:310]
    # Estimate uneven illumination on reflective plates.
    bg=cv.morphologyEx(b,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(27,27)))
    ink=255-cv.normalize(cv.subtract(bg,b),None,0,255,cv.NORM_MINMAX)
    reads,labels=[],[]
    fulls,tails,heads=Counter(),Counter(),Counter()
    def infer(model,name,img,right=False):
        raw,scores=local_ocr.read(img,model)
        if not scores:return
        p=round(sum(scores)/len(scores),5)
        reads.append((raw,p))
        labels.append(name)
        if p<.5:return
        s=re.sub(r'[\s.·]','',raw)
        if right:
            if re.fullmatch('[0-9]{4}',s):tails[s]+=1
            return
        clean=s.replace('-','')
        if re.fullmatch('[0-9]{2,3}[가-힣][0-9]{4}',clean):
            fulls[clean]+=1
        hit=re.fullmatch('([0-9]{2,3})[^0-9]([0-9]{4})',s)
        if hit:heads[hit[1]]+=1
        if re.search('[0-9]{4}$',s):tails[s[-4:]]+=1

    infer('v5','v5/raw',a)
    infer('v5','v5/sharp',enhance(a))
    for model in local_ocr.MODELS:
        for variant,img in [('level',b),('ink',ink)]:
            for offset in (0,150):
                z=cv.copyMakeBorder(img[:,offset:],6,6,8,8,cv.BORDER_CONSTANT,value=230)
                infer(model,f'{model}/{variant}/{offset}',z,offset>0)
    full=winner(fulls)
    tail=winner(tails)
    if full and tail and tail!=full[-4:]:full=''
    return dict(reads=reads,variants=labels,full=full,tail=tail or full[-4:],
                head=full[:-5] or winner(heads))

PLATE_FORMAT=re.compile('[0-9?]{2,3}[가-힣?][0-9?]{4}')

def assist(crops,candidate,model='plate',minimum=3,share=.8):
    """Fill only ? slots of candidate from the assist model. Never change a decided character.

    A frame read counts only when its length matches and every decided slot agrees with candidate.
    A slot is filled when at least `minimum` such reads name one character and it holds `share`
    of the reads that name any character there. Strong disagreement is reported, not applied."""
    if not local_ocr.available(model) or not PLATE_FORMAT.fullmatch(candidate):
        return candidate,None
    reads=[]
    for a in crops:
        b=straighten(cv.resize(a,(320,80),interpolation=cv.INTER_CUBIC))[10:64,10:310]
        raw,scores=local_ocr.read(cv.copyMakeBorder(b,6,6,8,8,cv.BORDER_CONSTANT,value=230),model)
        if not scores or sum(scores)/len(scores)<.5:continue
        s=''.join(c if p>=.55 else '?' for c,p in zip(raw,scores) if not re.match(r'[\s.·\-]',c))
        if PLATE_FORMAT.fullmatch(s) and len(s)==len(candidate):reads.append(s)
    agree=[s for s in reads if all(c=='?' or t in ('?',c) for c,t in zip(candidate,s))]
    info=dict(model=model,reads=len(reads),agree=len(agree),filled={},disagree={})
    for j,c in enumerate(candidate):
        counts=Counter(s[j] for s in (agree if c=='?' else reads) if s[j]!='?')
        if not counts:continue
        best,n=counts.most_common(1)[0]
        if n<minimum or n<share*sum(counts.values()):continue
        if c=='?':
            info['filled'][j]=best
            info.setdefault('support',{})[j]=[n,sum(counts.values())]
        elif best!=c:info['disagree'][j]=best
    out=''.join(info['filled'].get(j,c) for j,c in enumerate(candidate))
    return out,info

def agreement(study,candidate,assisted=None):
    """일치율: 자리마다 프레임별 판독(문자 검출 + 숫자 분리 판독) 중 최종 글자와 같은 비율.
    결론을 못 낸 ?는 0. 전체는 자리 평균. 정답 확률이 아니라 판독들이 얼마나 한목소리인지다."""
    slots=study.get('slots') or []
    if not slots or len(slots)!=len(candidate):return None
    support=(assisted or {}).get('support',{})
    rows=[]
    for j,(slot,final) in enumerate(zip(slots,candidate)):
        votes=Counter({c:len(v) for c,v in (slot.get('stats') or {}).items()})
        votes.update({c:len(v) for c,v in (slot.get('strip_votes') or {}).items()})
        if final=='?':agree,total=0,sum(votes.values())
        elif j in support or str(j) in support:agree,total=support.get(j,support.get(str(j)))  # 보조 모델이 채운 자리
        else:agree,total=votes[final],sum(votes.values())
        rows.append(dict(char=final,agree=agree,total=total,rate=round(agree/total,3) if total else 0.))
    return dict(rate=round(sum(r['rate'] for r in rows)/len(rows),3),slots=rows)

def consensus(rows):
    def positions(strings):
        result=''
        for column in zip(*strings):
            counts=Counter(column)
            result+=winner(counts,max(2,int(len(column)*.6+.999))) or '?'
        return result
    tails=[r['tail'] for r in rows if r.get('tail')]
    heads=[r['head'] for r in rows if r.get('head')]
    length=winner(Counter(map(len,heads)),2)
    prefix=positions([s for s in heads if len(s)==length])
    suffix=positions(tails) or '????'
    korean=positions([r['full'][-5] for r in rows if r.get('full')]) or '?'
    if not (prefix+korean+suffix).strip('?'):return '판독 보류'
    return (prefix+korean if prefix else '…'+korean)+suffix

def save(path,a):
    cv.imencode('.png',a)[1].tofile(str(path))

def new_folder(root=None):
    # 실행 파일(PyInstaller)로 돌 때는 내부 폴더가 아니라 exe 옆 results에 저장한다
    base=Path(sys.executable).parent if getattr(sys,'frozen',False) else Path(__file__).parent
    dest=Path(root or base/'results')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    dest.mkdir(parents=True)
    return dest

def analyze(path,start,box,n,progress=print,root=None,view=None,source=None):
    rows=track(path,start,box,n,progress,view)
    dest=new_folder(root)
    from version import __version__
    data=dict(version=__version__,source=str(source or path),start=start,box=box,radius=n,frames=[])
    images=[]
    for i,b,score,a in rows:
        save(dest/f'{i}.png',a)
        z=cv.resize(a,(320,80),interpolation=cv.INTER_CUBIC)
        images.append(z)
        quality=float(cv.Laplacian(z,cv.CV_32F).var()**.5*score)
        data['frames'].append(dict(frame=i,box=b,match=score,quality=quality))
    chosen=[max(group,key=lambda j:data['frames'][j]['quality']) for group in
            np.array_split(np.arange(len(rows)),min(18,len(rows)))]
    seed_index=next(j for j,r in enumerate(rows) if r[0]==start)
    if seed_index not in chosen: chosen.append(seed_index)
    ref_index=max(chosen,key=lambda j:data['frames'][j]['quality'])
    ref=images[ref_index]
    data['reference']=rows[ref_index][0]
    data['frames'][ref_index]['translation']=[0,0]
    aligned=[ref]
    votes=[Counter(),Counter()]
    for k,j in enumerate(chosen):
        progress(f'한국어 OCR   {k+1} / {len(chosen)}')
        a=images[j]
        row=data['frames'][j]
        row.update(read_plate(a))
        for c,key in zip(votes,['full','tail']):
            if row[key]: c[row[key]]+=1
        if a is ref: continue
        try:
            corr,M=cv.findTransformECC(ref,a,np.eye(2,3,dtype=np.float32),cv.MOTION_TRANSLATION,
                (cv.TERM_CRITERIA_COUNT|cv.TERM_CRITERIA_EPS,30,.001))
            if corr>.7 and abs(M[:,2]).max()<14:
                row['translation']=M[:,2].tolist()
                aligned.append(cv.warpAffine(a,M,(320,80),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,borderMode=cv.BORDER_REPLICATE))
        except cv.error: pass
    merged=np.median(aligned,axis=0).astype('uint8')
    save(dest/'merged.png',enhance(merged))
    data.update(candidate=consensus(data['frames']),merged_count=len(aligned),merged=read_plate(merged),votes=votes,count=len(chosen))
    data['ocr_candidate']=data['candidate']
    data['comparison']=composite_study([dest/f'{i}.png' for i,*_ in rows],dest,progress,data['candidate'])
    data['candidate']=data['comparison']['candidate']
    progress('보조 모델 확인')
    data['candidate'],data['assist']=assist([a for *_,a in rows],data['candidate'])
    data['agreement']=agreement(data['comparison'],data['candidate'],data['assist'])
    (dest/'report.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    return data,dest


def trim_plate(img):
    # Only trim when a large bright plate is surrounded by a darker body.
    mask=cv.threshold(img,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU)[1]
    mask=cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((4,5),np.uint8))
    mask=cv.morphologyEx(mask,cv.MORPH_CLOSE,np.ones((3,9),np.uint8))
    h,w=img.shape
    for c in sorted(cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],
                    key=cv.contourArea,reverse=True):
        x,y,b,d=cv.boundingRect(c)
        if .55*w<b<.96*w and .32*h<d<.89*h and 2.3<b/d<6.5 and cv.contourArea(c)>.55*b*d:
            return (max(0,x-2),max(0,y-2),b+4,d+4)
    return (0,0,w,h)

def composite_study(paths,dest,progress,base='판독 보류'):
    frames=[]
    seen=set()
    for path in paths:
        a=cv.imdecode(np.fromfile(path,np.uint8),cv.IMREAD_GRAYSCALE)
        if a is None:raise ValueError(f'읽을 수 없는 이미지 {path}')
        fingerprint=(a.shape,hashlib.sha256(a).digest())
        if fingerprint in seen:continue
        seen.add(fingerprint)
        box=trim_plate(a)
        z=cv.resize(crop(a,box),(640,160),interpolation=cv.INTER_LANCZOS4)
        small=cv.resize(z,(320,80),interpolation=cv.INTER_AREA)
        quality=float(abs(cv.Sobel(small[20:60,40:-40],cv.CV_32F,1,0)).mean())
        frames.append((small,z,dict(file=str(path),crop=box,quality=quality)))
    ref=max(frames,key=lambda f:f[2]['quality'])
    stack,weights=[],[]
    for a,z,meta in frames:
        if meta['quality']<ref[2]['quality']*.68:continue
        M=np.eye(2,3,dtype=np.float32)
        corr=1.
        if a is not ref[0]:
            try:
                corr,M=cv.findTransformECC(ref[0],a,M,cv.MOTION_EUCLIDEAN,
                     (cv.TERM_CRITERIA_COUNT|cv.TERM_CRITERIA_EPS,60,.0001))
            except cv.error:continue
        if not corr>.79 or abs(M[:,2]).max()>22 or abs(M[1,0])>.15:continue
        M[:,2]*=2
        meta.update(matrix=M.tolist(),correlation=corr)
        stack.append(cv.warpAffine(z,M,(640,160),flags=cv.INTER_CUBIC|cv.WARP_INVERSE_MAP,
                                   borderMode=cv.BORDER_REPLICATE))
        weights.append(corr**4*max(1,meta['quality']))
    median=np.median(stack,axis=0).astype('uint8')
    avg=np.average(stack,axis=0,weights=weights).astype('uint8')
    local=cv.createCLAHE(clipLimit=2.5,tileGridSize=(8,4)).apply(avg)
    def gamma(g):
        return cv.LUT(avg,((np.arange(256)/255)**g*255).astype('uint8'))
    variants={'median':('중앙값',median),'weighted':('선명도 가중 평균',avg),
        'local':('부분 대비 향상',local),'bright':('어둠 밝히기',gamma(.6)),
        'dark':('밝은 영역 낮추기',gamma(1.7)),'negative':('명암 반전',255-local),
        'sharp':('윤곽 강조',enhance(avg)),
        'binary':('적응형 이진화',cv.adaptiveThreshold(local,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv.THRESH_BINARY,41,6))}
    report=dict(reference=ref[2]['file'],inputs=[m for _,_,m in frames],used=len(stack),views={})
    selected=[m for m in report['inputs'] if 'matrix' in m]
    variants.update(korean.restore(stack,selected,progress))
    if base=='판독 보류':
        for i,(m,a) in enumerate(zip(selected,stack)):
            progress(f'정렬 이미지 OCR {i+1}/{len(stack)}')
            m['ocr']=read_plate(cv.resize(a,(320,80),interpolation=cv.INTER_AREA))
        base=consensus([m['ocr'] for m in selected])
    report['ocr_candidate']=base
    report['slots'],report['candidate']=korean.positions(selected,base)
    geometry=korean.text_geometry(selected,base)
    if geometry and len(report['slots'])==geometry['prefix']+5:
        report['geometry']=geometry
        progress('앞뒤 숫자 분리 판독 · 프레임별 교차 확인')
        korean.refine(report,selected,stack)
    for i,(key,(title,img)) in enumerate(variants.items()):
        progress(f'합성본 AI 비교   {i+1} / {len(variants)}')
        save(dest/f'{key}.png',img)
        result=read_plate(cv.resize(img,(320,80),interpolation=cv.INTER_AREA))
        report['views'][key]=dict(title=title,**result)
    (dest/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    return report


