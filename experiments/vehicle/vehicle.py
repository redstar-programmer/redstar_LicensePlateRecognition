"""Offline vehicle detection and visual comparison. All inputs are local."""
from pathlib import Path
from functools import lru_cache
import cv2 as cv
import numpy as np
import onnxruntime as ort

PROJECT=Path(__file__).resolve().parents[2]
ROOT=PROJECT/'models'/'vehicles'

@lru_cache(None)
def net(name):
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    return ort.InferenceSession(str(ROOT/(name+'.onnx')),opts,providers=['CPUExecutionProvider'])

def detect(frame):
    h,w=frame.shape[:2]
    scale=640/max(h,w)
    width,height=round(w*scale),round(h*scale)
    x,y=(640-width)//2,(640-height)//2
    square=np.full((640,640,3),114,np.uint8)
    square[y:y+height,x:x+width]=cv.resize(frame,(width,height))
    blob=cv.dnn.blobFromImage(square,1/255,swapRB=True)
    result=net('detector').run(None,{'images':blob})[0][0]
    hits=[]
    for a,b,c,d,p,k in result:
        if p<.25 or int(k) not in (2,3,5,7):continue
        left,top=max(0,round((a-x)/scale)),max(0,round((b-y)/scale))
        right,bottom=min(w,round((c-x)/scale)),min(h,round((d-y)/scale))
        if right-left>=42 and bottom-top>=32:
            hits.append(([left,top,right-left,bottom-top],float(p),int(k)))
    return hits

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)

def encode(img):
    rgb=cv.resize(img,(224,224),interpolation=cv.INTER_AREA)[:,:,::-1]
    pixels=(rgb/127.5-1).transpose(2,0,1)[None].astype('float32')
    return unit(net('sigvision').run(['pooler_output'],{'pixel_values':pixels})[0][0])

def center(box):
    x,y,w,h=box
    return np.array([x+.5*w,y+.5*h])


def overlap(a,b):
    x,y,w,h=a
    u,v,s,t=b
    area=max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v))
    return area/max(1,w*h+s*t-area)


def contains(box,plate):
    x,y,w,h=box
    cx,cy=center(plate)
    return (x<=cx<x+w and y<=cy<y+h and 1.45*plate[2]<w<22*plate[2]
            and 2*plate[3]<h<40*plate[3])


def initial(hits,plate):
    allowed=[r for r in hits if contains(r[0],plate)]
    if not allowed:return None
    def score(hit):
        box,prob,_=hit
        off=(center(plate)-center(box))/box[2:]
        return prob-.6*np.linalg.norm(off-[0,.12])
    ranked=sorted(allowed,key=score,reverse=True)
    if len(ranked)>1 and score(ranked[0])-score(ranked[1])<.09:
        return None
    return ranked[0]


def follow(history,frame,hits,plate):
    last,prev=history[-1]
    box,_,kind=prev
    expected=list(box)
    if len(history)>1:
        old,earlier=history[-2]
        velocity=(center(box)-center(earlier[0]))/(last-old)
        expected[:2]=(np.array(box[:2])+velocity*(frame-last)).tolist()
    ranked=[]
    for hit in hits:
        b,p,k=hit
        if k!=kind or (plate is not None and not contains(b,plate)):continue
        ratio=np.array(b[2:])/box[2:]
        if min(ratio)<.56 or max(ratio)>1.8:continue
        iou=overlap(expected,b)
        if iou<.23 or overlap(box,b)<.1:continue
        ranked.append((iou+.25*overlap(box,b)+.1*p,hit))
    ranked.sort(reverse=True)
    if not ranked or (len(ranked)>1 and ranked[0][0]-ranked[1][0]<.12):return None
    return ranked[0][1]


def track(path,start,plate,plate_rows,progress):
    cap=cv.VideoCapture(str(path))
    try:
        fps=cap.get(cv.CAP_PROP_FPS) or 30
        step=max(1,min(5,round(fps/8)))
        radius=16*step
        first=start-min(start//step*step,radius)
        plates={i:b for i,b,*_ in plate_rows}
        cap.set(1,start)
        ok,frame=cap.read()
        if not ok:return {},fps
        seed=initial(detect(frame),plate)
        if not seed:
            # Smaller cars may be missed when the complete frame is downscaled.
            cx,cy=center(plate)
            extent=max(200,round(plate[2]*5))
            l,t=max(0,int(cx-extent)),max(0,int(cy-extent))
            region=frame[t:int(cy+extent),l:int(cx+extent)]
            candidates=detect(region)
            for b,_,_ in candidates:
                b[0]+=l
                b[1]+=t
            seed=initial(candidates,plate)
        if not seed:return {},fps
        samples={}
        cap.set(1,first)
        for i in range(first,start+radius+1):
            if not cap.grab():break
            if (i-start)%step:continue
            ok,img=cap.retrieve()
            if not ok:break
            progress(f'차량 외형 추적  ·  #{i}')
            hits=[seed] if i==start else detect(img)
            views=[]
            for hit in hits:
                (x,y,w,h),p,k=hit
                if i!=start and k!=seed[2]:continue
                # Preserve a little context on oblique views without stretching a long sedan.
                px=int(w*.04)
                py=max(0,round((w*.6-h)/2))
                patch=img[max(0,y-py):y+h+py,max(0,x-px):x+w+px]
                h,w=patch.shape[:2]
                if w>900:patch=cv.resize(patch,(900,round(900*h/w)),interpolation=cv.INTER_AREA)
                views.append((hit,patch.copy()))
            samples[i]=views
        if start not in samples:return {},fps
        result={start:samples[start][0]}
        for sign in (1,-1):
            history=[(start,seed)]
            missed=0
            for i in range(start+step*sign,start+(radius+1)*sign,step*sign):
                if i not in samples:break
                hits=[r[0] for r in samples[i]]
                match=follow(history,i,hits,plates.get(i))
                if not match:
                    missed+=1
                    if missed>=2:break
                    continue
                missed=0
                result[i]=samples[i][hits.index(match)]
                history.append((i,match))
        return result,fps
    finally:
        cap.release()

SHAPES={'sedan':'세단','SUV':'SUV','hatchback':'해치백','coupe':'쿠페','minivan':'승합차',
        'pickup truck':'픽업','cargo truck':'화물차','bus':'버스','motorcycle':'이륜차'}
COLORS={'white':'흰색','black':'검정','silver':'은색','gray':'회색','blue':'파랑','red':'빨강',
        'brown':'갈색','green':'녹색','yellow':'노랑','orange':'주황'}

@lru_cache(None)
def catalog():
    rows=[]
    for line in (ROOT/'catalog.txt').read_text(encoding='utf-8-sig').splitlines():
        if not line.strip() or line.startswith('#'):continue
        body,title,prompt,series=line.split('|')
        for spec in series.split() or [':']:
            code,years=spec.split(':')
            rows.append(dict(body=body,name=title,prompt=prompt,code=code,
                             years=years.replace('-','–')+('년 출시' if years and '-' not in years else '')))
    return rows

@lru_cache(None)
def features():
    with np.load(ROOT/'features.npz',allow_pickle=False) as data:
        if (list(data['names'])!=[r['prompt'] for r in catalog()] or
                list(data['codes'])!=[r['code'] for r in catalog()]):
            raise ValueError('차량 사전과 특징 파일 불일치')
        return data['shapes'],data['colors'],unit(.50*data['base']+.30*data['keyed']+.20*data['dated'])


def attribute(values,labels):
    # Vote by frame, never by number of augmentations.
    keys=list(labels)
    first=values.argmax(1)
    count=np.bincount(first,minlength=len(keys))
    best=int(count.argmax())
    return keys[best] if count[best]>.5*len(values) else '', int(count[best])


def rank(vectors,kind):
    shapes,colors,models=features()
    shape,shape_votes=attribute(vectors@shapes.T,SHAPES)
    color,color_votes=attribute(vectors@colors.T,COLORS)
    if kind in (3,5):
        shape={3:'motorcycle',5:'bus'}[kind]
        shape_votes=len(vectors)
    if kind==7 and shape not in ('pickup truck','cargo truck'):
        shape='cargo truck'
        shape_votes=len(vectors)
    body_key={'sedan':'sedan','SUV':'suv','hatchback':'hatch','coupe':'coupe',
              'minivan':'van','pickup truck':'pickup','cargo truck':'truck'}.get(shape)
    info=dict(body=SHAPES.get(shape,'차형 보류'),color=COLORS.get(color,'색상 보류'),
              body_votes=shape_votes,color_votes=color_votes,candidates=[],count=len(vectors))
    if not body_key or len(vectors)<3:
        return info, []
    scores=vectors@models.T
    # Compare distinct families. Near-identical generations are grouped for voting.
    groups={}
    for i,r in enumerate(catalog()):
        if r['body']==body_key:
            groups.setdefault(r['name'],[]).append(i)
    if len(groups)<3:
        return info,[]
    names=list(groups)
    frame_scores=np.stack([scores[:,ids].max(1) for ids in groups.values()],axis=1)
    top=frame_scores.argmax(1)
    avg=frame_scores.mean(0)
    order=avg.argsort()[::-1]
    for index in order[:3]:
        name=names[index]
        ids=groups[name]
        mean=scores[:,ids].mean(0)
        sorted_ids=np.argsort(mean)[::-1]
        best=catalog()[ids[sorted_ids[0]]]
        # Text comparisons do not identify an exact year or trim.
        uncertain=len(ids)>1 and mean[sorted_ids[0]]-mean[sorted_ids[1]]<.002
        generations=[dict(code=catalog()[ids[j]]['code'],years=catalog()[ids[j]]['years'])
                     for j in sorted_ids if catalog()[ids[j]]['code']]
        info['candidates'].append(dict(name=name,votes=int(np.sum(top==index)),generations=generations,
            code=best['code'],years=best['years'],ambiguous=bool(uncertain)))
    info['weak']=(info['candidates'][0]['votes']<=len(top)*.5 or float(avg[order[0]]-avg[order[1]])<.003)
    return info,[names[i] for i in top]


def describe(info):
    if not info.get('frames'):return info.get('reason','차량 판독 보류')
    state='모델 보류'
    if info['candidates']:
        state='후보 경합' if info['weak'] else info['candidates'][0]['name']+' 후보'
    return f"{info['color']} · {info['body']} · {state}"


def series(candidate):
    if not candidate['code']:return '코드 미등록'
    if candidate['ambiguous']:return '세대 경합 · '+ ' / '.join(r['code'] for r in candidate['generations'])
    return candidate['code']+'   '+candidate['years']


def inspect(path,start,plate,plate_rows,dest,progress):
    progress('번호판과 차량 위치 대조 중')
    hits,fps=track(path,start,plate,plate_rows,progress)
    if not hits:
        return dict(reason='번호판과 차량 연결 보류',frames=[],candidates=[])
    valid=sorted(i for i,((box,_,_),_) in hits.items() if min(box[:2])>2 or i==start)
    if len(valid)>12:
        # Uniform time coverage, including the actual selected plate frame.
        valid=sorted(set([start]+[valid[int(j)] for j in np.linspace(0,len(valid)-1,11)]))
    frames=[]
    vectors=[]
    for i in valid:
        (box,prob,kind),img=hits[i]
        progress(f'차량 외형 비교   {len(frames)+1} / {len(valid)}')
        original=f'vehicle_{i}.jpg'
        cv.imencode('.jpg',img,[cv.IMWRITE_JPEG_QUALITY,95])[1].tofile(str(dest/original))
        frames.append(dict(frame=i,seconds=round(i/fps,3),box=box,score=round(prob,3),image=original))
        if np.mean(img)<95:
            img=cv.LUT(img,np.uint8(255*(np.arange(256)/255)**.8))
        vectors.append(encode(img))
    info,picks=rank(np.vstack(vectors),hits[start][0][2])
    for row,pick in zip(frames,picks):row['pick']=pick
    examples=[start,min(valid),max(valid)]
    info.update(frames=frames,tracked=len(hits),samples=list(dict.fromkeys(examples)))
    return info
