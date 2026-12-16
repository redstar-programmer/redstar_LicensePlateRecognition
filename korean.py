"""Local Korean plate and glyph inference. See models/LICENSE."""
from functools import cache
from pathlib import Path
import numpy as np
import cv2 as cv
import onnxruntime as ort
ort.disable_telemetry_events()  # 오프라인 전용: ONNX Runtime 텔레메트리(Windows ETW 이벤트)를 끈다. 세션 생성 전에 호출

LABELS='1234567890가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주아바사자배허하호'
@cache
def session(plate):
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    model='yolov8n_plate_detect' if plate else 'yolov8m_number_detect'
    return ort.InferenceSession(str(Path(__file__).parent/'models'/(model+'.onnx')),
        opts,providers=['CPUExecutionProvider'])

def detect(img,plate=False,stretch=False):
    net=session(plate)
    inp=net.get_inputs()[0]
    n=inp.shape[-1]
    h,w=img.shape[:2]
    scale=n/max(h,w)
    W,H=(n,n) if stretch else (round(w*scale),round(h*scale))
    x,y=(n-W)//2,(n-H)//2
    buf=np.full((n,n),114,np.uint8)
    buf[y:y+H,x:x+W]=cv.resize(img,(W,H))
    raw=net.run(None,{inp.name:cv.dnn.blobFromImage(cv.cvtColor(buf,cv.COLOR_GRAY2BGR),1/255)})[0][0].T
    scores=raw[:,4:].max(1)
    boxes=raw[:,:4].copy()
    boxes[:,:2]-=boxes[:,2:]/2
    boxes-=[x,y,0,0]
    boxes*=[w/W,h/H,w/W,h/H]
    hits=[]
    for i in cv.dnn.NMSBoxes(boxes.tolist(),scores.tolist(),.15,.38):
        a,b,c,d=boxes[i]
        k=int(raw[i,4:].argmax())
        if k>=len(LABELS) or not (0<a+c/2<w and 0<b+d/2<h):continue
        hits.append(dict(char='plate' if plate else LABELS[k],score=round(float(scores[i]),4),
                         box=[float(round(float(v),2)) for v in boxes[i]]))
    return sorted(hits,key=lambda r:r['box'][0])

def glyphs(a):
    h,w=a.shape
    m=max(2,int(w*.055))
    hits=detect(cv.copyMakeBorder(a,m,m,m,m,cv.BORDER_CONSTANT,value=100))
    for r in hits:
        r['box'][0]-=m
        r['box'][1]-=m
    return [r for r in hits if .25*h<r['box'][3]<1.2*h and .02*w<r['box'][2]<.23*w]

def center(r):
    x,y,w,h=r['box']
    return x+w/2

def quad(hits):
    # Infer a text-band quadrilateral from the upper and lower digit edges.
    boxes=[r['box'] for r in hits if r['score']>=.32 and r['char'].isdigit()]
    if len(boxes)<4:return None
    x,y,w,h=np.array(boxes).T
    u=x+w/2
    if np.ptp(u)<300:return None
    edges=[]
    for v in (y,y+h):
        line=np.polyfit(u,v,1)
        if np.median(abs(np.polyval(line,u)-v))>10:return None
        edges.append(np.polyval(line,[0,639]))
    top,bottom=edges
    height=bottom-top
    if min(height)<55 or max(height)>165 or max(height)/min(height)>1.45:return None
    top-=height*.18
    bottom+=height*.18
    if min(top)<-40 or max(bottom)>200:return None
    return np.float32([[0,top[0]],[639,top[1]],[639,bottom[1]],[0,bottom[0]]])

def gap_center(glyphs):
    """Hangul center from the widest gap between digits, for frames where it was not detected."""
    xs=sorted(center(r) for r in glyphs if r['char'].isdigit() and r['score']>=.3)
    if len(xs)<5:return None
    gaps=np.diff(xs)
    k=int(gaps.argmax())
    pitch=float(np.median(np.delete(gaps,k)))
    # Two or three digits on the left, at most four on the right.
    if not (2<=k+1<=3 and len(xs)-k-1<=4 and 1.6*pitch<gaps[k]<3*pitch and pitch>25):return None
    mid=(xs[k]+xs[k+1])/2
    return mid if 150<mid<340 else None

def gap_anchors(items):
    return [c for c in (gap_center(m['glyphs']) for m in items) if c is not None]

def positions(items,base):
    # Anchor the single Hangul slot using repeated observations.
    anchors=[center(r) for m in items for r in m['glyphs']
             if not r['char'].isdigit() and r['score']>=.35 and 155<center(r)<330]
    if not anchors:
        found=gap_anchors(items)
        if len(found)>=2:anchors=found
    known=len(base) in (7,8) and not base.startswith('…')
    if not anchors and not known:return [],base
    anchor=float(np.median(anchors)) if anchors else (260 if len(base)==8 else 220)
    n=len(base)-5 if known else (3 if anchor>244 else 2)
    pitch=(610-anchor)/4.4
    slots=[[] for _ in range(n+5)]
    for m in items:
        selected={}
        for r in m['glyphs']:
            if r['score']<.3:continue
            offset=(center(r)-anchor)/(pitch if center(r)>=anchor else pitch*.94)
            j=n+round(offset)
            if not 0<=j<len(slots) or abs(offset-round(offset))>.47:continue
            if (j==n)==r['char'].isdigit():continue
            if j not in selected or selected[j]['score']<r['score']:selected[j]=r
        for j,r in selected.items():
            slots[j].append(dict(file=m['file'],**r))
    out=[]
    for i,slot in enumerate(slots):
        original=base[i] if known else (base[i-len(slots)] if base.startswith('…') and i>=n else '?')
        stats={}
        for r in slot:
            stats.setdefault(r['char'],[]).append(r['score'])
        ranked=sorted(stats,key=lambda c:sum(stats[c]),reverse=True)
        best=ranked[0] if ranked else ''
        support=len(stats.get(best,[]))
        strong=bool(best and support>=2 and support>=.6*len(slot)
                    and np.mean(stats[best])>=.5 and sum(stats[best])>.6*sum(map(sum,stats.values())))
        choice=original
        if strong:choice=best if original in ('?',best) else '?'
        out.append(dict(index=i+1,ocr=original,choice=choice,stats=stats,evidence=slot))
    candidate=''.join(r['choice'] for r in out)
    return out,candidate if candidate.strip('?') else base

def region_fusion(stack):
    # Soft local selection avoids hard seams between adjacent glyphs.
    scores=[]
    for a in stack:
        gx=cv.Sobel(a,cv.CV_32F,1,0)
        gy=cv.Sobel(a,cv.CV_32F,0,1)
        energy=cv.boxFilter(cv.magnitude(gx,gy),-1,(39,33))
        clipped=cv.boxFilter(((a>249)|(a<5)).astype('float32'),-1,(39,33))
        scores.append(cv.GaussianBlur((energy+1)**4*(1-.95*clipped), (0,0),7))
    weights=np.stack(scores)
    weights/=weights.sum(0)
    return np.uint8(np.sum(weights*np.stack(stack),axis=0).clip(0,255))

def reconstruct(initial,observations):
    # Iterative back-projection onto original native pixel grids.
    state=initial.astype('float32')
    for _ in range(5):
        update=np.zeros_like(state)
        count=np.zeros_like(state)
        for raw,H in observations:
            h,w=raw.shape
            sigma=max(.65,min(4.,.42*640/w))
            low=cv.warpPerspective(cv.GaussianBlur(state,(0,0),sigma),H,(w,h),
                                   flags=cv.WARP_INVERSE_MAP|cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
            residual=np.clip(raw.astype('float32')-low,-22,22)
            valid=((raw>4)&(raw<251)).astype('float32')
            update+=cv.warpPerspective(residual*valid,H,(640,160))
            count+=cv.warpPerspective(valid,H,(640,160))
        state=np.clip(state+.45*update/np.maximum(count,1),0,255)
    return state.astype('uint8')

def restore(stack,items,progress):
    projected=[]
    observations=[]
    target=np.float32([[0,0],[639,0],[639,159],[0,159]])
    for i,(a,m) in enumerate(zip(stack,items)):
        progress(f'한국 번호판 문자 검출 및 원근 보정  {i+1}/{len(stack)}')
        m['glyphs']=glyphs(a)
        corners=quad(m['glyphs'])
        raw=cv.imdecode(np.fromfile(m['file'],np.uint8),0)
        x,y,w,h=m['crop']
        raw=raw[y:y+h,x:x+w]
        sx,sy=640/raw.shape[1],160/raw.shape[0]
        scale=np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1]])
        H=np.linalg.inv(np.vstack([m['matrix'],[0,0,1]]))@scale
        observations.append((raw,H))
        if corners is not None:
            m['text_corners']=corners.tolist()
            projected.append(cv.warpPerspective(a,cv.getPerspectiveTransform(corners,target),
                                                (640,160),borderMode=cv.BORDER_REPLICATE))
    views={}
    if len(stack)>1:
        fused=region_fusion(stack)
        views['regions']=('영역별 선명도 합성',fused)
    if projected:
        views['perspective']=(f'문자 원근 보정 {len(projected)}장',region_fusion(projected))
    if len(stack)>1:
        progress('원본 화소 역투영 복원')
        views['sr']=('다중 프레임 역투영',reconstruct(fused,observations))
    return views

def text_geometry(items, base):
    """Estimate group boundaries in the shared 640 by 160 alignment space."""
    anchors = []
    digits = []
    for i, item in enumerate(items):
        hits = [hit for hit in item['glyphs'] if hit['score'] >= .3]
        hangul = [r for r in hits if not r['char'].isdigit() and 150 < center(r) < 340]
        if hangul:
            anchors.append(center(max(hangul, key=lambda r: r['score'])))
        for r in hits:
            if r['char'].isdigit():
                x, y, w, h = r['box']
                digits.append((center(r), y + h * .5, h, i))
    if len(anchors) < 2:
        # Blurred or covered Hangul: fall back to the digit gap so the split read still runs.
        anchors = anchors + gap_anchors(items)
    if len(anchors) < 2 or len(digits) < 6:
        return None
    mid = float(np.median(anchors))
    x, y, heights, frames = np.array(digits).T
    if np.ptp(x) < 290 or np.ptp(frames) == 0:
        return None
    slopes = [(y[j]-y[i])/(x[j]-x[i]) for i in range(len(x)) for j in range(i)
              if abs(x[i]-x[j]) > 200]
    slope = float(np.median(slopes))
    h = float(np.median(heights))
    intercept = float(np.median(y - slope*x))
    if abs(slope) > .23 or not 47 < h < 160:
        return None

    # Estimate digit spacing independently on either side of the Hangul character.
    def pitch(direction, default):
        distance = (x - mid) * direction
        steps = np.rint(distance/default - .2)
        valid = (steps >= 1) & (steps <= (3 if direction < 0 else 4))
        if not valid.any():
            return default
        estimate = float(np.median(distance[valid]/(steps[valid]+.2)))
        return estimate if .83*default < estimate < 1.18*default else default

    right = pitch(1, (615-mid)/4.5)
    left = pitch(-1, right*.95)
    known = len(base) in (7, 8) and not base.startswith('…')
    if known:
        n = len(base)-5
    else:
        far = np.abs((mid-x)/left-3.2) < .4
        n = 3 if len(set(frames[far])) >= 2 or mid/left > 3.5 else 2
    spans = [(mid-(n+.7)*left, mid-.68*left), (mid+.68*right, mid+4.7*right)]
    if spans[0][0]<-left*.5 or spans[1][1]>640+right*.5:
        return None
    return dict(prefix=n, slope=slope, intercept=intercept, height=h, spans=spans)


def number_strip(a, geometry, index):
    lo,hi = geometry['spans'][index]
    h = geometry['height']
    y = geometry['intercept'] + geometry['slope'] * lo
    mat = np.float32([[1,0,lo],[geometry['slope'],1,y-.67*h]])
    return cv.warpAffine(a,mat,(round(hi-lo),round(1.34*h)),
                         flags=cv.INTER_CUBIC|cv.WARP_INVERSE_MAP,borderMode=cv.BORDER_REPLICATE)


def strip_reads(image, geometry):
    """One observation per input image and slot. Reject split or merged digits."""
    import local_ocr
    result = []
    for part, count in enumerate((geometry['prefix'], 4)):
        strip = number_strip(image, geometry, part)
        readings = {}
        for model in local_ocr.MODELS:
            text, scores = local_ocr.read(strip, model)
            if len(text) == count == len(scores) and text.isascii() and text.isdigit():
                readings[model] = (text, scores)
        result.append(readings)
    return result


def refine(report, items, stack):
    """Recheck uncertain positions, retaining disagreement for review."""
    geometry = report['geometry']
    prefix = geometry['prefix']
    for meta, image in zip(items, stack):
        meta['strips'] = strip_reads(image, geometry)
    report['before_strips'] = report['candidate']
    for j, slot in enumerate(report['slots']):
        if j == prefix:
            continue
        part, k = (0, j) if j < prefix else (1, j-prefix-1)
        votes = {}
        for meta in items:
            readings = meta['strips'][part].values()
            choices = {s[k] for s, scores in readings if scores[k] >= .55}
            if len(choices) != 1:
                continue
            digit = choices.pop()
            score = max(scores[k] for s, scores in readings if s[k] == digit)
            votes.setdefault(digit, []).append(dict(file=meta['file'], score=score))
        slot['strip_votes'] = votes
        if not votes:
            continue
        best = max(votes, key=lambda d: len(votes[d]))
        support = votes[best]
        if len(support)<2 or len(support)<.6*sum(map(len,votes.values())):
            continue
        mean = sum(hit['score'] for hit in support)/len(support)
        if mean < .75:
            continue
        slot['strip_choice'] = best
        original = slot['ocr']
        if original not in ('?',best) or slot['choice'] not in ('?',best):
            # Competing strong reads must remain visible.
            slot['choice'] = '?'
            slot['conflict'] = True
            continue
        if slot['choice']=='?' and original==best:
            slot['conflict'] = True
        slot['choice'] = best
    candidate = ''.join(r['choice'] for r in report['slots'])
    if candidate.strip('?'):
        report['candidate'] = candidate
