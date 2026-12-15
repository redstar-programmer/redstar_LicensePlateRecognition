"""Compare saved weighted composites with a CPU optical flow baseline."""
import json
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
from analysis_plate import crop, read_plate

def flow(a,b):
    return cv.calcOpticalFlowFarneback(a,b,None,.5,3,19,4,5,1.2,0)

def load_gray(path):
    return cv.imdecode(np.fromfile(path,np.uint8),0)

def small(img):
    return cv.resize(img,(320,80),interpolation=cv.INTER_AREA)

def compare(p):
    data=json.loads((p/'comparison.json').read_text(encoding='utf8'))
    frames=[]
    for m in data['inputs']:
        if 'matrix' not in m:continue
        z=cv.resize(crop(load_gray(m['file']),m['crop']),(640,160),interpolation=cv.INTER_LANCZOS4)
        im=small(cv.warpAffine(z,np.float32(m['matrix']),(640,160),
            flags=cv.INTER_CUBIC|cv.WARP_INVERSE_MAP,borderMode=cv.BORDER_REPLICATE))
        if m['file']==data['reference']:ref=im
        frames.append(im)
    grid=np.indices(ref.shape,dtype=np.float32)[::-1].transpose(1,2,0).copy()
    total=np.zeros_like(ref,dtype=float)
    weights=total.copy()
    for a in frames:
        f=flow(ref,a)
        coords=grid+f
        back=cv.remap(flow(a,ref),coords,None,cv.INTER_LINEAR)
        valid=(np.linalg.norm(f+back,axis=2)<1)&(np.linalg.norm(f,axis=2)<9)
        total+=valid*cv.remap(a,coords,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        weights+=valid
    for mode,z in [('weighted',small(load_gray(p/'weighted.png'))),
                   ('flow',np.uint8(total/np.maximum(weights,1)))]:
        r=read_plate(z)
        print(p.name,len(frames),mode,repr((r['head'],r['full'],r['tail'])))

if __name__=='__main__':
    for folder in sys.argv[1:]:compare(Path(folder))
