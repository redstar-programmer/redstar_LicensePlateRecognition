from vehicle import *
from build_sig import encode
t=np.load(ROOT/'features.npz')
hits,_=track(next(Path.cwd().glob('*.AVI')),450,(1273,945,125,35),[],lambda _:None)
V=[]
for i in sorted(hits)[::2]:
 z=hits[i][1]
 h,w=z.shape[:2]
 py=max(0,round((w*.62-h)*.5))
 z=cv.copyMakeBorder(z,py,py,3,3,cv.BORDER_CONSTANT,value=(65,65,65))
 v=encode(cv.LUT(z,np.uint8(255*(np.arange(256)/255)**.8)))
 V.append(v)
 s=(t['base']*.6+t['keyed']*.4)@v
 print(i,list(SHAPES)[(t['shapes']@v).argmax()],list(COLORS)[(t['colors']@v).argmax()],*[(catalog()[j]['name'],catalog()[j]['code']) for j in s.argsort()[::-1][:2]])
for key in t.files[:4]:
 s=t[key]@unit(np.mean(V,0))
 print(key,[(catalog()[j]['name']+catalog()[j]['code'] if len(s)>20 else list(SHAPES if key=='shapes' else COLORS)[j],round(float(s[j])*100,2)) for j in s.argsort()[::-1][:6]])
