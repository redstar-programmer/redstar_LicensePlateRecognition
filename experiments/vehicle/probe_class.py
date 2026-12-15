from vehicle import *
import csv
labels={int(r[0]):r[1] for r in list(csv.reader(open(ROOT/'classes.csv',encoding='utf8')))[1:]}
print(len(labels))
hits,_=track(next(Path.cwd().glob('*.AVI')),450,(1273,945,125,35),[],lambda _:None)
for i in sorted(hits)[::2]:
 z=hits[i][1]
 pad=max(0,int((z.shape[1]*.77-z.shape[0])/2))
 def pred(img):
    a=cv.resize(img,(380,380))[:,:,::-1]
    rgb=((a/255.-[.485,.456,.406])/[.229,.224,.225]).transpose(2,0,1)[None].astype('float32')
    u=net('classifier').run(None,{'vehicle':rgb})[0][0]
    v=np.exp(u-u.max());v/=v.sum()
    return [(labels[j],round(float(v[j])*100,2)) for j in v.argsort()[::-1][:2]]
 print(i,pred(z),pred(cv.copyMakeBorder(z,pad,pad,0,0,0,value=(60,60,60))))
