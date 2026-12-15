from vehicle import *
from build_sig import embed,encode
brands='Mercedes-Benz|BMW|Audi|Volkswagen|Porsche|Volvo|Lexus|Toyota|Honda|Nissan|Hyundai|Kia|Genesis|Ford|Lincoln|Chrysler|Cadillac|Chevrolet|Jaguar|Bentley|Rolls-Royce|Tesla|Renault|Mazda|Maserati|Buick'.split('|')
models='Mercedes-Benz E-Class|Mercedes-Benz S-Class|Mercedes-Benz C-Class|Mercedes-Benz A-Class|Mercedes-Benz CLS|Mercedes-Maybach S-Class|Mercedes Maybach|Mercedes S class W223|Mercedes Benz S580|Mercedes Benz S550|Mercedes Maybach S680|Chrysler 300|Tesla Model S|Cadillac CT6|Genesis G90|Genesis G80|Kia K9|BMW 7 series|BMW 5 series|Audi A8|Audi A6|Hyundai Sonata|Hyundai Grandeur|Rolls Royce Phantom|Bentley Flying Spur|Lexus LS'.split('|')
types='sedan suv hatchback coupe minivan convertible bus truck motorcycle'.split()
colors='white black silver red blue green gray yellow brown'.split()
names=[brands,models,types,colors]
keys=[unit(np.mean([embed([s.format(x) for x in n]) for s in ['a photo of a {}.','a picture of a {} car.']],0)) for n in names]
hits,_=track(next(Path.cwd().glob('*.AVI')),450,(1273,945,125,35),[],lambda _:None)
cap=cv.VideoCapture(str(next(Path.cwd().glob('*.AVI'))))
vecs=[]
for i in sorted(hits)[::2]:
 cap.set(1,i)
 a=cap.read()[1]
 (x,y,w,h),p,k=hits[i][0]
 px=max(0,int(w*.04));py=max(0,int((w*.6-h)/2))
 z=a[max(0,y-py):y+h+py,max(0,x-px):x+w+px]
 f=encode(cv.LUT(z,np.uint8(255*(np.arange(256)/255)**.8)))
 vecs.append(f)
 print(i,*[[n[j] for j in v.argsort()[::-1][:2]] for n,v in zip(names,[k@f for k in keys])])
for n,mat in zip(names,keys):
 v=mat@unit(np.mean(vecs,0))
 print([(n[j],round(float(v[j])*100,1)) for j in v.argsort()[::-1][:5]])


