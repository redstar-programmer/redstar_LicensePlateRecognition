from vehicle import *
from build_vehicle import embed
brands='Mercedes-Benz|BMW|Audi|Volkswagen|Porsche|Volvo|Lexus|Toyota|Honda|Nissan|Hyundai|Kia|Genesis|Ford|Lincoln|Chrysler|Cadillac|Chevrolet|Jaguar|Bentley|Rolls-Royce|Tesla|Renault|Mazda|Maserati|Buick'.split('|')
models='Mercedes-Benz E-Class|Mercedes-Benz S-Class|Mercedes-Benz C-Class|Mercedes-Benz A-Class|Mercedes-Benz CLS|Mercedes-Maybach S-Class|Genesis G90|Genesis G80|Kia K9|BMW 7 series|BMW 5 series|Audi A8|Audi A6|Hyundai Sonata|Hyundai Grandeur|Rolls Royce Phantom|Bentley Flying Spur|Lexus LS'.split('|')
types='sedan suv hatchback coupe minivan convertible bus truck motorcycle'.split()
colors='white black silver red blue green gray yellow brown'.split()
names=[brands,models,types,colors]
keys=[embed(['a photo of a '+s+' car' for s in n]) for n in names]
cap=cv.VideoCapture(str(next(Path.cwd().glob('*.AVI'))))
for i in [435,445,450,463,470,480,490,500,508,515]:
 cap.set(1,i);a=cap.read()[1];x,y,w,h=max(detect(a),key=lambda b:b[1] if b[0][0] in range(200,1680) else 0)[0]
 z=a[y-12:y+h+12,x-12:x+w+12]
 pad=max(0,int((w*.63-h)/2))
 f=encode(cv.copyMakeBorder(z,pad,pad,0,0,0,value=(90,90,90)))
 print(i,x,*[[n[j]+' '+str(round(float(v[j]*100),1)) for j in v.argsort()[::-1][:3]] for n,v in zip(names,[k@f for k in keys])])
