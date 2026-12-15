from PIL import Image,ImageFont,ImageDraw
import numpy as np, cv2 as cv
from analysis_plate import track,read_plate
from tempfile import TemporaryDirectory
from pathlib import Path

def test_day():
    plate=Image.new('RGB',(240,60),'white')
    draw=ImageDraw.Draw(plate)
    draw.text((120,26),'123가4567',font=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',46),
              fill='black',anchor='mm')
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'day.avi'
        video=cv.VideoWriter(str(path),cv.VideoWriter_fourcc(*'MJPG'),30,(640,360))
        for i in range(21):
            a=np.full((360,640,3),85,np.uint8)
            x=120+i*4
            a[150:210,x:x+240]=np.asarray(plate)
            video.write(a)
        video.release()
        rows=track(path,10,(160,150,240,60),20,lambda _:None)
        assert len(rows)==21
        assert all(abs(box[0]-120-i*4)<=2 for i,box,_,_ in rows)
        result=read_plate(cv.resize(rows[10][-1],(320,80)))
        print(result)
        assert result['full']=='123가4567'

if __name__=='__main__':test_day()
