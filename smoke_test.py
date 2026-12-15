from app import *
import time
from tempfile import TemporaryDirectory
from unittest.mock import patch
root=tk.Tk()
root.withdraw()
a=App(root)
filedialog.askopenfilename=lambda **kw:str(next(Path.cwd().glob('*.AVI')))
a.open()
a.seek(450)
a.box=(1273,945,125,35)
a.start()
t=time.time()
while a.busy and time.time()-t<30:root.update();time.sleep(.02)
root.update()
print(a.summary['text'],a.status['text'],a.dest)
assert a.dest and a.index==450 and a.table.selection()
png=a.dest/'evidence.png'
with Image.open(png) as im:
    assert im.format=='PNG' and im.width==1600
    im.verify()
with TemporaryDirectory() as tmp:
    saved=Path(tmp)/'판독 결과.png'
    with patch.object(filedialog,'asksaveasfilename',return_value=str(saved)):
        a.export.invoke()
    assert saved.read_bytes()==png.read_bytes()
print(a.result['text'])
assert a.canvas.find_withtag('candidate')
assert a.candidate in a.result['text']
a.move(1)
root.update()
assert a.index==451
assert a.canvas.find_withtag('candidate')
a.seek(0)
assert not a.canvas.find_withtag('candidate')
root.destroy()
