import sys
from vehicle import *
sys.path.insert(0,str(PROJECT/'.vehicle_build'))
import sentencepiece as sp
s=sp.SentencePieceProcessor(model_proto=(ROOT/'siglip.model').read_bytes())
def embed(prompts):
    data=np.zeros((len(prompts),64),np.int64)
    for i,p in enumerate(prompts):
        ids=s.encode(p.lower())+[s.eos_id()]
        data[i,:len(ids)]=ids
    return unit(np.vstack([net('sigtext').run(['pooler_output'],{'input_ids':data[i:i+8]})[0] for i in range(0,len(data),8)]))
def encode(img):
    rgb=cv.resize(img,(224,224),interpolation=cv.INTER_AREA)[:,:,::-1]
    pixels=(rgb/127.5-1).transpose(2,0,1)[None].astype('float32')
    return unit(net('sigvision').run(['pooler_output'],{'pixel_values':pixels})[0][0])

if __name__=='__main__':
    from vehicle import catalog,SHAPES,COLORS
    names=[s['prompt'] for s in catalog()]
    base=unit(embed(['a photo of a '+n+'.' for n in names])+embed(['a picture of a '+n+' car.' for n in names]))
    keyed=embed(['a photo of a '+s['prompt']+' '+s['code'].split('/')[0]+'.' for s in catalog()])
    dated=embed(['a photo of a '+(s['years'][:4]+' ' if s['years'] else '')+s['prompt']+' car.' for s in catalog()])
    shapes=unit(embed(['a photo of a '+k+'.' for k in SHAPES])+embed(['a picture of a '+k+' vehicle.' for k in SHAPES]))
    colors=unit(embed(['a photo of a '+k+' car.' for k in COLORS])+embed(['a picture of a '+k+' vehicle.' for k in COLORS]))
    np.savez(ROOT/'features.npz',base=base,keyed=keyed,dated=dated,shapes=shapes,colors=colors,names=names,
             codes=[s['code'] for s in catalog()])
    print(base.shape)

