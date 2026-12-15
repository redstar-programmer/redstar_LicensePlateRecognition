"""Build compact CLIP text features from the local English prompt catalog."""
import re, json
from vehicle import ROOT,net,unit,np
from functools import lru_cache

tokenizer=json.loads((ROOT/'tokenizer.json').read_text(encoding='utf8'))['model']
ranks={pair:i for i,pair in enumerate(tokenizer['merges'])}
vocab=tokenizer['vocab']

@lru_cache(None)
def token(word):
    parts=list(word)
    parts[-1]+='</w>'
    while len(parts)>1:
        pairs=[' '.join(pair) for pair in zip(parts,parts[1:])]
        best=min(pairs,key=lambda p:ranks.get(p,10**9))
        if best not in ranks:break
        joined=[]
        i=0
        while i<len(parts):
            if i<len(pairs) and pairs[i]==best:
                joined.append(parts[i]+parts[i+1])
                i+=2
            else:
                joined.append(parts[i])
                i+=1
        parts=joined
    return [vocab[p] for p in parts]

def embed(prompts):
    rows=[[49406]+[j for word in re.findall('[a-z]+|[0-9]|[^a-z0-9 ]+',p.lower()) for j in token(word)]+[49407] for p in prompts]
    data=np.full((len(rows),max(map(len,rows))),49407,dtype=np.int64)
    for i,r in enumerate(rows):data[i,:len(r)]=r
    return unit(np.vstack([net('text').run(None,{'input_ids':data[i:i+16]})[0] for i in range(0,len(rows),16)]))
