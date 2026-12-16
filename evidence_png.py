"""Render the local analysis record into one self-contained PNG."""
from functools import lru_cache
from pathlib import Path
import os
from PIL import Image, ImageDraw, ImageFont, ImageOps

INK = '#142b40'
MUTED = '#4c6578'
TEAL = '#006d63'
AMBER = '#954405'
BG = '#edf2f6'
WIDTH = 1600
FILENAME = 'evidence.png'


@lru_cache(maxsize=32)
def font(size, bold):
    fonts = Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
    return ImageFont.truetype(str(fonts / ('malgunbd.ttf' if bold else 'malgun.ttf')), size)


def warning(study):
    conflicts=[]
    for row in study['slots']:
        if not row.get('conflict'):
            continue
        chars=[row['ocr'],row.get('strip_choice','?')]
        if row['stats']:
            chars.append(max(row['stats'],key=lambda c:sum(row['stats'][c])))
        candidates=' / '.join(dict.fromkeys(c for c in chars if c!='?'))
        conflicts.append(f"{row['index']}번째 {candidates}")
    if conflicts:
        return '모델 불일치 · '+', '.join(conflicts)+'  (원본 확인)'
    return '여러 프레임의 추정 결과입니다. 원본과 대조하세요.'


def votes(groups):
    ordered=sorted(groups.items(),key=lambda entry:-len(entry[1]))
    return '  /  '.join(f'{c}×{len(hits)}' for c,hits in ordered) or '—'


def examples(row):
    chosen=row['choice']
    hits=row.get('strip_votes',{}).get(chosen,[])
    hits=hits+[r for r in row['evidence'] if r['char']==chosen]
    names=dict.fromkeys(Path(r['file']).name for r in sorted(hits,key=lambda r:-r['score']))
    return ', '.join(list(names)[:3]) or '—'


def render(data, folder):
    study=data.get('comparison',data)
    slots=study['slots']
    # 최종 후보는 보조 모델 적용 후의 값(data['candidate']). comparison에는 적용 전 판독이 그대로 남아 있다.
    final=data.get('candidate',study['candidate'])
    assist=data.get('assist') or {}
    filled={int(j):c for j,c in (assist.get('filled') or {}).items()}
    support={int(j):v for j,v in (assist.get('support') or {}).items()}
    if len(final)!=len(slots):filled={}
    used=[m for m in study['inputs'] if 'matrix' in m]
    # Keep the strongest source images, then display in input order.
    selected=sorted(range(len(used)),key=lambda i:-used[i]['quality'])[:9]
    samples=[used[i] for i in sorted(selected)]
    rows=(len(samples)+2)//3
    table_y=656+rows*203
    bottom=table_y+122+max(len(slots),1)*63
    page=Image.new('RGB',(WIDTH,bottom+155),BG)
    draw=ImageDraw.Draw(page)

    def label(x,y,value,size=25,color=INK,bold=False,limit=None):
        value=str(value).replace('\n',' ').replace('\r',' ')
        face=font(size,bold)
        if limit and draw.textlength(value,font=face)>limit:
            value=value[:120]
            while value and draw.textlength(value+'…',font=face)>limit:
                value=value[:-1]
            value+='…'
        draw.text((x,y),value,font=face,fill=color,anchor='lm')

    def card(x,y,w,h):
        draw.rounded_rectangle((x,y,x+w,y+h),radius=17,fill='white')

    def photo(path,x,y,w,h):
        draw.rectangle((x,y,x+w-1,y+h-1),fill='#132230')
        try:
            with Image.open(path) as src:
                image=ImageOps.contain(src.convert('RGB'),(w,h),Image.Resampling.LANCZOS)
            page.paste(image,(x+(w-image.width)//2,y+(h-image.height)//2))
        except (OSError,ValueError):
            label(x+20,y+h//2,'이미지 없음',22,'white')

    draw.rectangle((0,0,WIDTH,240),fill=INK)
    label(54,45,'번호판 판독 근거',32,'#86ead6',True)
    label(54,130,final,75,'white',True)
    note=f"보조 모델 {len(filled)}자리 보완 · 기본 {study['candidate']}" if filled else 'AI 종합 후보'
    label(54,201,note+'  /  확정 판독 아님',25,'#d0e1ed',limit=720)
    origin=Path(data['source']).name if 'source' in data else '추출 이미지 분석'
    label(790,52,origin,29,'white',True,740)
    counts=f"입력 {len(study['inputs'])}장    /    정렬 {study['used']}장"
    if 'start' in data:
        counts+=f"    /    시작 기준 #{data['start']}"
    label(790,104,counts,25,'#d0e1ed')
    label(790,156,'전체 영역 OCR    '+study['ocr_candidate'],25,'#d0e1ed')
    label(790,201,'분석 ID    '+folder.name,22,'#b1cbdd',limit=740)

    conflict=any(r.get('conflict') for r in slots)
    draw.rectangle((0,240,WIDTH,309),fill='#ffebc7' if conflict else '#d7f4eb')
    label(54,274,warning(study),27,AMBER if conflict else TEAL,True,1490)
    for x,title,key in [(50,'선명도 가중 평균','weighted'),(812,'중앙값','median')]:
        card(x,334,738,253)
        label(x+24,368,title+(' 합성' if len(used)>1 else ' · 한 장만 사용'),26,INK,True)
        photo(folder/(key+'.png'),x+29,395,680,170)

    label(52,627,f'원본 영역 확대    {len(samples)} / {len(used)}장',29,INK,True)
    label(820,627,'보정 전 이미지  ·  파일명으로 원본과 대조하세요.',23,MUTED)
    for i,m in enumerate(samples):
        x=50+i%3*507
        y=661+i//3*203
        path=Path(m['file'])
        card(x,y,486,188)
        label(x+18,y+31,path.name,23,INK,True,340)
        if m['file']==study['reference']:
            label(x+365,y+31,'정렬 기준',21,TEAL,True)
        photo(path,x+16,y+57,454,115)

    card(50,table_y+10,1500,bottom-table_y+7)
    label(72,table_y+43,'자리별 판독 근거',29,INK,True)
    label(730,table_y+43,'문자 × 검출한 이미지 수   ·   같은 장의 두 모델 결과는 합산하지 않음',21,MUTED)
    xs=(75,195,330,510,856,1194)
    for x,name in zip(xs,('위치','후보','전체 OCR','숫자 분리 판독','번호판 전용 모델','후보 근거 예시')):
        label(x,table_y+91,name,23,MUTED,True)
    if not slots:
        label(75,table_y+153,'문자 위치를 안정적으로 추정하지 못해 자리별 근거가 없습니다.',25,MUTED)
    for i,r in enumerate(slots):
        y=table_y+122+i*63
        flagged=r.get('conflict')
        draw.rectangle((60,y,1540,y+62),fill='#fff0d6' if flagged else ('#f3f7fa' if i%2==0 else 'white'))
        values=(r['index'],r['choice'],r['ocr'],votes(r.get('strip_votes',{})),votes(r['stats']),examples(r))
        if i in filled:  # 보조 모델이 채운 자리: 최종 글자와 그 근거
            agree,total=support.get(i,(0,0))
            values=(r['index'],filled[i],*values[2:5],f'보조 모델 {agree}/{total}장 일치')
        for col,(x,val) in enumerate(zip(xs,values)):
            color=AMBER if flagged else (TEAL if col==1 else INK)
            label(x,y+30,val,32 if col==1 else (20 if col==5 else 23),color,col==1,
                  (xs+(1540,))[col+1]-x-10)
    label(54,bottom+64,'? 미확인 문자     /     — 개별 검출 기록 없음     /     주황색은 모델 간 판독이 다른 위치입니다.',23,MUTED)
    label(54,bottom+110,'검출 횟수는 정답 확률이 아닙니다. 합성본은 참고용이며 수치와 후보는 원본 영상에서 확인하세요.',23,INK,True)
    return page


def generate(data, folder):
    target=folder/FILENAME
    render(data,folder).save(target,format='PNG')
    return target
