"""번호판 글자 인식 모델 학습.

.train_env\\Scripts\\python training/train.py [--data training/data] [--epochs 30]

검증은 두 가지로 합니다. 블랙박스 환경에 가까운 '손상 검증'의 정확도로 최고 모델을 고릅니다.
- 원본 검증: AI Hub 검증 이미지 그대로
- 손상 검증: 같은 이미지에 고정된 무작위 손상(야간·흐림·저해상도)을 입힌 것
결과: training/runs/<시각>/best.pt, plate_rec.onnx, log.jsonl
"""
from pathlib import Path
from datetime import datetime
import argparse, json, random, time
import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import onnx
from plate_rec import CRNN, Exported, Alphabet, to_tensor, degrade, cosine, HEIGHT, WIDTH

HERE = Path(__file__).resolve().parent


def load_gray(path):
    a = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_GRAYSCALE)
    if a is None:
        raise OSError(f'이미지 읽기 실패: {path}')
    return a


def crop_plate(a, box, rng=None):
    """AI Hub 이미지는 차체가 넓게 포함됨. 번호판 영역 + 여백만 사용.
    학습은 사용자가 느슨하게/빡빡하게 드래그한 것처럼 여백을 면마다 무작위로, 검증은 고정."""
    x, y, w, h = box
    H, W = a.shape
    if rng:
        l, r = (rng.uniform(-.03, .15) * w for _ in range(2))
        t, b = (rng.uniform(-.08, .35) * h for _ in range(2))
    else:
        l = r = .05 * w
        t = b = .15 * h
    x0, y0 = max(0, round(x - l)), max(0, round(y - t))
    x1, y1 = min(W, round(x + w + r)), min(H, round(y + h + b))
    return a[y0:y1, x0:x1]


class Plates(Dataset):
    def __init__(self, rows, alphabet, mode):
        self.rows, self.alphabet, self.mode = rows, alphabet, mode
        self.strength = 1.0  # 학습 손상 비율 배수 (커리큘럼)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        a = load_gray(r['path'])
        if 'box' in r:
            a = crop_plate(a, r['box'], random if self.mode == 'train' else None)
        if self.mode == 'train':
            # 일부는 원본 그대로: 깨끗한 번호판 판독 능력도 유지
            if random.random() < .85 * self.strength:
                a = degrade(a)
        elif self.mode == 'degraded':
            a = degrade(a, random.Random(i))  # 검증 손상은 항상 같게
        return torch.from_numpy(to_tensor(a)), self.alphabet.encode(r['label']), r['label']


def worker_init(_):
    # 여러 작업 프로세스가 각자 OpenCV 스레드를 띄우면 윈도우에서 충돌할 수 있음
    cv.setNumThreads(0)
    torch.set_num_threads(1)


def collate(batch):
    images, targets, labels = zip(*batch)
    lengths = torch.tensor([len(t) for t in targets])
    return torch.stack(images), torch.tensor([c for t in targets for c in t]), lengths, list(labels)


def read_rows(path):
    with open(path, encoding='utf8') as f:
        return [json.loads(line) for line in f]


@torch.no_grad()
def evaluate(model, loader, alphabet, device, amp):
    model.eval()
    exact = chars = total_chars = count = 0
    for images, _, _, labels in loader:
        with torch.autocast(device.type, enabled=amp):
            ids = model(images.to(device, non_blocking=True)).argmax(-1).cpu().numpy()
        for row, label in zip(ids, labels):
            text = alphabet.decode(row)
            exact += text == label
            if len(text) == len(label):
                chars += sum(a == b for a, b in zip(text, label))
            total_chars += len(label)
            count += 1
    model.train()
    return dict(exact=exact / max(1, count), char=chars / max(1, total_chars), n=count)


def export(model, alphabet, path):
    model = Exported(model).eval().cpu()
    dummy = torch.zeros(1, 3, HEIGHT, WIDTH)
    torch.onnx.export(model, dummy, str(path), input_names=['x'], output_names=['probs'],
                      dynamic_axes={'x': {0: 'n', 3: 'w'}, 'probs': {0: 'n', 1: 't'}}, opset_version=17,
                      dynamo=False)
    proto = onnx.load(str(path))
    meta = proto.metadata_props.add()
    meta.key, meta.value = 'character', '\n'.join(alphabet.chars)
    onnx.save(proto, str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=HERE / 'data')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--limit', type=int, default=0, help='시험용: 학습 이미지 수 제한')
    parser.add_argument('--ramp', type=int, default=4,
                        help='손상 증강을 0%%에서 최대까지 올리는 에폭 수. 처음부터 강한 손상을 주면 CTC가 공백만 출력하는 상태에 갇힘')
    parser.add_argument('--no-amp', action='store_true', help='혼합 정밀도 끄기')
    parser.add_argument('--resume', type=Path,
                        help='중단된 실행 폴더. last.pt(전체 상태)가 있으면 그대로, 없으면 best.pt 가중치로 이어서 학습')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = device.type == 'cuda' and not args.no_amp
    alphabet = Alphabet((args.data / 'charset.txt').read_text(encoding='utf8').split('\n'))
    train_rows = read_rows(args.data / 'train.jsonl')
    val_rows = read_rows(args.data / 'val.jsonl')
    if args.limit:
        random.Random(0).shuffle(train_rows)
        train_rows = train_rows[:args.limit]
    run = args.resume or HERE / 'runs' / datetime.now().strftime('%Y%m%d_%H%M%S')
    run.mkdir(parents=True, exist_ok=bool(args.resume))
    if not args.resume:
        (run / 'args.json').write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    print(f'장치 {device} · 학습 {len(train_rows)} · 검증 {len(val_rows)} · 문자 {len(alphabet.chars)} · {run}')

    # 윈도우는 작업 프로세스마다 torch를 다시 불러와 메모리를 많이 씀.
    # 검증용은 2개만, 계속 띄워 두지 않음 (2026-12-15 MemoryError 이후)
    common = dict(batch_size=args.batch, collate_fn=collate, pin_memory=device.type == 'cuda',
                  persistent_workers=False, worker_init_fn=worker_init)
    train_set = Plates(train_rows, alphabet, 'train')
    # 손상 비율을 에폭마다 바꾸므로 학습 작업 프로세스는 에폭마다 새로 띄움
    train = DataLoader(train_set, shuffle=True, drop_last=True, num_workers=args.workers, **common)
    vals = {name: DataLoader(Plates(val_rows, alphabet, name), num_workers=min(2, args.workers), **common)
            for name in ('clean', 'degraded')}

    model = CRNN(alphabet.classes).to(device)
    print(f'파라미터 {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M')
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total = args.epochs * len(train)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine(s, total, min(1000, total // 20)))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.amp.GradScaler(enabled=amp)
    best, start = -1, 1
    if args.resume:
        if (run / 'last.pt').exists():
            state = torch.load(run / 'last.pt', map_location=device)
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['opt'])
            sched.load_state_dict(state['sched'])
            scaler.load_state_dict(state['scaler'])
            best, start = state['best'], state['epoch'] + 1
        else:
            # 전체 상태가 없으면 최고 모델 가중치로 시작하고 학습률 일정만 그 시점으로 맞춤
            state = torch.load(run / 'best.pt', map_location=device)
            model.load_state_dict(state['model'])
            best, start = state['scores']['degraded']['exact'], state['epoch'] + 1
            for _ in range(state['epoch'] * len(train)):
                sched.step()
        print(f'{start}에폭부터 이어서 학습 (지금까지 최고 손상 검증 {best:.4f})', flush=True)
    for epoch in range(start, args.epochs + 1):
        train_set.strength = min(1.0, (epoch - 1) / max(1, args.ramp))
        started, losses = time.time(), []
        for images, targets, lengths, _ in train:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=amp):
                logits = model(images)
            log_probs = logits.float().log_softmax(-1).transpose(0, 1)  # T, N, C
            steps = torch.full((images.shape[0],), log_probs.shape[0], dtype=torch.long)
            loss = ctc(log_probs, targets, steps, lengths)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        scores = {name: evaluate(model, loader, alphabet, device, amp) for name, loader in vals.items()}
        line = dict(epoch=epoch, strength=round(train_set.strength, 2), loss=round(float(np.mean(losses)), 4), seconds=round(time.time() - started),
                    **{f'{k}_{m}': round(v[m], 4) for k, v in scores.items() for m in ('exact', 'char')})
        print(json.dumps(line, ensure_ascii=False), flush=True)
        with open(run / 'log.jsonl', 'a', encoding='utf8') as f:
            f.write(json.dumps(line) + '\n')
        if scores['degraded']['exact'] > best:
            best = scores['degraded']['exact']
            torch.save(dict(model=model.state_dict(), chars=alphabet.chars, epoch=epoch, scores=scores), run / 'best.pt')
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), best=best, epoch=epoch), run / 'last.pt')

    checkpoint = torch.load(run / 'best.pt', map_location='cpu')
    model = CRNN(alphabet.classes)
    model.load_state_dict(checkpoint['model'])
    export(model, alphabet, run / 'plate_rec.onnx')
    print(f"최고 손상 검증 정확도 {best:.4f} (epoch {checkpoint['epoch']}) → {run / 'plate_rec.onnx'}")


if __name__ == '__main__':
    main()
