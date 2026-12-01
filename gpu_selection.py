"""Train and select multivariate onset classifiers on whole Simu5G runs."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from lab_data import METRICS, load_manifest, dump
from risk_protocol import samples

SIZES = {"small-v1": (128, 3), "large-v1": (768, 12), "xl-v1": (1024, 16)}
VERSIONS = (*SIZES, "gru-v1", "tcn-v1")


class LinkGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.GRU(2 * len(METRICS), 128, num_layers=2,
                              batch_first=True, dropout=.1)
        self.output = nn.Linear(128, 1)

    def forward(self, history):
        _, hidden = self.encoder(history)
        return self.output(hidden[-1]).flatten()


class LinkTCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Conv1d(2 * len(METRICS), 64, 1)
        self.layers = nn.ModuleList(nn.Conv1d(64, 64, 3, dilation=d)
                                    for d in (1, 2, 4, 8, 16, 32, 64))
        self.output = nn.Linear(64, 1)

    def forward(self, history):
        x = self.input(history.transpose(1, 2))
        for layer in self.layers:
            padded = nn.functional.pad(x, (2 * layer.dilation[0], 0))
            x = x + layer(padded).relu()
        return self.output(x[:, :, -1]).flatten()


def build_model(version):
    if version == "gru-v1":
        return LinkGRU()
    if version == "tcn-v1":
        return LinkTCN()
    return LinkTransformer(version)


class LinkTransformer(nn.Module):
    def __init__(self, version):
        super().__init__()
        width, depth = SIZES[version]
        self.input = nn.Linear(2 * len(METRICS), width)
        self.position = nn.Parameter(torch.randn(128, width) * .01)
        self.layers = nn.ModuleList(nn.TransformerEncoderLayer(
            width, width // 64, width * 4, dropout=.1, batch_first=True)
            for _ in range(depth))
        self.output = nn.Linear(width, 1)

    def forward(self, history):
        x = self.input(history) + self.position
        for layer in self.layers:
            x = layer(x)
        return self.output(x[:, -1]).flatten()


class LiveTransformer:
    def __init__(self,path,device):
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state['channels']!=METRICS: raise ValueError('Telemetry schema mismatch')
        self.device=device
        self.model=build_model(state['version'])
        self.model.load_state_dict(state['state'])
        self.model.to(device).eval()
        self.mean,self.scale=state['mean'],state['scale']
        self.threshold=state['threshold']
        with Path(path).open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        self.artifact=dict(kind=state['version'],device=device,checkpoint_sha256=digest)

    @torch.inference_mode()
    def __call__(self,history):
        x=torch.tensor(np.asarray([r[1:] for r in history],dtype=np.float32))
        normalized=((x-self.mean)/self.scale).nan_to_num().clamp(-12,12)
        batch=torch.cat([normalized,x.isnan().float()],dim=-1).unsqueeze(0)
        return self.model(batch.to(self.device)).sigmoid().item()


def dataset(runs, split):
    windows, targets = [], []
    for run in runs:
        if run['entry']['split'] == split:
            for _, history, label in samples(run['state']):
                windows.append([row[1:] for row in history])
                targets.append(label)
    if set(targets) != {0, 1}:
        raise ValueError(f"{split} needs positive and negative windows")
    return torch.tensor(np.asarray(windows, dtype=np.float32)), torch.tensor(targets).float()


def metrics(scores, y):
    alarm = scores >= .5
    positive = y.bool()
    tp = int((alarm & positive).sum())
    fp = int((alarm & ~positive).sum())
    fn = int((~alarm & positive).sum())
    return dict(f1=2*tp/max(1,2*tp+fp+fn), true_warnings=tp, false_warnings=fp,
                missed_windows=fn, windows=len(y))


@torch.no_grad()
def score(model, data, batch, device):
    model.eval()
    x, y = data
    values = [model(part.to(device)).sigmoid().cpu() for part in x.split(batch)]
    return metrics(torch.cat(values), y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', nargs='?', default='examples/demo/manifest.json')
    parser.add_argument('--models', nargs='+', choices=VERSIONS, default=list(VERSIONS))
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--save-all',action='store_true',help='Keep every trained version for live testing')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--evaluate', type=Path, help='Evaluate a saved winner on the manifest test runs')
    args = parser.parse_args()
    if min(args.batch,args.epochs)<1: parser.error('batch and epochs must be positive')
    if args.device=='cuda' and not torch.cuda.is_available(): parser.error('CUDA unavailable')
    out = args.output or Path('comparisons')/time.strftime('gpu-%Y%m%d-%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    runs = load_manifest(args.manifest)
    if args.evaluate:
        checkpoint=torch.load(args.evaluate,map_location='cpu',weights_only=True)
        if checkpoint['channels'] != METRICS: raise ValueError('Telemetry schema mismatch')
        x,y=dataset(runs,'test')
        normalized=((x-checkpoint['mean'])/checkpoint['scale']).nan_to_num().clamp(-12,12)
        model=build_model(checkpoint['version']).to(args.device)
        model.load_state_dict(checkpoint['state'])
        result=score(model,(torch.cat([normalized,x.isnan().float()],dim=-1),y),args.batch,args.device)
        dump(out/'evaluation.json',dict(version=checkpoint['version'],test=result,
             test_hashes=[r['sha256'] for r in runs if r['entry']['split']=='test']))
        print(checkpoint['version'],result,out)
        return
    data = {s:dataset(runs,s) for s in ('train','validation','test')}
    x,y = data['train']
    mean = torch.nanmean(x,dim=(0,1)).nan_to_num()
    scale = torch.nanmean((x-mean)**2,dim=(0,1)).sqrt().nan_to_num().clamp_min(1e-5)
    for split,(values,labels) in data.items():
        data[split]=(torch.cat([((values-mean)/scale).nan_to_num().clamp(-12,12),
                                values.isnan().float()],dim=-1),labels)
    report = dict(device=torch.cuda.get_device_name() if args.device=='cuda' else 'cpu',
                  torch=str(torch.__version__),seed=42,batch=args.batch,epochs=args.epochs,
                  splits={s:[r['sha256'] for r in runs if r['entry']['split']==s] for s in data},
                  ranking=[],failures={})
    for version in dict.fromkeys(args.models):
        torch.manual_seed(42)
        model=optimizer=loss=logits=None
        try:
            if args.device=='cuda': torch.cuda.reset_peak_memory_stats()
            model=build_model(version).to(args.device)
            optimizer=torch.optim.AdamW(model.parameters(),lr=0.0001)
            criterion=nn.BCEWithLogitsLoss(pos_weight=((1-y).sum()/y.sum()).to(args.device))
            order=torch.Generator().manual_seed(42)
            started=time.perf_counter()
            for epoch in range(args.epochs):
                model.train()
                for indices in torch.randperm(len(y),generator=order).split(args.batch):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=args.device,dtype=torch.bfloat16,
                            enabled=args.device=='cuda' and torch.cuda.is_bf16_supported()):
                        logits=model(data['train'][0][indices].to(args.device))
                        loss=criterion(logits,y[indices].to(args.device))
                    loss.backward()
                    optimizer.step()
            validation=score(model,data['validation'],args.batch,args.device)
            row=dict(version=version,validation=validation,
                     parameters=sum(p.numel() for p in model.parameters()),
                     seconds=round(time.perf_counter()-started,2),
                     peak_mib=round(torch.cuda.max_memory_allocated()/2**20) if args.device=='cuda' else None)
            ranking=report['ranking']
            key=lambda r:(-r['validation']['f1'],r['validation']['false_warnings'],r['parameters'])
            weights=dict(version=version,state=model.state_dict(),mean=mean,scale=scale,channels=METRICS,threshold=.5)
            if args.save_all:
                torch.save(weights,out/f'{version}.pt')
            if not ranking or key(row)<key(ranking[0]):
                torch.save(weights,out/'candidate.tmp')
                (out/'candidate.tmp').replace(out/'winner.pt')
            ranking.append(row)
            ranking.sort(key=key)
            print(version,validation,flush=True)
        except torch.cuda.OutOfMemoryError:
            report['failures'][version]='CUDA OOM. Retry all models with a smaller --batch.'
        finally:
            del optimizer,model,loss,logits
            if args.device=='cuda': torch.cuda.empty_cache()
        dump(out/'ranking.json',report)
    if not report['ranking']: raise SystemExit('No successful candidate')
    winner=report['ranking'][0]['version']
    checkpoint=torch.load(out/'winner.pt',map_location='cpu',weights_only=True)
    model=build_model(winner)
    model.load_state_dict(checkpoint['state'])
    report['winner']=winner
    report['winner_test']=score(model.to(args.device),data['test'],args.batch,args.device)
    with (out/'winner.pt').open('rb') as f: report['checkpoint_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    dump(out/'ranking.json',report)
    rows = ''.join(
        f"<tr><td>{index}</td><td>{r['version']}</td><td>{r['parameters']:,}</td>"
        f"<td>{r['validation']['f1']:.3f}</td><td>{r['validation']['false_warnings']}</td>"
        f"<td>{r['peak_mib']}</td></tr>" for index,r in enumerate(report['ranking'],1))
    (out/'ranking.html').write_text(
        '<!doctype html><meta charset="utf-8"><title>Výber GPU modelu</title>'
        '<style>body{background:#111;color:#eee;font:18px system-ui;margin:5%}th,td{padding:10px}</style>'
        f'<h1>Najlepší dokončený model · {winner}</h1>'
        f'<p>Testovacie F1 {report["winner_test"]["f1"]:.3f} · Horizont 5 s</p>'
        '<table><tr><th>Poradie</th><th>Verzia</th><th>Parametre</th><th>Validačné F1</th>'
        '<th>Falošné varovné okná</th><th>GPU MiB</th></tr>'+rows+'</table>'
        +'<p>Nedokončené modely: '+(', '.join(report['failures']) or 'žiadne')+'</p>',encoding='utf-8')
    print('Winner:',winner,'| Held-out test:',report['winner_test'],'|',out,flush=True)
    for i,r in enumerate(report['ranking'],1):
        print(f"{i}. {r['version']}  validation F1={r['validation']['f1']:.3f}  peak MiB={r['peak_mib']}")
    if report['failures']: print('Incomplete comparison:',report['failures'])


if __name__=='__main__':
    main()
