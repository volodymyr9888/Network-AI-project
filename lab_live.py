import argparse
import os
from pathlib import Path
import subprocess
import sys
from model_adapters import MODELS

parser=argparse.ArgumentParser(description='Start a live simulation with explicit forecasting and warning models')
parser.add_argument('--model',choices=MODELS,default='tirex')
parser.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu')
parser.add_argument('--cause',choices=['interference','power','load'],default='interference')
parser.add_argument('--warning',choices=['none','logistic','forest','checkpoint'],default='forest')
parser.add_argument('--checkpoint',type=Path,help='Trained telemetry transformer weights (winner.pt)')
parser.add_argument('--compare-checkpoints',nargs='+',type=Path,help='Additional trained models to score on the same live 5G windows')
parser.add_argument('--warning-device',choices=['cpu','cuda'],default='cuda')
parser.add_argument('--artifacts',type=Path,default=Path('models/warnings'))
parser.add_argument('--port',type=int,default=8766)
parser.add_argument('--seed',type=int,default=0)
parser.add_argument('--headless',action='store_true')
args=parser.parse_args()
if not 1024<=args.port<=65535:parser.error('Port must be 1024–65535')
env=os.environ.copy()
env.update(NETWORK_AI_MODEL=args.model,NETWORK_AI_DEVICE=args.device,NETWORK_AI_CAUSE=args.cause,
           NETWORK_AI_WARNING_KIND=args.warning,
           NETWORK_AI_PORT=str(args.port),NETWORK_AI_SEED=str(args.seed),NETWORK_AI_PYTHON=sys.executable,
           NETWORK_AI_UI='Cmdenv' if args.headless else 'Qtenv')
env.pop('NETWORK_AI_WARNING_MODEL',None)
env.pop('NETWORK_AI_EXTRA_CHECKPOINTS',None)
if args.compare_checkpoints:
    import json
    if not args.checkpoint: parser.error('--compare-checkpoints requires an explicit primary --checkpoint')
    paths=[p.resolve() for p in args.compare_checkpoints]
    if not all(p.is_file() for p in paths):parser.error('Additional checkpoint missing')
    env['NETWORK_AI_EXTRA_CHECKPOINTS']=json.dumps([str(p) for p in paths])
if args.warning=='checkpoint' or args.checkpoint:
    candidates=Path('comparisons').glob('*/winner.pt')
    artifact=args.checkpoint or max(candidates,key=lambda p:p.stat().st_mtime,default=None)
    if not artifact or not artifact.is_file():parser.error('Train with gpu-select or supply --checkpoint PATH')
    env.update(NETWORK_AI_WARNING_MODEL=str(artifact.resolve()),NETWORK_AI_WARNING_KIND='checkpoint',
               NETWORK_AI_WARNING_DEVICE=args.warning_device)
    print('Live telemetry checkpoint:',artifact,flush=True)
elif args.warning!='none':
    artifact=(args.artifacts/f'{args.warning}.json').resolve()
    if not artifact.is_file() and args.artifacts == Path('models/warnings'):
        from risk_models import ensure_demo_model
        print('Preparing telemetry warning model from bundled train/validation runs (test runs excluded).',flush=True)
        ensure_demo_model(args.warning,artifact)
    if not artifact.is_file():parser.error('Warning model missing. Run lab train first or use --warning none.')
    env['NETWORK_AI_WARNING_MODEL']=str(artifact)
raise SystemExit(subprocess.call(['bash',str(Path(__file__).with_name('run_live.sh'))],env=env))
