"""Workstream A diagnostic; run on host, simulations serial in ula-dev."""
import argparse
import base64
import hashlib
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]   # ula/ repo root
sys.path[:0] = [str(ROOT), str(ROOT / 'src' / 'controller'), str(ROOT / 'evaluation')]
from simulator_lock import SimulatorLock
from core.forces import impulse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run-dir', required=True, help='New results directory name')
args = parser.parse_args()
if not args.run_dir or Path(args.run_dir).name != args.run_dir or args.run_dir in ('.', '..'):
    parser.error('--run-dir must be a single directory name')
OUT = ROOT / 'evaluation' / 'results' / args.run_dir
OUT.mkdir(parents=True, exist_ok=False)
MODEL = '/app/data/gamma5_stage3/quadruped_ppo_model_ckpt_4000256.zip'
report = []
model_host = ROOT / MODEL.removeprefix('/app/')
artifacts = [model_host, model_host.with_name(model_host.stem + '_vecnormalize.pkl')]
(OUT / 'protocol.json').write_text(json.dumps({
    'model': MODEL, 'runs_per_path_per_seed': 64, 'seeds': [4242, 14242],
    'direction': 'fwd', 'impulse_Ns': 47.46, 'speed_mps': 0.8,
    'criterion': 'Exact paired survival, onset and reward equality; investigate any mismatch',
    'artifact_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts},
}, indent=2) + '\n')
with SimulatorLock(purpose='Workstream A native versus adapted observation regression'):
    for seed in (4242, 14242):
        for variant in ('native', 'adapter'):
            name = f'{variant}_{seed}'
            directory = OUT / name
            directory.mkdir(exist_ok=True)
            stub = base64.b64encode(impulse(47.46, 'fwd', seed=seed).to_rl_stub().encode()).decode()
            code = "import sys; sys.path.insert(0, '/app/evaluation'); from core import _rl_eval as e; "
            if variant == 'adapter':
                code += "e.OBS_DIM_TO_ENV[54] = 'QuadrupedWBC-v1'; "
            code += 'e.main()'
            args = ['docker', 'exec', '-w', '/app/src/controller', 'ula-dev', 'python3', '-c', code,
                    '--stub-b64', stub, '--runs', '64', '--model', MODEL,
                    '--out', '/app/' + str(directory.relative_to(ROOT)),
                    '--seed', str(seed), '--trace-runs', '0', '--survival-only']
            print('Starting', name, flush=True)
            with (directory / 'eval.log').open('w') as log:
                subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
            rows = list(csv.DictReader((directory / 'summary.csv').open()))
            audit = json.loads((directory / 'force_audit.json').read_text())
            assert len(rows) == len(audit['episodes']) == 64
            for ep in audit['episodes']:
                if ep['survived']:
                    assert ep['onset_time'] >= 0
                    assert abs(ep['delivered_impulse_Ns'] - 47.46) <= 47.46 * .06
                    assert ep['end_time'] >= ep['onset_time'] + 5.5
            result = dict(variant=variant, seed=seed, survived=sum(int(r['survived']) for r in rows), n=len(rows))
            report.append(result)
            (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
            print(result, flush=True)

comparisons = []
for seed in (4242, 14242):
    def rows(variant):
        with (OUT / f'{variant}_{seed}' / 'summary.csv').open() as stream:
            return list(csv.DictReader(stream))
    native, adapted = rows('native'), rows('adapter')
    differences = {key: sum(a[key] != b[key] for a, b in zip(native, adapted))
                   for key in ('survived', 'onset_time', 'ep_reward')}
    comparisons.append(dict(seed=seed, differing_episodes=differences))
(OUT / 'comparison.json').write_text(json.dumps(comparisons, indent=2) + '\n')
if any(any(c['differing_episodes'].values()) for c in comparisons):
    raise SystemExit('Paired metrics differ; investigate before accepting the split.')
print('PASS: 128 paired episodes match in survival, onset and reward.')
