"""The exact ensemble chain (nothing fitted) against the state-vector imitation of random mirror circuits."""
import json, os, glob, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exact import observables

HERE = os.path.dirname(os.path.abspath(__file__))
CAL = json.load(open(f'{HERE}/calibration.json', encoding='utf-8'))
s = 1 - 2*1.47e-3
out = []
for path in glob.glob(f'{HERE}/results/imit_synth_*_stoch.json'):
    N, d = map(int, re.search(r'N(\d+)_d(\d+)', path).groups())
    key = f'N_scan_depth12_{N}' if f'N_scan_depth12_{N}' in CAL else 'N_scan_depth12_24'
    pm, F = observables(N, d//2, 1-4/3*CAL['r2q'][0], 1-2*CAL[key][0], s, [1])
    rows = json.load(open(path))
    z = np.array([np.mean(r['zj']) for r in rows])
    Fi = np.array([r['F'] for r in rows])
    se, seF = z.std(ddof=1)/len(z)**.5, Fi.std(ddof=1)/len(z)**.5
    out.append(dict(N=N, d=d, circuits=len(z), chain_Z1=pm[1], imit_Z1=z.mean(), se=se, chain_F=F, imit_F=Fi.mean(), seF=seF))
out.sort(key=lambda r: (r['N'], r['d']))
for r in out:
    print('N %d d %d  Z1 chain %.4f imit %.4f +- %.4f (%.1f se)  F chain %.4f imit %.4f +- %.4f (%.1f se)' % (
        r['N'], r['d'], r['chain_Z1'], r['imit_Z1'], r['se'], (r['imit_Z1']-r['chain_Z1'])/r['se'],
        r['chain_F'], r['imit_F'], r['seF'], (r['imit_F']-r['chain_F'])/r['seF']))
json.dump(out, open(f'{HERE}/results/synth_vs_chain.json', 'w'), indent=1)
