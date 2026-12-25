"""Assemble data/points.json from r14b.json, anb.json and fig.json.

The arrays under 'z' are stored in (folder, N, d) order, which is not the order of 'points'."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ['folder', 'N', 'd', 'shots']
KEYS += [a + o for o in ('Z1', 'F', 'Z16') for a in ('obs_', 'se_')]
KEYS += [a + o for o in ('Z1', 'F', 'Z16') for a in ('cal_', 'circ_full_')]
KEYS += [a + o for o in ('Z1', 'F') for a in ('mcse_full_',)]
KEYS += [a + o for o in ('Z1', 'F', 'Z16') for a in ('ens_full_', 'circ_nomid_')]
KEYS += ['gc_F', 'gc_cal_F']

rows = json.load(open('r14b.json'))['rows']
tables = json.load(open('anb.json'))
out = dict(z={v + '_' + o: tables['table']['circ_%s_%s' % (v, o)]['z'] for v in ('full', 'nomid') for o in ('Z1', 'F', 'Z16')},
           points=[{k: r[k] for k in KEYS} for r in rows],
           calibration=tables['calibration_refit'])
out.update(json.load(open('fig.json')))
os.makedirs(os.path.join(HERE, 'data'), exist_ok=True)
json.dump(out, open(os.path.join(HERE, 'data', 'points.json'), 'w'), separators=(',', ':'))
