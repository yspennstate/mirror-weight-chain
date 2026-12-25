"""Second, independent sample of the N = 20, d = 12 stochastic imitation: new circuits and new trajectory seeds."""
import os, json, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
from imitate import circuit_job, HERE

if __name__ == '__main__':
    jobs = [('synth', 20, 12, 'stoch', c, 40, None, None) for c in range(100, 130)]
    with Pool(8) as pool:
        rows = pool.map(circuit_job, jobs, chunksize=1)
    json.dump(rows, open(f'{HERE}/results/rerun_synth_N20_d12_stoch.json', 'w'))
    z = np.array([np.mean(r['zj']) for r in rows])
    print('rerun N20 d12 Z1 %.4f +- %.4f' % (z.mean(), z.std(ddof=1)/len(z)**.5), flush=True)
