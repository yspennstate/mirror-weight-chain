"""Download the public circuits and counts at the commit used in the paper and check the archive.

The programs need Python with numpy, scipy and matplotlib.

Comparison with the data, from inside anc/:
    python get_data.py
    tar xzf rcs.tar.gz
    python r14b.py random-circuit-sampling-b108bb9555ad01520f6543c10aee4e477f218fa4 r14b.json 4
    python analyzeb.py r14b.json anb.json
    python figdata.py      (data for the figures, written to fig.json)
    python make_points.py  (writes data/points.json)
    python figures.py      (draws ../figures from data/points.json)
    python imit.py         (state-vector simulation of the N=16, d=12 circuits)
    python matchings.py random-circuit-sampling-b108bb9555ad01520f6543c10aee4e477f218fa4

Checks of the formulas, which use no downloaded file unless stated:
    python exact4.py       (N=4, exact average, all sets S)
    python check_exact.py  (N=6, sampled one-qubit gates)
    python prof.py         (finite chain against the limit profile)
    python imitate.py synth N d stoch circuits samples processes
                           (random circuits, the simulation rows of the table:
                            40 circuits with 100 noise samples at N=16, 30 with 40 at N=20)
    python imitate_rerun.py  (second sample at N=20, d=12)
    python synth_vs_chain.py (table: chain against results/imit_synth_*.json)
    python frames.py       (coherent errors, N=10, d=12)

The files belong to Quantinuum and are not redistributed with these programs.
"""
import hashlib
import urllib.request

COMMIT = 'b108bb9555ad01520f6543c10aee4e477f218fa4'
URL = 'https://codeload.github.com/Quantinuum/random-circuit-sampling/tar.gz/' + COMMIT
SHA256 = '9de1faa514267549b0d5e55df02627856a51999e697d3fc850bb44a9e7d9d427'

data = urllib.request.urlopen(URL).read()
digest = hashlib.sha256(data).hexdigest()
if digest != SHA256:
    print('warning: archive checksum differs (%s); GitHub may repack archives, compare the file contents' % digest)
open('rcs.tar.gz', 'wb').write(data)
print(len(data), digest)
