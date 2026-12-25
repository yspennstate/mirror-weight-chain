"""Exact test of the path identity: Pauli-vector simulation of noisy mirror circuits (N=6, Haar 1q + ZZ(pi/2))
against the Markov chain on supports, computed exactly by dynamic programming."""
import numpy as np, itertools
rng = np.random.default_rng(3)
N, L, f, g = 6, 3, 0.93, 0.97
I = np.eye(2); X = np.array([[0,1],[1,0]]); Y = np.array([[0,-1j],[1j,0]]); Z = np.diag([1,-1]); P = [I,X,Y,Z]
ZZ = (np.eye(4) - 1j*np.kron(Z,Z))/np.sqrt(2)
P2 = [np.kron(a,b) for a in P for b in P]
T = np.array([[np.trace(P2[i] @ ZZ @ P2[j] @ ZZ.conj().T).real/4 for j in range(16)] for i in range(16)])
def haar():
    z = (rng.normal(size=(2,2))+1j*rng.normal(size=(2,2))); q, r = np.linalg.qr(z)
    u = q*(np.diag(r)/abs(np.diag(r)))
    return np.array([[np.trace(P[i] @ u @ P[j] @ u.conj().T).real/2 for j in range(4)] for i in range(4)])
def app1(v, R, q):
    return np.moveaxis(np.tensordot(R, v, axes=(1,q)), 0, q)
def app2(v, R, a, b):
    return np.moveaxis(np.tensordot(R.reshape(4,4,4,4), v, axes=([2,3],[a,b])), [0,1], [a,b])
dg1 = np.array([1,g,g,g]); dg2 = np.full((4,4), f); dg2[0,0] = 1
def mem(v):
    for q in range(N): v = v*dg1.reshape([4 if i==q else 1 for i in range(N)])
    return v
def gn(v, a, b):
    sh = [1]*N; sh[a] = 4; sh[b] = 4
    return v*dg2.reshape(sh)
pairs = [[tuple(int(t) for t in p) for p in rng.permutation(N).reshape(-1,2)] for _ in range(L)]
def echo():
    us = [[haar() for q in range(N)] for _ in range(L)]
    v = np.zeros([4]*N)
    for idx in itertools.product([0,3], repeat=N): v[idx] = 1
    for l in range(L):
        v = mem(v)
        for q in range(N): v = app1(v, us[l][q], q)
        for a,b in pairs[l]: v = gn(app2(v, T, a, b), a, b)
    for l in range(L-1,-1,-1):
        v = mem(v)
        for a,b in pairs[l]: v = gn(app2(v, T.T, a, b), a, b)
        for q in range(N): v = app1(v, us[l][q].T, q)
    return np.array([v[tuple(3 if i==j else 0 for i in range(N))] for j in range(N)])
def chain(j):
    dist = {1<<j: 1.0}
    for l in range(L):
        for k,(a,b) in enumerate(pairs[l]):
            pass
        new = {}
        for s, w in dist.items():
            states = [(s, w*g**bin(s).count('1'))]
            for a,b in pairs[l]:
                A, Bm = 1<<a, 1<<b; nxt = []
                for t, u in states:
                    x, y = bool(t&A), bool(t&Bm)
                    if not (x or y): nxt.append((t,u)); continue
                    u *= f**2
                    if x != y: nxt += [(t|A|Bm, u*2/3), (t, u/3)]
                    else: nxt += [(t&~A, u*2/9), (t&~Bm, u*2/9), (t, u*5/9)]
                states = nxt
            for t,u in states: new[t] = new.get(t,0) + u*g**bin(t).count('1')
        dist = new
    return sum(dist.values())
M = 3000
vals = np.array([echo() for _ in range(M)])
pred = np.array([chain(j) for j in range(N)])
se = vals.std(0)/np.sqrt(M)
print('simulated', vals.mean(0).round(4)); print('chain    ', pred.round(4)); print('z', ((vals.mean(0)-pred)/se).round(2))
