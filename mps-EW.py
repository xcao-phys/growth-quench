import numpy as np
import scipy.linalg as la
from sys import argv

L = 64
g = float(argv[1]) / 2 ** .5
init = int(argv[2])
dt = float(argv[3])
chicut = int(argv[4])

h2 = np.zeros((4,4), dtype=complex)
J = 1.
h2[1:3, 3] = [J, J]
h2[3, 1:3] = h2[1:3, 3].conj()
h2[1, 2] = g
h2[2, 1] = h2[1, 2].conj()


#mps =  [a1[:1, :, :]] + [a1 for x in range(L - 2)] +  [a1[:, :, -1:]] 
mps = [np.array([1., 0.]).reshape(1,2,1) for j in range(L)]
#mps[L // 2-1] = np.array([0, 1.]).reshape(1, 2, 1)

mps[init] = np.array([0., 1.]).reshape(1, 2, 1) 
U2 = la.expm(h2 * dt * 1.j)
Utensor = np.transpose(U2.reshape(* ((2,) * 4)), (0, 2, 1, 3)).reshape(4, 4)
u, s, v = la.svd(Utensor)
ind = s > 1e-14
#print(s)
s = s[ind] ** .5
u1, u2 = u[:, ind] * s , v[ind, :].T * s
u2 = u2.reshape(2,2, np.sum(ind))
u1 = u1.reshape(2,2, np.sum(ind))

maxchi = []
Sent = []
Ct =  [] #np.zeros((1000, L), dtype=float)
Ct0 = [] #np.zeros((1000, L), dtype=complex)
for t in range(10000):

    for x in range(0, L, 2):
        a, b = mps[x], mps[x+1]
        mps[x] = np.einsum("ija,bjc->biac", u1, a).reshape(a.shape[0], 2, -1)
        mps[x + 1] = np.einsum("ija,bjc->abic", u2, b).reshape(-1, 2, b.shape[2])
    for x in range(1, L - 1, 2):
        a, b = mps[x], mps[x+1]
        mps[x] = np.einsum("ija,bjc->biac", u1, a).reshape(a.shape[0], 2, -1)
        mps[x + 1] = np.einsum("ija,bjc->abic", u2, b).reshape(-1, 2, b.shape[2])
    for x in range(L-1):
        a, b = mps[x], mps[x+1]
        q, r = la.qr(a.reshape(-1, a.shape[2]), mode = "economic")
        mps[x], mps[x+1] = (q.reshape(a.shape[0], 2, q.shape[1]), 
                (r @ b.reshape(b.shape[0], -1)).reshape(r.shape[0], 2, b.shape[2]))
    buffer = np.zeros(L)
    
    buffer[-1] = la.norm(mps[-1][:, 1, :]) ** 2
    for x in range(L-1, 0, -1):
        a, b = mps[x - 1], mps[x]
        u, s, v = la.svd(b.reshape(b.shape[0], -1), full_matrices = False)
        norm = la.norm(s) 
        #if x == L-1: print(norm)
        if x == L // 2: 
            s2 = s ** 2
            s2 /= np.sum(s2)
            Sent.append(- np.sum(s2 * np.log(s2 + 1e-11)))
        ind = len(s) - np.searchsorted(np.cumsum(s[::-1] ** 2) / norm ** 2, 1e-10) 
        ind = min(ind, chicut)
        q = v[:ind, :]
        r = u[: , :ind] * s[:ind]
        mps[x - 1], mps[x] = ((a.reshape(-1, a.shape[2]) @ r).reshape(a.shape[0], 2, ind), 
                q.reshape(ind, 2, b.shape[2]),)
        buffer[x - 1] = la.norm(mps[x-1][:, 1, :]) ** 2
        
    Ct.append(buffer)    
    maxchi.append(np.max([a.shape[0] for a in mps]))
    #if maxchi[-1] > 64: 
    #    print("break at ", t)
    #    break 
    #mps0 = [np.array([1., 0]).reshape(1, 2, 1) for x in range(L)]
    #buffer = np.zeros(L)
    buffer = np.zeros(L, dtype=complex)
    if True:
        for y in range(L):
            v12 = np.array([1])
            for x in range(y):
                v12 = v12 @ mps[x][:, 0, :] 
            #v12 = v12 @ mps[y - 1][:, 1, :] 
            v12 = v12 @ mps[y][:, 1, :] 
            for x in range(y+1, L):
                v12 = v12 @ mps[x][:, 0, :] 
            buffer[y] = v12[0] 
    Ct0.append(buffer)     
    if (t+1) % 20 == 0: 
        print("%g %g" % (t * dt + dt, maxchi[-1]))
        np.savez("mps_%g_%g_%g_%g.npz" % (g, init, chicut, dt), 
                 Sent = np.array(Sent), Ct0 = np.array(Ct0), Ct = np.array(Ct))
    if t * dt + dt >= 25: break
    
