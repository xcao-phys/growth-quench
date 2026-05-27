import numpy as np
import scipy.sparse.linalg as sla
import scipy.linalg as la

h2 = np.zeros((4,4), dtype=complex)
J = 1.
h2[1:3, 3] = [J, J]
h2[3, 1:3] = h2[1:3, 3].conj()

g = 1 / 2 ** .5
h2[1, 2] = g #1 / 2 ** .5
h2[2, 1] = h2[1, 2].conj()

U = 0.
h2[1,1] = U 
h2[2,2] = U 
h2[3,3] = U * 2

dt = .1

U2 = la.expm(h2 * 1j * dt)
U22 = la.expm(h2 * 1j * dt)
#print(U2)
def getranU():
    h2 = np.zeros((4,4), dtype=complex)
    a = (rnd.randn(3,3) + rnd.randn(3,3) * 1.j) / 2
    a = a + a.T.conj()
    h2[1:, 1:] = a 
    h2[0,0] = 0
    return la.expm(h2 * 1j * (dt ** .5))

L = 15
Psi = np.zeros(2 ** L, dtype=complex)
Psi[1] = 1.
Psi/= la.norm(Psi)

Cted1 = []
Cted0 = []
histos = []
egdt = np.array([[1], [np.exp(-1.j * g * dt)]])
egdt2 = np.array([1, np.exp(-1.j * g * dt)])

for t in range(10000):
    for x in range(0, L - 1, 2):
        Psi = np.einsum("ajc,ij->aic", Psi.reshape(2 ** (x), 4, -1), U2 )
    Psi = Psi.reshape(2, -1).T
    for x in range(0, L - 1, 2):
        Psi = np.einsum("ajc,ij->aic", Psi.reshape(2 ** (x), 4, -1), U2 ) # getranU() 
    
    Psi = Psi.reshape(-1, 2).T
    Cted0.append( np.array([np.sum((np.abs(Psi.reshape(2 ** (j), 2, -1) ** 2)[:, 1, :])) for j in range(L)]))
    Cted1.append( Psi.reshape(-1)[2 ** np.arange(L)])
    
    if t % 50 == 0:
        print(np.abs(Cted1[-1][0]))
        #np.savez("EW1-ed-%d-%g.npz" % (L, dt), G = np.array(Cted1), n = np.array(Cted0))
        
        np.savez("EW1-ed-%d-%g.npz" % (L, dt), G = np.array(Cted1), n = np.array(Cted0))

