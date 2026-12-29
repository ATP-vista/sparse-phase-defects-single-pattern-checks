"""Checks of Figure 1, the chirp example and the estimates of Section 4.
Python 3 + NumPy. No files or network."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

from itertools import combinations, product, permutations
from math import ceil, floor, gcd, log, log2, pi, prod, sqrt
import sys
import numpy as np
from numpy.linalg import norm

if not __debug__:
    raise RuntimeError("Run with assertions enabled")
rng = np.random.default_rng(281226)
def check(a, b, atol=1e-10):
    np.testing.assert_allclose(a, b, atol=atol, rtol=0)

def phase(size):
    return np.exp(2j*pi*rng.random(size))

def fft(x, shape):
    return np.fft.fftn(x.reshape(shape), norm="ortho").ravel()

def intensity(x, shape):
    return abs(fft(x, shape))**2

def grid():
    # Independent of the FFT. Gaussian integers of small magnitude are exact
    # in complex128 here. The fourth roots are explicit, with no trig calls.
    roots = (1, -1j, -1, 1j)
    def dft4(x):
        return np.array([[sum(x[r,c]*roots[(k*r+l*c)%4]
                              for r,c in product(range(4), repeat=2))/4
                          for l in range(4)] for k in range(4)])
    w = np.array([[1j]*4, [1,1,1,-1], [1,-1,1,-1], [1,-1,-1,1]])
    target = np.array([[1,0,1,0], [1,2,1,2]]*2)
    objects = []
    for sign in (1,-1):
        field = w.copy()
        field[0] = sign
        field[1,0] = -1
        f = field/w
        assert np.all(abs(f)==1) and np.count_nonzero(f!=1)==5
        y = dft4(field)
        assert np.array_equal(y.real**2+y.imag**2, target)
        check(y, fft(field, (4,4)).reshape(4,4))
        objects.append(f)
    f,g = objects
    assert np.vdot(f,g)==8 and norm(f-g)==4
    print("Fig. 1 exact squared moduli, both fields:", target.tolist())
    print("Changed sites 5, 5. Distance 4. Phase-aligned distance 4.")
    f[1,0] = g[1,0] = 1
    check(norm(intensity(w*f,(4,4))-intensity(w*g,(4,4)))/4, 1/sqrt(2))
    print("REJECT equality after undoing the common change (ratio 1/sqrt(2)).")

def positive_example():
    # Independent phase-only test on another 4 by 4 mask, for s=1.
    # Entries of 20 F diag(w) and the resulting columns are Gaussian integers.
    w5 = np.array([3-4j,-5,4+3j,5j, -4-3j,4+3j,-4-3j,5,
                   -5j,-3+4j,5j,5, -5j,5,5j,4+3j])
    points = list(product(range(4),repeat=2))
    A = np.array([[(1,-1j,-1,1j)[(k*r+l*c)%4] for r,c in points]
                  for k,l in points])*w5
    V = A.conj()*(A.sum(axis=1,keepdims=True)-A)
    M = np.stack((V.real,V.imag),axis=2).reshape(16,32).astype(np.int64)
    # Test all leading principal minors by direct Python-integer determinants.
    def positive(G):
        for m in range(1,5):
            det = sum((-1)**sum(a>b for a,b in combinations(p,2))*
                      prod(int(G[j,p[j]]) for j in range(m))
                      for p in permutations(range(m)))
            if det<=0:
                return False
        return True
    checked = 0
    for j,k in combinations(range(16),2):
        U = M[:,[2*j,2*j+1,2*k,2*k+1]]
        assert np.max(abs(U))<=375
        G = U.T@U
        assert positive(G-70**2*np.eye(4,dtype=np.int64))
        f,g = np.ones((2,16),complex)
        f[j],g[k] = 1j,-1
        check(U@np.array([-1,1,2,0])/200,
              intensity(w5*f/5,(4,4))-intensity(w5*g/5,(4,4)))
        checked += 1
    assert checked==120
    assert not positive(G-300**2*np.eye(4,dtype=np.int64))
    print("Separate 4x4 mask: R_1 >= 0.35, 120 integer Gram tests. REJECT 1.50.")

def chirp():
    # At square lengths m*m the chirp does not see a common rotation of every
    # m-th pixel. The samples have m = sqrt(n) defects.
    count = 0
    for m in (15,16,31,100):
        n = m*m
        j = np.arange(n)
        w = np.exp(1j*pi*((j*j+(n%2)*j)%(2*n))/n)
        for a in range(m):
            part = np.zeros(n, complex)
            part[a::m] = w[a::m]
            seen = set(np.flatnonzero(abs(np.fft.fft(part)) > 1e-6*n) % m)
            assert seen == {(a + (m//2 if m % 2 == 0 else (m+1)//2)) % m}
            g = np.ones(n, complex)
            g[a::m] = np.exp(0.7j)
            check(intensity(w*g,(n,)), intensity(w,(n,)), 1e-9)
            count += 1
        # Control: rotating only part of the same pixels is visible.
        g = np.ones(n, complex)
        g[:n//2:m] = np.exp(0.7j)
        assert norm(intensity(w*g,(n,))-intensity(w,(n,))) > 0.1*norm(g-1)
    print("Chirp:", count, "classes of sqrt(n) equally spaced pixels have disjoint frequencies and can be rotated without any change of the pattern.")

def table_mse(F,x,R,m):
    # Compute the full single-draw law, then divide its variance by m.
    atoms = sqrt(2)*R*np.hstack([F,-F,1j*F,-1j*F,np.zeros((len(x),1))])
    p = np.maximum(np.r_[x.real,-x.real,x.imag,-x.imag],0)/(sqrt(2)*R)
    assert sum(p)<=1+1e-12
    p = np.r_[p, 1-sum(p)]
    check(atoms@p, F@x)
    return (abs(atoms-(F@x)[:,None])**2@p)/m

def weights():
    count = 0
    for shape in [(17,), (4,5), (7,7), (2,3,5)]:
        n = prod(shape)
        F = np.array([fft(v,shape) for v in np.eye(n)]).T
        for s,ang,attenuate in product((1,2,5),(1e-5,0.3,pi),(False,True)):
            f = np.ones(n, complex)
            g = f.copy()
            f[:s] = np.exp(1j*ang)
            g[-s:] = np.exp(-1j*ang)
            if attenuate:
                g[-s:] *= rng.random(s)
            w = phase(n)
            d = w*(f-g)/norm(f-g)
            z = w*((f+g)/2-1)
            D,Z,W = F@d,F@z,F@w
            actual = norm(intensity(w*f,shape)-intensity(w*g,shape))/norm(f-g)
            check(actual, 2*norm(np.real(D.conj()*(W+Z))), 2e-8)
            eps = 0.09
            m = ceil(8*s*s/(n*eps**2))
            vD = table_mse(F,d,sqrt(2*s),m)
            vZ = table_mse(F,z,2*s,m)
            assert max(vD)<=eps**2/s+1e-12 and max(vZ)<=eps**2+1e-12
            B = sqrt(2*s/n)
            unused = np.ones(n,bool)
            mass = 0
            for j in range(1,ceil(log2(n))+1):
                lam = B*2**(-j)
                # Any deterministic errors in the permitted envelope may be used.
                q = D+eps*lam*phase(n)
                A = unused & (abs(q)>=lam)
                unused[A] = False
                k = A.sum()
                mass += k*lam**2
                assert np.all(abs(D[A]) >= (1-eps)*lam-1e-12)
                assert np.all(abs(D[A]) <= 2*(1+eps)*lam+1e-12)
                assert np.all(abs(q[A]) <= 3*lam+1e-12)
                assert vD[A]@abs(Z[A])**2<=eps**2*norm(Z[A])**2/s+1e-12
                assert sum(vZ[A])<=eps**2*k+1e-12
                # Stress the transfer at the boundary of the two norm bounds.
                P = D[A]+eps/sqrt(s)*phase(k)
                P = P/np.maximum(1,abs(P)/(3*lam))
                Q = Z[A]+eps*phase(k)
                loss = norm(np.real(D[A].conj()*Z[A]-P.conj()*Q))
                assert loss<=eps*(norm(Z[A])/sqrt(s)+3*lam*sqrt(k))+1e-11
            assert mass<=2 and norm(D[unused])<=2*B/sqrt(n)
            count += 1
    print(count, "pairs pass midpoint, full atom law, weighted moment, projection, disjoint sets and missed mass.")
    x = np.eye(1,100,0).ravel()
    z = 10*x
    assert norm(x*z) > 9*norm(x)/sqrt(100)*norm(z)
    print("REJECT unweighted rms bound: actual product 10, proposed bound 1.")

def prefixes():
    # A final coarse entry can correspond to different retained row sets.
    # Both prefixes approximate the same D, with first threshold 1/2.
    # n=4, s=2, d=e_0. Use the positive real atom at zero and the zero atom.
    D = np.full(4, 0.5)
    def coarse(lam, rounding):
        m = ceil(16*2*log(8)/(4*0.1**2*lam**2))
        count = rounding(m/(2*sqrt(2)))
        assert 0 <= count <= m
        entry = np.full(4, sqrt(2)*count/m)
        assert max(abs(D-entry)) <= 0.1*lam
        return entry
    A = []
    for rounding in (floor,ceil):
        first = coarse(0.5, rounding)
        last = coarse(0.25, floor)
        A.append(tuple(np.flatnonzero((abs(first)<0.5) & (abs(last)>=0.25)).tolist()))
    assert A[0]!=A[1]
    print("REJECT counting only the last coarse choice. Its two possible row sets include", A)
    # Use actual integer list lengths, testing the geometric sum and
    # the lambda^2-weighted count including the product lists.
    count = 0
    for power,eps in product(range(2,51),(0.1,0.01)):
        n = 2**power
        L = log(2*n)
        for s in sorted({1,n//2,floor((n*n/log(n))**(1/3))}):
            B = sqrt(2*s/n)
            prefix = total = 0
            m = ceil(8*s**2/(n*eps**2))
            for j in range(1,power+1):
                lam = B*2**(-j)
                size = s*L/(n*eps**2*lam**2)  # C0=1 for counting only
                prefix += ceil(size)
                assert prefix <= 4/3*size+j+1e-12*size
                total += lam**2*(prefix+2*m)*log(4*n+1)
            X = s*L**3/n+s**3*L/n**2
            assert total <= 40*X/eps**2
            count += 1
    print(count, "finite prefix and weighted count tests pass (not concentration constants).")

if __name__ == "__main__":
    print("Python",sys.version.split()[0],"NumPy",np.__version__,"seed 281226")
    grid()
    positive_example()
    chirp()
    weights()
    prefixes()
