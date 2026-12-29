"""Checks of Section 3, Appendix A and the supplementary material on small groups. Python 3 + NumPy."""
from check import fft
import numpy as np
from itertools import combinations,product
from math import ceil,sqrt,asin,pi
rng=np.random.default_rng(81228)

def group(shape):
    x=np.array(list(product(*(range(b) for b in shape))), dtype=np.int64)
    def ind(y):
        return np.ravel_multi_index(np.moveaxis(y % shape,-1,0),shape)
    return ind(x[:,None]+x[None,:]),ind(x[:,None]-x[None,:])

def disk(v,k):
    if k==2:
        a=np.angle(v)
        b=np.arccos(min(1,abs(v)/2))
        return [np.exp(1j*(a+b)),np.exp(1j*(a-b))]
    u=np.exp(1j*np.angle(v))
    return [u]+disk(v-u,k-1)
def reset(z):
    m=len(z)
    a=abs(sum(z))
    if a<1e-12:return z,0
    k=min(m,ceil(a+1))
    # One constructive choice is to remove the k most aligned phasors if successful.
    # If necessary enumerate, stopping at the first valid k-subset.
    inds=np.argsort(-(z*np.conj(sum(z))).real)
    for J in combinations(inds,k):
        v=sum(z[list(J)])-sum(z)
        if abs(v)<=k+1e-12:
            zz=z.copy()
            zz[list(J)]=disk(v,k)
            assert abs(sum(zz))<1e-9
            return zz,k
    raise AssertionError("no legal reset")
def chunks(rest,b):
    ans=[rest[j:j+b] for j in range(0,len(rest),b)]
    if len(ans[-1])<b:
        ans[-2:]=[np.concatenate(ans[-2:])]
    assert all(b<=len(a)<2*b for a in ans)
    return ans
def runs(bits):
    return int(np.count_nonzero(np.diff(np.r_[0,bits.astype(int)])==1))
def order(plus,generators,T):
    H=[0]
    for g in generators:
        p=g
        K=H.copy()
        while p not in H:
            K.extend(plus[p,H].tolist())
            p=plus[p,g]
        if len(K)>T:
            t=(T//len(H))*len(H)
            order=K.copy()
            for j in range(len(plus)):
                if j not in order: order.extend(plus[j,K].tolist())
            assert sorted(order)==list(range(len(plus))) and T/2<t<=T
            return np.array(order[:t]),np.array(order[t:])
        H=K
    raise AssertionError()
def windows(shape,gens,T,b):
    plus,_=group(shape)
    n=len(plus)
    # All sub-half scales and all translations. Include nonsplit cyclic steps.
    peak=0
    for m in range(1,n//2+1):
        A,rest=order(plus,gens,m)
        for a in plus[:,A]:
            bits=np.zeros(n,bool)
            bits[a]=True
            peak=max(peak,runs(bits[rest]))
    assert peak<=2
    A,rest=order(plus,gens,T)
    t=len(A)
    blocks=chunks(rest,b)
    w=np.exp(2j*pi*rng.random(n))
    X=np.array(list(product(*(range(v) for v in shape))))
    chars=np.exp(2j*pi*(X/np.array(shape))@X.T)
    assert np.max(abs(chars.conj().T@chars-n*np.eye(n)))<1e-9
    v=w*chars.conj()
    z=v.copy()
    z[:,A]=0
    cost=np.zeros(n,int)
    for B in blocks:
        for i in range(n):
            zz,k=reset(v[i,B])
            z[i,B]=zz
            cost[i]+=k
        assert np.max(abs(z[:,B].sum(axis=1)))<1e-9
    maxima=0
    energy=np.zeros(n)
    for a in plus[:,A]:
        partial=[]
        for B in blocks:
            J=np.intersect1d(a,B)
            if 0<len(J)<len(B):
                before=abs(v[:,J].sum(axis=1))**2
                after=abs(z[:,J].sum(axis=1))**2
                assert abs(before.mean()-len(J))<1e-9
                assert after.mean()<=50*len(B)
                partial.extend(J)
        y=z[:,a].sum(axis=1)
        assert np.max(abs(y-z[:,partial].sum(axis=1)))<1e-8
        maxima=max(maxima,np.mean(abs(y)**2))
        energy+=abs(y)**2
    assert maxima<=1600*b and cost.mean()<=3*n/sqrt(b)
    q=np.zeros(n)
    q[A]=1
    best=None
    for i in range(n):
        f=(z[i]+q)*chars[i]/w
        g=(z[i]-q)*chars[i]/w
        assert np.max(abs(abs(f)-1))<1e-9 and np.max(abs(abs(g)-1))<1e-9
        assert max(np.count_nonzero(abs(x-1)>1e-9) for x in (f,g))<=t+cost[i]
        assert abs(np.vdot(f,g)-(n-2*t))<1e-9
        ratio=np.linalg.norm(abs(fft(w*f,shape))**2-abs(fft(w*g,shape))**2)/(2*sqrt(t))
        W=4*energy[i]/(n*t)
        assert abs(4*np.linalg.norm(fft(q,shape)*fft(z[i],shape))**2/t-W)<1e-9
        assert ratio**2<=W+1e-9
        # Recompute the demodulated real part and the phase-aligned distance.
        cross = (fft(q,shape)*fft(z[i],shape).conj()).real
        assert abs(2*np.linalg.norm(cross)/sqrt(t)-ratio)<1e-9
        assert abs(2*n-2*abs(np.vdot(f,g))-4*t)<1e-9
        if t+cost[i]<=n//2:
            item=(round(float(ratio),7),int(t+cost[i]),i,round(sqrt(W),7))
            best=min(best,item) if best else item
    assert best and best[0]<1
    print(shape,'all scales through half, peak runs',peak,'T,t,b',T,t,b,
          'ratio,budget,char,window bound',best,'max mean square of a sum over a translate',round(float(maxima),4))
def controls():
    # Arbitrary permutations need not preserve the interval property.
    p,_=group((17,))
    A=np.arange(6)
    rest=np.array([6,12,7,13,8,14,9,15,10,16,11])
    bits=np.isin(rest,p[6,A])
    assert runs(bits)>2
    # Three sliding sums of two signs around a triangle cannot all be zero.
    exact=np.array([[x[j]+x[(j+1)%3]==0 for j in range(3)]
                    for x in product((-1,1),repeat=3)])
    assert np.all(exact.mean(0)==.5) and not exact.all(1).any()
    # The same dependence with continuous iid phases: exact complex covariance
    # of two neighboring length-4 sums is 3. Estimate on a legal complement.
    z=np.exp(2j*pi*rng.random((20000,5)))
    cov=np.mean(z[:,:4].sum(1)*np.conj(z[:,1:].sum(1)))
    assert abs(cov-3)<.1
    print('REJECT shuffled order',runs(bits),'independent product',.5**3,'vs 0',
          'continuous covariance',round(cov.real,4))
    # Short window. Use actual uniform arc samples, with the analytic probability.
    tau=.8
    for shape in [(11,),(5,5),(7,7)]:
        n=int(np.prod(shape))
        angle=2*asin(tau/8)
        peak=0
        for _ in range(100):
            w=1j*np.exp(1j*rng.uniform(-angle,angle,n))
            w[0]=np.exp(2j*pi*rng.random())
            f=w.copy()
            f[0]=1
            g=f.copy()
            g[0]=-1
            peak=max(peak,np.linalg.norm(abs(fft(f,shape))**2-abs(fft(g,shape))**2)/2)
        assert peak<=tau/2
        print(shape,'tau',tau,'arc event probability',format((angle/pi)**(n-1),'.5e'),'max conditional ratio',round(peak,5))
    # Test genuine many-step walk legs. The theorem uses this at large t only.
    r=32
    m=int(r*r/128)
    start=r/2
    paths=np.exp(2j*pi*rng.random((20000,m))).cumsum(axis=1)
    ok=(np.max(abs(paths),axis=1)<=r/4)&(paths[:,-1].real<=-abs(paths[:,-1])/2)
    assert ok.mean()>5/24 and np.max(abs(start+paths[ok]))<=r
    assert np.max(abs(start+paths[ok,-1]))<=r/2
    print('walk leg length',m,'accepted',ok.sum(),'of',len(ok),'all invariants pass')
if __name__=="__main__":
    controls()
    for case in [((97,),[1],16,13),((11,11),[1,11],24,15),((13,13),[1,13],32,19),
                 ((128,),[32,8,1],23,16),((4,5,7),[1,7,35],30,17)]:
        windows(*case)
