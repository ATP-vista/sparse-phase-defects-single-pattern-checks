"""Magnitudes instead of intensities (Proposition 5 and Appendix C).
M_s(w) is the smallest ratio of the distance of |F(wf)| and |F(wg)| to the distance of f and g.
1. Every mask: the pair with an unedited patch. The mean square over all characters is compared with the bound
   sum_xi min(1,|F 1_S|^2)/t and with 10 sqrt(n)/s.  2. The chirp on Z_n and on Z_a x Z_b: identity for the mean square,
   and an adversarial search for pairs with a ratio below 1/sqrt(2) - 6 s/sqrt(n).  3. One pair at n = 1000003."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
rng = np.random.default_rng(20261229)

def check(ok):
    if not ok:
        raise RuntimeError("check failed")

def F(x):
    return np.fft.fftn(x, axes=range(-1, 0) if x.ndim == 1 else None) / np.sqrt(x.size)

def chirp(n):
    j = np.arange(n)
    return np.exp(1j * np.pi * ((j * j + (n % 2) * j) % (2 * n)) / n)

def patch(t, shape):
    """first t pixels; for Z_a x Z_b cosets of Z_b, then an interval if t < b (Lemma 8)"""
    s = np.zeros(int(np.prod(shape)))
    b = shape[-1]
    s[: t if t < b else t // b * b] = 1
    return s.reshape(shape)

print("1. unedited patch, mean over all characters")
for shape in ((61,), (64,), (101,), (256,), (12, 15), (16, 16), (7, 31)):
    n = int(np.prod(shape)); worst = 0; worst2 = 0
    for s in range(1, n // 2 + 1):
        S = patch(s, shape); t = int(S.sum())
        check(s / 2 < t <= s)
        U = F(S); bound = np.minimum(1, abs(U) ** 2).sum() / t
        if s * s >= n:
            worst2 = max(worst2, bound * s / np.sqrt(n))
        if s % 5 == 1:
            w = np.exp(2j * np.pi * rng.random(shape)) if s % 2 else np.ones(shape)
            tot = 0
            for idx in np.ndindex(*shape):
                chi = np.ones(shape, complex)
                for ax, k in enumerate(idx):
                    e = np.exp(2j * np.pi * k * np.arange(shape[ax]) / shape[ax])
                    chi = chi * e.reshape([-1 if i == ax else 1 for i in range(len(shape))])
                z = chi.conj() * w * (1 - S)
                Z = F(z)
                tot += ((abs(Z + U) - abs(Z - U)) ** 2).sum() / (4 * t)
            worst = max(worst, tot / n / bound)
    check(worst <= 1 + 1e-12 and worst2 <= 10)
    print(shape, "mean square / bound <= %.3f, bound * s / sqrt(n) <= %.3f (proved: 10)" % (worst, worst2))

print("2. chirp")
def ratio(W, d, h):
    return np.linalg.norm(abs(W + h + d) - abs(W + h - d)) / (2 * np.linalg.norm(d))
low = 9
for shape in ((101,), (400,), (1009,), (2048,), (20, 21), (32, 32), (24, 50)):
    n = int(np.prod(shape)); w = chirp(shape[0])
    if len(shape) == 2:
        w = np.outer(w, chirp(shape[1]))
    W = F(w); check(np.allclose(abs(W), 1))
    g2 = np.prod([np.gcd(2, a) for a in shape])
    # kernel of the quadratic form
    K = np.fft.ifftn(W ** 2)
    check(abs(K).max() <= np.sqrt(g2 / n) * (1 + 1e-9))
    for s in sorted({1, 2, max(1, int(np.sqrt(n) / 20)), max(1, int(np.sqrt(n) / 10)), max(1, int(np.sqrt(n) / 7))}):
        best = 9
        for trial in range(60):
            kind = trial % 3
            if kind == 0:
                P = rng.choice(n, s, replace=False); Q = rng.choice(n, s, replace=False)
            elif kind == 1:
                step = max(1, int(np.sqrt(n))); P = (rng.integers(n) + step * np.arange(s)) % n; Q = P
            else:
                P = (rng.integers(n) + np.arange(s)) % n; Q = P
            f = np.ones(n, complex); g = np.ones(n, complex)
            f[P] = np.exp(2j * np.pi * rng.random(len(P))); g[Q] = np.exp(2j * np.pi * rng.random(len(Q)))
            def val(f, g):
                a, b = F(w * f.reshape(shape)), F(w * g.reshape(shape))
                return np.linalg.norm(abs(a) - abs(b)) / np.linalg.norm(f - g)
            cur = val(f, g)
            for it in range(60):                      # coordinate search over the phases
                x, idx = (f, P) if rng.random() < .5 else (g, Q)
                j = rng.choice(idx); old = x[j]
                x[j] = old * np.exp(1j * rng.normal() * (1 if it < 30 else .3))
                if np.linalg.norm(f - g) < 1e-3: x[j] = old; continue
                new = val(f, g)
                if new < cur: cur = new
                else: x[j] = old
            best = min(best, cur)
        lb = 1 / np.sqrt(2) - 6 * s / np.sqrt(n); low = min(low, best - lb)
        check(best >= lb)
        print(shape, "s = %d: smallest ratio found %.3f, proved %.3f" % (s, best, lb))
print("smallest distance to the proved bound %.3f" % low)

print("3. one random mask, n = 1000003")
n = 1000003; w = np.exp(2j * np.pi * rng.random(n))
for s in (1000, 4000, 10000, 40000, 80000):
    S = patch(s, (n,)); U = F(S); W = F(w * (1 - S))
    a, b = abs(W + U), abs(W - U)
    print("s = %d: magnitudes %.3f, intensities %.3f, square root of the bound %.3f, sqrt(10 sqrt(n)/s) %.3f"
          % (s, np.linalg.norm(a - b) / (2 * np.sqrt(s)), np.linalg.norm(a * a - b * b) / (2 * np.sqrt(s)),
             np.sqrt(np.minimum(1, abs(U) ** 2).sum() / s), np.sqrt(10 * np.sqrt(n) / s)))
x = np.linspace(0, .25, 200001)[:-1]
check(((np.sqrt(.5 - 2 * x) - 2 * x) / (1 + 2 * x) >= 1 / np.sqrt(2) - 6 * x - 1e-15)[x < .118].all())
