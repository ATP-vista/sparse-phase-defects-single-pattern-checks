"""Oversampled patterns (last section of the paper). Python 3 + NumPy.

The n pixels 0,...,n-1 of a cyclic grid are extended by zeros to Z_N with N = kappa*n,
and the pattern is recorded at all N frequencies. The program checks that
(a) this pattern consists of kappa patterns of ordinary size, for the masks
    w_j exp(-2 pi i j r/N), so that the squared ratio is the average of theirs,
(b) the pair of Section 3 with a character of Z_N has a ratio of order n/s^(3/2)
    also for the finer pattern, and equation (9) holds for the translates in Z_N,
(c) without the common changes the ratio stays large (control).
"""
from size import balance          # also restricts NumPy to one thread
import sys
import numpy as np

if not __debug__:
    raise RuntimeError("run with assertions enabled")
rng = np.random.default_rng(281229)


def pattern(x, N):
    """|sum_j x_j exp(-2 pi i j xi/N)|^2 / n for all xi in Z_N."""
    return abs(np.fft.fft(x, N))**2 / len(x)


def common_field(w, freq, t, b, N, change=True):
    n = len(w)
    chi = np.exp(2j*np.pi*((freq*np.arange(n)) % N)/N)
    z = np.conj(chi)*w
    z[:t] = 0
    cost = 0
    if change:
        cut = t + ((n - t)//b - 1)*b
        for lo, hi, width in ((t, cut, b), (cut, n, n - cut)):
            if hi > lo:
                new, count = balance(z[lo:hi].reshape(-1, width))
                z[lo:hi] = new.ravel()
                cost += int(count.sum())
    return chi, z, t + cost


def ratio(w, chi, z, t, kappa):
    n, N = len(w), kappa*len(w)
    patch = (np.arange(n) < t).astype(float)
    x, y = chi*(z + patch), chi*(z - patch)
    f, g = x/w, y/w
    assert max(np.max(abs(abs(f) - 1)), np.max(abs(abs(g) - 1))) < 1e-9
    defects = max(np.count_nonzero(abs(f - 1) > 1e-9), np.count_nonzero(abs(g - 1) > 1e-9))
    square = np.sum((pattern(x, N) - pattern(y, N))**2)/kappa/np.sum(abs(f - g)**2)
    # (a): average over the kappa masks
    parts = []
    for r in range(kappa):
        wr = w*np.exp(-2j*np.pi*((np.arange(n)*r) % N)/N)
        parts.append(np.sum((pattern(wr*f, n) - pattern(wr*g, n))**2)/np.sum(abs(f - g)**2))
    assert abs(np.mean(parts) - square) < 1e-9*max(1, square)
    # (b): equation (9) with the sum over all translates x+S in Z_N
    total = np.concatenate([[0], np.cumsum(np.concatenate([np.zeros(N - n), z, np.zeros(t)]))])
    sums = total[t:t + N] - total[:N]                 # every translate that meets the pixels
    assert square <= 4/(n*t)*np.sum(abs(sums)**2)*(1 + 1e-9)
    return np.sqrt(square), defects


print("Python", sys.version.split()[0], "NumPy", np.__version__, "seed 281229")
for n, kappa in ((10007, 2), (10007, 3), (100003, 2)):
    w = np.exp(2j*np.pi*rng.random(n))
    N = kappa*n
    for scale in (2.0, 4.0, 8.0):
        s = round(scale*n**(2/3))
        t = int(.4*s)
        lo, hi, freq = 4, (n - t)//2, int(rng.integers(N))
        while lo < hi:                                # least block length within the budget
            mid = (lo + hi)//2
            if common_field(w, freq, t, mid, N)[2] <= s:
                hi = mid
            else:
                lo = mid + 1
        best = None
        for _ in range(12):
            chi, z, cost = common_field(w, int(rng.integers(N)), t, lo, N)
            if cost <= s:
                found = ratio(w, chi, z, t, kappa)
                assert found[1] <= s
                best = found if best is None or found < best else best
        chi, z, _ = common_field(w, freq, t, lo, N, change=False)
        control = ratio(w, chi, z, t, kappa)[0]
        assert control > .5
        print(f"n={n} oversampling {kappa}: s={s}, {best[1]} defects, ratio {best[0]:.4f}, "
              f"times s^(3/2)/n {best[0]*s**1.5/n:.3f}. REJECT without common changes, ratio {control:.3f}")
