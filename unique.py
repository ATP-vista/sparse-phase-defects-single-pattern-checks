"""Finite checks for Propositions 3 and 4 (uniqueness). Python 3 + NumPy."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
from math import floor, sqrt
import sys
import numpy as np
from size import balance

if not __debug__:
    raise RuntimeError("run with assertions enabled")
rng = np.random.default_rng(281228)


def intensity(x):
    return abs(np.fft.fftn(x, norm="ortho"))**2


def subgroup_pair(shape, step, tries):
    """Proposition 4 on Z_a x Z_b. H consists of the points whose first coordinate
    is a multiple of step. Every other coset of H is balanced; the samples have
    opposite signs of one character on H. Returns the least number of defects."""
    a, b = shape
    n, t = a * b, (a // step) * b
    limit = floor(t + (n / t - 1) * (sqrt(t) + 2))
    w = np.exp(2j * np.pi * rng.random(shape))
    x, y = np.arange(a)[:, None], np.arange(b)[None, :]
    best = None
    for _ in range(tries):
        chi = np.exp(2j * np.pi * (int(rng.integers(a)) * x / a + int(rng.integers(b)) * y / b))
        cosets = (np.conj(chi) * w).reshape(a // step, step, b).transpose(1, 0, 2).reshape(step, t)
        z = np.zeros_like(cosets)
        z[1:], count = balance(cosets[1:])
        if best is None or t + count.sum() < best[0]:
            best = (int(t + count.sum()), chi, z)
    defects, chi, z = best
    patch = np.zeros((step, t))
    patch[0] = 1

    def unfold(v):
        return v.reshape(step, a // step, b).transpose(1, 0, 2).reshape(shape)
    f = chi * unfold(z + patch) / w
    g = chi * unfold(z - patch) / w
    assert np.max(abs(abs(f) - 1)) < 1e-9 and np.max(abs(abs(g) - 1)) < 1e-9
    assert np.count_nonzero(abs(f - 1) > 1e-9) <= defects
    assert np.count_nonzero(abs(g - 1) > 1e-9) <= defects
    assert abs(np.linalg.norm(f - g) - 2 * sqrt(t)) < 1e-6
    gap = np.linalg.norm(intensity(w * f) - intensity(w * g)) / (2 * sqrt(t))
    assert gap < 1e-9 and defects <= limit
    print(f"grid {a}x{b}, |H|={t}: two samples with at most {defects} defects, ratio {gap:.1e};"
          f" Proposition 4 allows {limit}")
    return defects


def rank_count():
    """Two facts used for Proposition 3 at prime length: dim V = |U|+|Omega|-n,
    and the q real equations have rank at least q - dim V."""
    tested = tight = 0
    for n in (7, 11, 13, 17):
        F = np.fft.fft(np.eye(n), norm="ortho")
        for _ in range(400):
            t = int(rng.integers(1, n + 1))
            q = int(rng.integers(n + 1 - t, n + 1))
            U = np.sort(rng.choice(n, t, replace=False))
            Om = np.sort(rng.choice(n, q, replace=False))
            off = np.setdiff1d(np.arange(n), Om)
            k = t + q - n
            M = F[np.ix_(off, U)]
            if n > q:
                assert np.linalg.matrix_rank(M, tol=1e-9) == n - q
            basis = np.linalg.svd(M)[2][n - q:].conj().T if n > q else np.eye(t)
            assert basis.shape[1] == k >= 1
            d = np.zeros(n, complex)
            d[U] = basis @ (rng.normal(size=k) + 1j * rng.normal(size=k))
            D = (F @ d)[Om]
            assert min(abs(D)) > 1e-9
            rest = np.setdiff1d(np.arange(n), U)
            if not len(rest):
                continue
            row = np.conj(D)[:, None] * F[np.ix_(Om, rest)]
            real = np.hstack([row.real, -row.imag])
            rank = np.linalg.matrix_rank(real, tol=1e-9)
            assert rank >= q - k
            tested += 1
            tight += rank == q - k
    print(f"prime lengths 7, 11, 13, 17: rank bound holds in {tested} cases, with equality in {tight}")
    # The dimension count itself, over all possible sizes: total < n iff 6 s < n.
    for n in (7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61):
        for s in range(1, (n + 1) // 2):
            worst = max(2 * (t + q - n) + n - t - (q - (t + q - n)) / 2 + j
                        for j in range(s + 1) for t in range(1, 2 * s - j + 1)
                        for q in range(max(1, n + 1 - t), n + 1))
            assert worst <= 3 * s + n / 2
            assert (6 * s < n) <= (worst < n)
    print("dimension count is below n whenever 6s < n, for all primes from 7 to 61")


def smallest_case():
    """n = 7, s = 1. Smallest ratio over a grid of pairs for one random mask.
    A numerical illustration only."""
    n, m = 7, 180
    w = np.exp(2j * np.pi * rng.random(n))
    F = np.fft.fft(np.eye(n), norm="ortho")
    angle = 2 * np.pi * np.arange(m) / m
    shift = np.exp(1j * angle) - 1
    base = F @ w
    column = F * w
    low = np.inf
    for i in range(n):
        I = abs(base[:, None] + column[:, [i]] * shift)**2
        for j in range(i, n):
            J = abs(base[:, None] + column[:, [j]] * shift)**2
            num = np.linalg.norm(I[:, :, None] - J[:, None, :], axis=0)
            if i == j:
                den = abs(shift[:, None] - shift[None, :])
            else:
                den = np.sqrt(abs(shift[:, None])**2 + abs(shift[None, :])**2)
            ok = den > 1e-12
            low = min(low, np.min(num[ok] / den[ok]))
    print(f"n=7, s=1, one random mask: smallest ratio on the grid {low:.4f}")
    assert low > 0.01


if __name__ == "__main__":
    print("Python", sys.version.split()[0], "NumPy", np.__version__, "seed 281228")
    rank_count()
    smallest_case()
    subgroup_pair((8, 64), 8, 8)
    subgroup_pair((64, 64), 16, 8)
    for step in (128, 256):
        subgroup_pair((1024, 1024), step, 4)
