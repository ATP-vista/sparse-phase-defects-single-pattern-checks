"""The pair of samples of Section 3, computed at practical sizes. Python 3 + NumPy.

For a cyclic grid of prime length n and a random phase mask w, the program builds
two samples f, g with at most s defects each, as in Section 3: opposite
signs on an interval S of t pixels, and phase changes common to both samples that
make the illuminated field sum to zero on consecutive blocks of b pixels. It then
evaluates ||I_w(f)-I_w(g)|| / ||f-g|| directly with the FFT. This ratio is an
upper bound on R_s(w). Nothing here is an estimate of R_s(w) from below.

One difference from the proof: in each block the replaced entries are the ones
most aligned with the block sum, instead of entries whose existence follows from
an average. This needs about half as many common changes.

Usage: python3 -B size.py     writes size.csv and ratio.dat and prints the rows
(about four minutes on one core)
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import csv
import sys
import numpy as np

SEED = 281227
LENGTHS = (10007, 100003, 1000003)
SCALES = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)
CHARACTERS = {10007: 24, 100003: 12, 1000003: 6}    # characters tried for each t


def is_prime(n):
    return n > 1 and all(n % q for q in range(2, int(n**0.5) + 1))


def units_with_sum(target, k):
    """k >= 2 unit numbers with the given sum, |target| <= k."""
    phi, a = np.angle(target), abs(target)
    out = []
    if k % 2:
        out.append(np.exp(1j * phi))
        a -= 1
    pairs = k // 2
    alpha = np.arccos(np.clip(a / (2 * pairs), -1, 1))
    out += [np.exp(1j * (phi + alpha)), np.exp(1j * (phi - alpha))] * pairs
    return np.array(out)


def balance(blocks):
    """Make every row of a complex unit-modulus array sum to zero. Returns the
    new array and the number of replaced entries per row."""
    total = blocks.sum(axis=1)
    aligned = np.argsort(-(blocks * np.conj(total)[:, None]).real, axis=1, kind="stable")
    ordered = np.take_along_axis(blocks, aligned, axis=1)
    left = np.abs(total[:, None] - np.cumsum(ordered, axis=1))
    k = np.arange(1, blocks.shape[1] + 1)
    good = left <= k
    good[:, 0] = False
    count = np.argmax(good, axis=1) + 1
    if not good.any(axis=1).all():
        raise RuntimeError("a block cannot be balanced")
    new = blocks.copy()
    for i, m in enumerate(count):
        J = aligned[i, :m]
        new[i, J] = units_with_sum(blocks[i, J].sum() - total[i], m)
    if np.max(np.abs(new.sum(axis=1))) > 1e-8:
        raise RuntimeError("balancing failed")
    return new, count


def common_field(w, freq, t, b):
    """z of Section 3: zero on S = {0,...,t-1}, balanced blocks elsewhere."""
    n = len(w)
    x = np.arange(n)
    chi = np.exp(2j * np.pi * ((freq * x) % n) / n)
    z = np.conj(chi) * w
    z[:t] = 0
    rest = n - t
    m = rest // b
    if m == 0:
        return None
    main = (m - 1) * b
    cost = 0
    if m > 1:
        new, count = balance(z[t:t + main].reshape(m - 1, b))
        z[t:t + main] = new.ravel()
        cost += int(count.sum())
    new, count = balance(z[t + main:].reshape(1, -1))
    z[t + main:] = new.ravel()
    cost += int(count.sum())
    return chi, z, t + cost


def ratio(w, chi, z, t):
    """Build f and g, check the constraints, and return ratio and defect counts."""
    n = len(w)
    patch = np.zeros(n)
    patch[:t] = 1
    x, y = chi * (z + patch), chi * (z - patch)
    f, g = x / w, y / w
    if max(np.max(abs(abs(f) - 1)), np.max(abs(abs(g) - 1))) > 1e-9:
        raise RuntimeError("not a phase object")
    defects = max(np.count_nonzero(abs(f - 1) > 1e-9), np.count_nonzero(abs(g - 1) > 1e-9))
    diff = abs(np.fft.fft(x, norm="ortho"))**2 - abs(np.fft.fft(y, norm="ortho"))**2
    dist = np.linalg.norm(f - g)
    if abs(dist - 2 * np.sqrt(t)) > 1e-6 * dist:
        raise RuntimeError("wrong distance")
    return np.linalg.norm(diff) / dist, defects


def best_pair(w, s, rng):
    """Search t on a coarse grid; for each t take the smallest block size that
    keeps the defect count within s, and try several characters."""
    n = len(w)
    best = None
    for share in (0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7):
        t = int(share * s)
        if t < 1:
            continue
        lo, hi = 4, (n - t) // 2           # number of defects falls as b grows
        freq = int(rng.integers(n))
        while lo < hi:
            mid = (lo + hi) // 2
            if common_field(w, freq, t, mid)[2] <= s:
                hi = mid
            else:
                lo = mid + 1
        for trial in range(CHARACTERS[n]):
            made = common_field(w, int(rng.integers(n)), t, lo)
            if made is None or made[2] > s:
                continue
            chi, z, _ = made
            value, defects = ratio(w, chi, z, t)
            if defects > s:
                raise RuntimeError("budget exceeded")
            if best is None or value < best[0]:
                best = (value, t, lo, defects)
    return best


def main():
    rows = []
    for n in LENGTHS:
        if not is_prime(n):
            raise RuntimeError("length must be prime")
        rng = np.random.default_rng([SEED, n])
        w = np.exp(2j * np.pi * rng.random(n))
        for scale in SCALES:
            s = int(round(scale * n**(2 / 3)))
            found = best_pair(w, s, rng)
            if found is None:
                raise RuntimeError("no pair found")
            value, t, b, defects = found
            rows.append([n, scale, s, t, b, defects, f"{value:.4f}",
                         f"{value * s**1.5 / n:.3f}"])
            print(*rows[-1], flush=True)
    with open("size.csv", "w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["n", "s_over_n23", "s", "t", "b", "defects", "ratio", "ratio_times_s32_over_n"])
        writer.writerows(rows)
    with open("ratio.dat", "w") as out:
        out.write("scale " + " ".join(f"n{n}" for n in LENGTHS) + "\n")
        for scale in SCALES:
            out.write(f"{scale} " + " ".join(r[6] for r in rows if r[1] == scale) + "\n")
    constants = [float(r[7]) for r in rows]
    print("ratio * s^(3/2) / n lies between", min(constants), "and", max(constants))


if __name__ == "__main__":
    print("Python", sys.version.split()[0], "NumPy", np.__version__, "seed", SEED)
    main()
