# Programs for "Stability and uniqueness for sparse phase defects in a single coded diffraction pattern"

Python 3 with NumPy. The recorded run used Python 3.13.5 and NumPy 2.5.3. No network access and no input files are needed.
Each script uses one thread and fixed seeds. The last digits can depend on the numerical library.

~~~sh
python3 -B size.py       # about four minutes
python3 -B unique.py
python3 -B check.py
python3 -B windows.py
python3 -B oversample.py
python3 -B magnitude.py
~~~

`RUN.txt` contains the complete output of the six scripts.

| File | Content |
|---|---|
| `size.py` | Builds the pair of samples of Section 3 on cyclic grids of prime length for a random phase mask, checks the number of defects, and evaluates the ratio by the FFT. Writes `size.csv` and `ratio.dat`. |
| `size.csv` | One row per point of Figure 3: n, s/n^(2/3), s, patch size t, block length b, larger number of defects of the two samples, ratio, and ratio times s^(3/2)/n. The last row is the example of the introduction. |
| `ratio.dat` | The ratios of `size.csv` in the form read by the LaTeX source of Figure 3. |
| `unique.py` | Proposition 3: the rank bound and the dimension count of Appendix B at small prime lengths. Proposition 4: pairs of samples with equal patterns on two-dimensional grids, including 1024 x 1024. |
| `check.py` | Figure 1 by a direct sum over 16 pixels, the chirp computation of Section 2.4, and the estimates of Sections 4.3 to 4.6 on explicit small samples. |
| `windows.py` | Lemmas 6 and 8, equations (8) and (9) and the bounds of Section 3.4 on five small groups; the events used in the supplementary material. |
| `oversample.py` | The remark on oversampled patterns in Section 5: the split into ordinary patterns, equation (9) for the longer transform, and the ratio of explicit pairs. |
| `magnitude.py` | Proposition 5 and Appendix C: the mean over all characters for the pair without common changes, the kernel of the quadratic form of the chirp, a search for pairs with a small ratio for the chirp, and the example with 10 000 defects in Section 2.4. |

Every value in `size.csv` is the ratio of one explicit pair. It is therefore an upper bound for the stability ratio of the mask, not an estimate of it.
The program replaces the entries of a block that are most aligned with the block sum. The proof only shows that suitable entries exist, and its constants are larger.
Lines of the output that contain REJECT are controls in which a modified statement has to fail. The checks do not replace the proofs.
