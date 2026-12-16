"""Synthetic signals with known aperiodic exponent, knee and peak, through the same Welch."""

import itertools
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import welch

sys.path.insert(0, sys.argv[2])
from fits import SETTINGS, fit  # noqa: E402

FS, DUR = 1000.0, 20.0


def signal(chi, fknee, peak, seed):
    rng = np.random.default_rng(seed)
    n = int(FS * DUR)
    f = np.fft.rfftfreq(n, 1 / FS)
    f[0] = f[1]
    knee = fknee**chi
    S = 1.0 / (knee + f**chi)
    if peak:
        S = S * (1 + 3.0 * np.exp(-0.5 * ((f - peak) / 2.0) ** 2))
    X = np.sqrt(S) * (rng.normal(size=f.size) + 1j * rng.normal(size=f.size))
    x = np.fft.irfft(X, n)
    return welch(x, fs=FS, nperseg=int(2 * FS))


def job(chi, fknee, peak, seed):
    f, p = signal(chi, fknee, peak, seed)
    return [
        dict(chi=chi, fknee=fknee, peak=peak, seed=seed, setting=n, **fit(f, p, m, r))
        for n, (m, r) in SETTINGS.items()
    ]


grid = list(itertools.product([1.0, 1.5, 2.0, 3.0], [0.0, 10.0, 30.0], [0, 10, 40], range(3)))
res = Parallel(n_jobs=2)(delayed(job)(*g) for g in grid)
pd.DataFrame([r for rs in res for r in rs]).to_parquet(sys.argv[1])
print(len(grid), "signals")
