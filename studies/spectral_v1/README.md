# How the spectral settings v1 were chosen

Scripts behind [`docs/spectral_v1.md`](../../docs/spectral_v1.md). Run from the repository root
(about 30 s for each test set and 10 min for each fit pass on 12 workers):

```bash
mkdir -p out
uv run python studies/spectral_v1/make_set.py out/low.npz 0.002      # test spectra, sigma_ou 0.002
uv run python studies/spectral_v1/make_set.py out/high.npz 0.01      # and 0.01
uv run python studies/spectral_v1/fits.py out/low.npz out/fits_low.parquet
uv run python studies/spectral_v1/fits.py out/high.npz out/fits_high.parquet
uv run python studies/spectral_v1/evaluate.py out low
uv run python studies/spectral_v1/evaluate.py out high
uv run python studies/spectral_v1/synth.py out/synth.parquet studies/spectral_v1
```

`make_set.py` downloads the D1 atlas (`atlas.load()`), draws 720 valid points (30 per regime and
tau_inh level), and simulates 3 seeds × 10 s of the LFP proxy for each, plus the same point with
c_inhexc × 0.8 and c_excinh × 0.8. The known frequency is the noise-free limit-cycle frequency for
oscillations and the eigenvalue resonance for fixed points (Q = π f / decay rate).
