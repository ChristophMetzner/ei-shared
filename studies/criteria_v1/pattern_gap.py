"""Why the ALN alpha envelope-FC pattern differs from SL's (decision 2026-12-19).

Step 1 (`build`): the alpha orthogonalised AEC matrices (and alpha power per region) of
- ALN, pa_damped_wider at 20 m/s, 0.95 x noise-free threshold, held: sigma_ou 0.01 and 0.005,
  MEG proxies 'rate' and 'syn_abs';
- driven SL with regional differences (confirm_sl_het.py), posterior-anterior gradient, 0.95 x
  k_crit, frequency draws (het_seed) 1 and 4;
238 s each (the MEG length), saved to one npz outside the repository.

Step 2 (`analyse`): edge-wise comparison with the reference pattern and with candidate
explanations (structural coupling, fibre length, the regional gradient, alpha power, homotopic
pairs). Results print to the terminal only: they involve the reference pattern.

Step 3 (`mechanism`, model-side only): for ALN (rate-held, syn_abs proxy, sigma_ou 0.01) and the
two SL points, 8-12 Hz phase locking, phase lag and raw vs orthogonalised AEC among posterior
regions (g >= 0.75), and for ALN the posterior coherence in 1 Hz bins.

usage: python studies/criteria_v1/pattern_gap.py build <targets.json> <kcrit_20.json> <out.npz>
       python studies/criteria_v1/pattern_gap.py analyse <targets.json> <out.npz>
       python studies/criteria_v1/pattern_gap.py mechanism <kcrit_20.json>
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

MEG_S = 238.0
ALN = (("aln_s010", 0.01), ("aln_s005", 0.005))
SL = (("sl_h1", 1), ("sl_h4", 4))


def _aec(meg: np.ndarray, band: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    import aln_score as asc
    from scipy.signal import welch

    from ei_shared import envelope_fc

    meg = meg - meg.mean(axis=1, keepdims=True)
    fc = envelope_fc.band_aec(meg, asc.FS_OUT, {"alpha": band})
    f, p = welch(meg, fs=asc.FS_OUT, nperseg=4000, axis=1)
    sel = (f >= band[0]) & (f <= band[1])
    return fc["alpha"]["orth"], p[:, sel].mean(axis=1) / p[:, (f >= 1) & (f <= 45)].mean(axis=1)


def aln_run(name: str, sigma: float, kc: float, band: tuple[float, float]) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import aln_network as an
    import aln_score as asc
    import scan_aln_gradient as sg

    node, c = sg.node_for("pa_damped_wider"), 0.95 * kc
    offset, _ = an.hold(c, 20.0, node)
    e, s = asc.simulate(node, c, 20.0, offset, sigma, 1, MEG_S, syn_s=MEG_S)
    out = {}
    for proxy, x in (
        ("rate", e.astype(float)),
        ("syn_abs", s[0].astype(float) - s[1].astype(float)),
    ):
        out[f"{name}_{proxy}_aec"], out[f"{name}_{proxy}_pow"] = _aec(x, band)
    return out


def sl_run(name: str, het_seed: int, band: tuple[float, float]) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import stuart_landau as sl

    p = {"a": -5.0, "f_node": 10.0, "gradient": "pa", "da": 15.0, "sigma_f": 1.0}
    p |= {"het_seed": het_seed, "md_ms": 3.0, "coupling": "driven", "beta": 0.001}
    a, f = sl.node_arrays(p)
    kc, _ = sl.k_crit(a, f, p["md_ms"], tol=0.002)
    z = sl.simulate(a, f, 0.95 * kc, p["md_ms"], p["beta"], MEG_S, 1, coupling="driven")
    aec, pw = _aec(np.real(z), band)
    return {f"{name}_aec": aec, f"{name}_pow": pw, f"{name}_freq": f, f"{name}_damp": a}


def build(targets: str, kcrit: str, out: Path) -> None:
    t = json.loads(Path(targets).read_text())
    band = tuple(t["f2"]["bands_hz"]["alpha"])
    kc = json.loads(Path(kcrit).read_text())["pa_damped_wider"]
    jobs = [delayed(aln_run)(n, s, kc, band) for n, s in ALN]
    jobs += [delayed(sl_run)(n, h, band) for n, h in SL]
    res = {}
    for r in Parallel(n_jobs=4)(jobs):
        res |= r
    np.savez(out, **res)
    print(sorted(res))


def _r(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def _partial(y: np.ndarray, x: np.ndarray, covars: list[np.ndarray]) -> float:
    z = np.column_stack([np.ones(len(y)), *covars])
    ry = y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
    rx = x - z @ np.linalg.lstsq(z, x, rcond=None)[0]
    return _r(ry, rx)


def analyse(targets: str, npz: str) -> None:

    import linear_score as ls

    et = ls.et
    import stuart_landau as sl
    from neurolib.utils.loadData import Dataset

    t = json.loads(Path(targets).read_text())
    iu = ls.IU
    tgt = np.array(t["f2"]["bands"]["alpha"]["orth"]["group_upper"])
    d = np.load(npz, allow_pickle=False)
    ds = Dataset("hcp")
    cmat, dist = np.asarray(ds.Cmat), np.asarray(ds.Dmat)
    g = sl.gradient("pa")
    names = et.regions()["name"].to_numpy()
    base = np.array([n.rsplit("_", 1)[0] for n in names])
    homo = (base[:, None] == base[None, :])[iu]
    pred = {
        "log SC": np.log10(cmat[iu] + 1e-6),
        "fibre length": dist[iu],
        "g_i + g_j (posterior)": (g[:, None] + g[None, :])[iu],
        "|g_i - g_j|": np.abs(g[:, None] - g[None, :])[iu],
        "homotopic": homo.astype(float),
    }
    models = [k[:-4] for k in d.files if k.endswith("_aec")]

    def strength(v: np.ndarray) -> np.ndarray:
        m = np.zeros((80, 80))
        m[iu] = v
        m = m + m.T
        return m.sum(1) / 79

    print("\n== edge pattern vs reference, and between models")
    for m in models:
        v = d[m + "_aec"][iu]
        print(f"{m:22s} r(ref) {_r(v, tgt):.3f}   mean {v.mean():.3f}")
    print("model x model:")
    for a in models:
        print(
            f"  {a:20s}",
            " ".join(f"{_r(d[a + '_aec'][iu], d[b + '_aec'][iu]):.2f}" for b in models),
        )

    print("\n== edge-wise correlation with candidate explanations")
    cols = ["reference", *models]
    vals = {"reference": tgt} | {m: d[m + "_aec"][iu] for m in models}
    print(f"{'':24s}" + "".join(f"{c[:14]:>15s}" for c in cols))
    for k, x in pred.items():
        print(f"{k:24s}" + "".join(f"{_r(vals[c], x):15.3f}" for c in cols))
    for m in models:
        pp = np.sqrt(np.outer(d[m + "_pow"], d[m + "_pow"]))[iu]
        print(
            f"{'power product (' + m[:6] + ')':24s}{_r(tgt, pp):15.3f}  own: {_r(vals[m], pp):.3f}"
        )

    print("\n== node strength (mean AEC per region)")
    st = strength(tgt)
    for m in models:
        sm = strength(vals[m])
        print(f"{m:22s} r(strength, ref) {_r(sm, st):.3f}   r(strength, g) {_r(sm, g):.3f}")
    print(f"{'reference':22s} r(strength, g) {_r(st, g):.3f}")

    print("\n== reference explained by a model beyond structure (partial r | log SC, length)")
    cov = [pred["log SC"], pred["fibre length"]]
    print(f"{'reference ~ log SC + length (R)':40s}", end="")
    z = np.column_stack([np.ones(len(tgt)), *cov])
    fit = z @ np.linalg.lstsq(z, tgt, rcond=None)[0]
    print(f"{_r(tgt, fit):.3f}")
    for m in models:
        print(f"  {m:22s} partial r {_partial(tgt, vals[m], cov):.3f}")

    print("\n== edge classes: mean z-scored AEC (reference vs models)")
    occ = et.region_sets()["occipital"]
    post = g >= 0.75
    ant = g <= 0.25
    cls = {
        "homotopic": homo,
        "posterior-posterior": (post[:, None] & post[None, :])[iu],
        "posterior-anterior": ((post[:, None] & ant[None, :]) | (ant[:, None] & post[None, :]))[iu],
        "anterior-anterior": (ant[:, None] & ant[None, :])[iu],
        "occipital-any": (occ[:, None] | occ[None, :])[iu],
        "long (> 100 mm)": dist[iu] > 100,
        "strong SC (top 10 %)": cmat[iu] >= np.quantile(cmat[iu], 0.9),
    }
    zs = {c: (v - v.mean()) / v.std() for c, v in vals.items()}
    print(f"{'':24s}" + "".join(f"{c[:14]:>15s}" for c in cols))
    for k, sel in cls.items():
        print(f"{k + f' ({sel.sum()})':24s}" + "".join(f"{zs[c][sel].mean():15.2f}" for c in cols))


def _posterior_sync(x: np.ndarray) -> dict:
    import stuart_landau as sl
    from scipy.signal import butter, hilbert, sosfiltfilt

    from ei_shared import envelope_fc

    x = x - x.mean(axis=1, keepdims=True)
    post = sl.gradient("pa") >= 0.75
    iu = np.triu_indices(len(x), 1)
    pp = (post[:, None] & post[None, :])[iu]
    fc = envelope_fc.band_aec(x, 1000.0, {"a": (8.0, 12.0)})["a"]
    out = {}
    for kind in ("orth", "raw"):
        v = fc[kind][iu]
        out[f"{kind}_mean_pp"] = float(v[pp].mean())
        out[f"{kind}_z_pp"] = float(((v - v.mean()) / v.std())[pp].mean())
    sos = butter(4, (8.0, 12.0), btype="bandpass", fs=1000.0, output="sos")
    a = hilbert(sosfiltfilt(sos, x, axis=1), axis=1)
    ph = a / np.abs(a)
    cross = (ph @ ph.conj().T) / x.shape[1]
    out["plv_pp"] = float(np.abs(cross)[iu][pp].mean())
    out["lag_deg_pp"] = float(np.degrees(np.median(np.abs(np.angle(cross))[iu][pp])))
    return out


def _mech(which: str, kc: float) -> tuple[str, dict]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import stuart_landau as sl

    if which == "aln":
        import aln_network as an
        import aln_score as asc
        import scan_aln_gradient as sg
        from scipy.signal import csd, welch

        node, c = sg.node_for("pa_damped_wider"), 0.95 * kc
        offset, _ = an.hold(c, 20.0, node)
        _, s = asc.simulate(node, c, 20.0, offset, 0.01, 1, MEG_S, syn_s=MEG_S)
        x = s[0].astype(float) - s[1].astype(float)
        out = _posterior_sync(x)
        x = x - x.mean(axis=1, keepdims=True)
        post = np.flatnonzero(sl.gradient("pa") >= 0.75)
        f, p = welch(x, fs=1000.0, nperseg=8000, axis=1)
        pairs = [(i, j) for k, i in enumerate(post) for j in post[k + 1 :]]
        coh = []
        for i, j in pairs[::3]:
            coh.append(np.abs(csd(x[i], x[j], fs=1000.0, nperseg=8000)[1]) / np.sqrt(p[i] * p[j]))
        coh = np.mean(coh, axis=0)
        for lo in range(7, 13):
            b = (f >= lo) & (f < lo + 1)
            out[f"coh_{lo}_{lo + 1}Hz"] = float(coh[b].mean())
            out[f"pow_{lo}_{lo + 1}Hz_rel"] = float(
                p[post][:, b].mean() / p[post][:, (f >= 8) & (f < 13)].mean()
            )
        return which, out
    h = int(which[-1])
    p = {"a": -5.0, "f_node": 10.0, "gradient": "pa", "da": 15.0, "sigma_f": 1.0, "het_seed": h}
    a, f = sl.node_arrays(p)
    k_c, _ = sl.k_crit(a, f, 3.0, tol=0.002)
    z = sl.simulate(a, f, 0.95 * k_c, 3.0, 0.001, MEG_S, 1, coupling="driven")
    return which, _posterior_sync(np.real(z))


def mechanism(kcrit: str) -> None:
    kc = json.loads(Path(kcrit).read_text())["pa_damped_wider"]
    for which, out in Parallel(n_jobs=3)(delayed(_mech)(w, kc) for w in ("aln", "sl_h1", "sl_h4")):
        print(which, {k: round(v, 3) for k, v in out.items()})


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "build":
        out = Path(sys.argv[4]).resolve()
        if Path(__file__).resolve().parents[2] in out.parents:
            raise SystemExit("write results outside the repository")
        build(sys.argv[2], sys.argv[3], out)
    elif mode == "analyse":
        analyse(sys.argv[2], sys.argv[3])
    else:
        mechanism(sys.argv[2])
