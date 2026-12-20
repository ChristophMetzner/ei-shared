# ALN instead of Wilson–Cowan? Assessment and a first search for lightly damped nodes

Status: draft, 2026-12-18. Context: docs/control_v2.md, follow-ups 3–4. The driven Stuart–Landau
comparator gives structured envelope FC only with lightly damped nodes (a = −5 /s), and within
the agreed time constants no WC node is lightly damped at alpha. This note checks whether
neurolib's ALN model could replace WC, and drafts a search for lightly damped ALN nodes.

## The model (neurolib 0.6.2, `neurolib.models.aln`)

Mean field of excitatory and inhibitory populations of adaptive exponential integrate-and-fire
neurons (Cakan & Obermayer 2020, PLoS Comput Biol 16:e1007822). Per node: filtered mean inputs
mufe/mufi passed through precomputed transfer functions (rate, mean voltage, effective time
constant as functions of input mean and SD; lookup tables), synaptic gating means and variances
for the four connections (time constants tau_se, tau_si), local delays de (E) and di (I),
an adaptation current (a, b, tauA), OU input noise (sigma_ou, tau_ou). Between regions:
c_gl·Ke_gl·Σ_j C_ij r_E,j(t − d_ij) enters the E population's excitatory synaptic input. Output:
rates in Hz.

## Fit to what the projects need

| Need | ALN | WC (current) |
|---|---|---|
| E and I populations, perturbable E/I coupling | yes: J_ei, J_ie, J_ee, J_ii (mV/ms), PSC sizes, inputs; built for stimulation studies | yes |
| Lightly damped node near an oscillatory boundary | common: pilot finds 13 nodes at −5…0 /s with plausible rates (most 15–30 Hz) | not at alpha within agreed τ |
| Alpha frequency | reachable with long local E delays (8–11 ms); nodes robust to ±10 % changes found at rate_E 1–5 Hz (robust searches) | needs slower τ than agreed |
| Driven (additive) coupling between regions | yes, E→E via synaptic input, with delays | yes |
| Per-node (regional) parameters | inputs only (ext_exc_current per node); J, τ, delays are scalars in neurolib's integrator → needs a fork, as ei_shared.network does for WC | done (ei_shared.network) |
| Linear evaluation (fast search, delayed stability) | no closed form (lookup tables, delays): numerical linearisation or simulation-based measures | ei_shared.control.linear + wc_hopf |
| BOLD | neurolib feeds E rates; same balloon-scaling fix needed (rate relative to rest) | fixed in simulate_score |
| MEG proxy | to be defined from synaptic currents (J·s terms) | ei_shared.signals |
| Speed | single node 16 ms per 3 s simulated; 80-node network not yet timed | fast |

Two points carry over unchanged from the WC findings:
- **The BOLD readout question is model-independent.** ALN BOLD is driven by E's rate; in the
  near-linear regime an oscillatory mode leaves the slow rate fluctuations almost untouched, so
  BOLD FC from a near-critical alpha mode needs an envelope (band-limited power) readout or slow
  fluctuations from elsewhere, as with WC.
- **The held operating point is approximate in ALN.** Network input arrives as a rate into the
  synaptic variables (changing both input mean and variance), so compensating it with a per-node
  current holds the mean only.

## Measuring damping without a Jacobian (`studies/criteria_v1/aln_node.py`)

Per node: two noise-free runs from the same start (3 s to settle), one with a 1 ms pulse of
0.02 mV/ms to E; their difference is E's impulse response (residual drift cancels), fitted from
1 ms after the pulse over 1.5 s with the matrix-pencil method. Reported: the least damped
oscillatory pole at 2–60 Hz carrying ≥ 2 % of the response, and the state (limit cycle if the
unkicked rate still oscillates; bistable if a high start ends elsewhere). Check against the
line width of noise-driven spectra (σ_ou 0.005, 190 s): peak 13.14 vs 13.32 Hz and 18.77 vs
18.74 Hz; full width 1.02 vs 1.47 Hz and 1.38 vs 1.48 Hz (spectrum vs impulse estimate).

## First search (draft, `studies/criteria_v1/search_aln_nodes.py`)

Sobol, 2^13 nodes, adaptation off (a = b = 0), neuron parameters at the lookup-table defaults.
Ranges (neurolib defaults in brackets): mue_ext 0–4 [0.4], mui_ext 0–4 [0.3] mV/ms (the state
space of Cakan & Obermayer 2020); tau_se 1.5–5 [2], tau_si 3–25 [5] ms; de 1–8 [4], di 0.5–8 [2]
ms; J_ee 1–4 [2.43], J_ie 1–4 [2.60], J_ei −6…−1 [−3.3], J_ii −3…−0.5 [−1.64] mV/ms;
σ_e,ext and σ_i,ext 1–3 [1.5] mV/√ms. Hit: fixed point, rate_E 0.5–20 Hz, slowest oscillatory
mode at 7–14 Hz damped less than 15 /s.

Pilot (8,192 nodes, 3 min on 10 cores):
- states: 7,251 fixed points, 777 limit cycles (neurolib's default node is one), 164 bistable;
- most fixed points are implausible: E silent (45 % below 0.5 Hz) or fast (median 25 Hz); 277 at
  0.5–20 Hz, 222 of them with an oscillatory mode;
- lightly damped modes are common near the limit-cycle boundary, mostly in beta:

  | mode frequency | damped < 5 /s | 5–15 /s | 15–25 /s | 25–50 /s | > 50 /s |
  |---|---|---|---|---|---|
  | 7–10 Hz | 0 | 1 | 0 | 2 | 6 |
  | 10–14 Hz | 1 | 2 | 3 | 3 | 8 |
  | 14–20 Hz | 8 | 5 | 3 | 13 | 22 |
  | 20–30 Hz | 3 | 17 | 11 | 17 | 34 |
  | 30–60 Hz | 1 | 5 | 7 | 8 | 39 |

- 4 hits (7.6–13.5 Hz, −4.6 to −13.8 /s, E 1–5 Hz); among modes damped less than 25 /s the
  frequency falls mainly with the local E delay de (Spearman −0.56), then with J_ii (−0.44),
  J_ee (−0.35) and di (−0.22); tau_si hardly matters (−0.07).

## Second search: alpha with local delays up to 12 ms (`search_aln_alpha.py`)

Decision 2026-12-18: local delays de, di may go up to 12 ms. Target node: fixed point, rate_E
1–10 Hz, rate_I 1–60 Hz, slowest oscillatory mode at 9–11 Hz damped 3–8 /s.

- **Sobol, 2^14 nodes** (same ranges, de 1–12, di 0.5–12 ms): 12 nodes meet the pilot's hit
  definition, none the target box (the closest: 10.0 Hz, −4.4 /s, rate_E 0.7 Hz, de 11.6 ms).
  Among modes damped less than 25 /s the frequency again falls mainly with de (Spearman −0.58).
- **Differential evolution**, 3 seeds (12 parameters, population 256 after scipy's Sobol
  initialisation, 60 generations, 15,616 nodes and about 7 min each with one BLAS thread per
  worker): all three reach the target, by different routes:

  | seed | de / di (ms) | tau_se / tau_si (ms) | rate_E / rate_I (Hz) | mode | noise-driven peak, FWHM |
  |---|---|---|---|---|---|
  | 1 | 10.1 / 1.0 | 4.8 / 23.7 | 4.3 / 3.0 | 9.26 Hz, −4.7 /s | 8.75 Hz, 1.25 Hz |
  | 2 | 8.3 / 2.2 | 2.0 / 8.6 | 6.7 / 3.2 | 10.16 Hz, −4.9 /s | 10.00 Hz, 2.75 Hz |
  | 3 | 4.2 / 11.1 | 1.6 / 14.1 | 6.8 / 15.2 | 10.40 Hz, −5.3 /s | 10.25 Hz, 1.25 Hz |

  Seed 3 keeps neurolib's default E delay and gets alpha from a long I delay instead.

## Robustness of the candidates (`check_aln_candidates.py`)

The 3 DE nodes and the 4 best Sobol nodes; each of the 12 parameters changed by ±10 % one at a
time, J_ei scaled by 0.5–1.5, and a noise-driven run (σ_ou 0.01, 60 s).

- **Frequency is robust, damping and state are not.** Under ±10 % changes the DE nodes keep
  their mode at 8.4–12.6 Hz, but 3–10 of the 24 changes push them into a limit cycle and the most
  damping change gives −35…−98 /s. They sit within 10 % (one parameter at a time) of the E–I
  Hopf boundary, with a steep
  damping gradient (tens of 1/s per 10 % change).
- **J_ei**: for the DE nodes 10 % stronger I→E coupling gives a limit cycle, 10 % weaker damps the
  mode to −24…−98 /s (rate_E up to 17 Hz); at ×0.5 rate_E reaches 45–54 Hz. The perturbation range
  the E/I projects need (×0.5–1.5) leaves the lightly damped alpha regime in both directions.
- **One different node** (Sobol 11043: de 11.6, di 6.0 ms, rate_E 0.7 Hz) stays a fixed point under
  all 24 changes (−1.7…−20 /s, 7.6–10.8 Hz), and stronger J_ei keeps it lightly damped at
  10.8–11.5 Hz while rate_E falls; its rate is below the 1 Hz floor of the target.
- Noise-driven spectra agree with the impulse-response modes (peaks within 0.5 Hz).

So lightly damped alpha nodes exist in ALN, but as found here they are fine-tuned: in a network,
coupling input (which shifts both input mean and variance) and regional parameter differences
will move nodes across the boundary unless the operating point is held or the search asks for
robustness.

## Third search: robustness term (`search_aln_robust.py`)

Decision 2026-12-18: ask the search for robustness. Objective = distance to the target box of the
second search + 3 × rob, where rob is the mean over 12 variants (mue_ext, mui_ext, J_ee, J_ie,
J_ei, J_ii each moved down and up; couplings ±5 %, inputs ±5 % but at least ±0.05 mV/ms) of a
penalty in [0, 1]: 1 if the variant is not a fixed point, else its distance to a wider box
(8–12.5 Hz, −15…−1 /s, rate_E 0.5–20 Hz). Variants are measured only when the base distance is
below 1. Differential evolution, 3 seeds, population 64 (20 earlier candidates + Sobol points),
60 generations: 8 min in all.

| seed | de / di (ms) | tau_se / tau_si (ms) | J_ee, J_ie, J_ei, J_ii | rate_E / rate_I (Hz) | mode | 12 variants: damping, frequency |
|---|---|---|---|---|---|---|
| 1 | 10.7 / 2.7 | 4.7 / 5.6 | 2.21, 1.68, −2.71, −1.33 | 1.00 / 3.4 | 11.04 Hz, −7.2 /s | −10.6…−2.4 /s, 10.8–11.7 Hz |
| 2 | 8.3 / 8.1 | 3.3 / 11.3 | 1.02, 1.82, −1.32, −1.11 | 1.15 / 3.3 | 10.14 Hz, −8.6 /s | −15.9…−5.6 /s, 9.3–10.7 Hz |
| 3 | 10.5 / 7.4 | 2.3 / 10.2 | 2.05, 1.99, −2.24, −1.51 | 1.45 / 3.8 | 10.59 Hz, −5.0 /s | −9.6…−2.3 /s, 9.1–10.6 Hz |

All three settle in the low-rate family of Sobol node 11043: rate_E at the 1 Hz floor of the
target, long E delays (8–11 ms), weaker couplings than neurolib's defaults. Robustness and a
low E rate seem to go together here; the search did not find a robust node at higher rates.

Independent check (`check_aln_candidates.py`: all 12 parameters ±10 %, J_ei × 0.5–1.5, noise):

- **All 24 one-at-a-time changes stay fixed points** for all three nodes (second-search nodes:
  3–10 of 24 became limit cycles); 22–23 of 24 stay within 8–12.5 Hz and −15…−1 /s. Exceptions:
  node 1 with J_ii × 1.1 (a 59 Hz mode becomes the least damped one, −11.7 /s), node 2 with
  J_ei × 0.9 or σ_e × 1.1 (−28 and −21 /s), node 3 with J_ei × 0.9 (5.5 Hz, −21 /s).
- **J_ei**: the lightly damped alpha regime now spans about × 1–1.25 (node 1: × 0.9–1.25;
  second search: neither × 0.9 nor × 1.1). Stronger I→E coupling brings the node to the Hopf boundary (× 1.25: −0.4 and
  +0.6 /s for nodes 1 and 3; × 1.5: limit cycle for all); weaker coupling loses the alpha mode and
  raises rate_E (× 0.75: 3–21 Hz; × 0.5: 17–41 Hz). The E/I projects' range × 0.5–1.5 therefore
  crosses regimes: damped high-rate, lightly damped alpha, oscillating.
- Noise-driven spectra: peaks 11.25, 10.25 and 10.25 Hz (modes 11.04, 10.14, 10.59), widths
  2.25, 2.75, 1.25 Hz (from the damping: 2.3, 2.7, 1.6 Hz); rate_E SD 0.13–0.23 Hz at σ_ou 0.01.

## Higher rate floors (`ALN_RATE_E_MIN=2` and `3`)

Decision 2026-12-18: test whether robustness needs rate_E ≈ 1 Hz. Same robust search with the
rate_E floor of the target at 2 and 3 Hz (initial population adds the six earlier DE nodes);
3 seeds each, 8.5 min per floor. All six results keep all 12 search variants inside the wide box.

| node | de / di (ms) | mue / mui (mV/ms) | J_ee, J_ie, J_ei, J_ii | rate_E / rate_I (Hz) | mode | ±10 %: fixed / in box (of 24) |
|---|---|---|---|---|---|---|
| 2 Hz s1 | 9.1 / 2.8 | 0.54 / 0.50 | 2.70, 2.95, −2.41, −1.32 | 2.10 / 7.9 | 11.09 Hz, −4.7 /s | 24 / 21 |
| 2 Hz s2 | 10.3 / 4.8 | 0.51 / 0.39 | 2.42, 1.42, −2.56, −1.29 | 2.30 / 2.8 | 9.73 Hz, −6.0 /s | 24 / 20 |
| 2 Hz s3 | 10.9 / 8.5 | 0.70 / 0.65 | 1.53, 2.47, −1.77, −1.55 | 1.99 / 3.1 | 9.56 Hz, −8.8 /s | 24 / 22 |
| 3 Hz s1 | 10.4 / 0.9 | 0.06 / 0.11 | 2.31, 1.92, −4.11, −2.03 | 3.62 / 1.3 | 10.85 Hz, −5.5 /s | 22 / 21 |
| 3 Hz s2 | 8.9 / 0.7 | 0.11 / 0.27 | 3.32, 1.82, −4.37, −1.71 | 3.82 / 1.6 | 9.77 Hz, −5.3 /s | 24 / 24 |
| 3 Hz s3 | 10.7 / 0.9 | 0.07 / 0.14 | 3.18, 2.23, −3.34, −1.86 | 4.95 / 2.0 | 10.14 Hz, −7.3 /s | 23 / 20 |

("in box": fixed point at 8–12.5 Hz damped −15…−1 /s.)

- **Robustness does not need rate_E ≈ 1 Hz.** At the 3 Hz floor the search finds a second family:
  near-zero mean external input (fluctuation-driven, σ_e,ext 2.5–2.9), a short I delay
  (0.7–0.9 ms), strong I→E coupling (J_ei −3.3…−4.4), long E delay (8.9–10.7 ms) and
  **rate_I below rate_E** (1.3–2.0 vs 3.6–5.0 Hz). Node 3 Hz s2 passes all 24 changes inside
  the box, the best of all nodes so far; 3 Hz s1 and s3 have 1–2 limit cycles (J_ie × 1.1,
  J_ii × 0.9).
- The 2 Hz nodes are close relatives of the 1 Hz family; each has one or two changes that sit at
  the Hopf boundary (−0.5 and −0.02 /s) or lose alpha (2 Hz s1: J_ei × 0.9 gives rate_E 19 Hz).
- **J_ei** is gentler in the 3 Hz family: for s1 and s2 rate_E stays at 2.9–6.7 Hz over × 0.75–1.5
  (s3: 14 Hz at × 0.75; 1 Hz family: up to 21 Hz), and 3 Hz s2 stays lightly damped alpha from × 0.9 to × 1.25
  (−9.3…−0.7 /s), reaching a limit cycle only at × 1.5.
- Noise-driven peaks lie within 0.4 Hz of the modes for the 3 Hz family and 1 Hz lower for two
  2 Hz nodes (8.75 vs 9.6–9.7 Hz); rate_E SD 0.2–0.6 Hz at σ_ou 0.01.
- Open question: rate_I < rate_E is unusual for cortical interneurons; if that matters, the next
  search should require rate_I ≥ rate_E.

## 3 Hz floor with rate_I ≥ rate_E (`ALN_RATE_E_MIN=3 ALN_RATE_I_GE_E=1`)

Decision 2026-12-18: require interneurons not to fire more slowly than E. The base distance gets
3 · log10(rate_E / rate_I) when rate_I < rate_E (the three 3 Hz nodes above score 1.1–1.4).
Initial population adds all twelve earlier DE nodes; 3 seeds, 9 min.

| node | de / di (ms) | mue / mui (mV/ms) | J_ee, J_ie, J_ei, J_ii | rate_E / rate_I (Hz) | mode | ±10 %: fixed / in box (of 24) |
|---|---|---|---|---|---|---|
| s1 | 9.0 / 1.7 | 0.50 / 0.39 | 2.88, 1.38, −2.89, −0.93 | 2.89 / 5.6 | 10.58 Hz, −6.7 /s | 23 / 18 |
| s2 | 10.4 / 1.7 | 0.54 / 0.32 | 2.51, 1.42, −3.88, −1.55 | 2.99 / 2.5 | 10.19 Hz, −6.6 /s | 23 / 22 |
| s3 | 11.7 / 2.0 | 0.82 / 0.66 | 2.70, 1.37, −3.36, −1.50 | 2.73 / 3.2 | 10.07 Hz, −6.7 /s | 23 / 21 |

- **No node meets both limits exactly**: the search ends at the edge (rate_E 2.7–3.0 Hz; s2 keeps
  rate_I slightly below rate_E). All 12 search variants of each node stay inside the wide box.
- **Robustness drops back**: each node has one ±10 % change that gives a limit cycle (J_ii × 0.9);
  18–22 of 24 changes stay in the box. The lightly damped J_ei window narrows to about × 1–1.1
  (s2: × 0.9–1.1); × 1.25 gives a limit cycle, × 0.9 damps alpha to −12…−23 /s, and at × 0.75
  rate_E rises to 9–31 Hz.
- The family differs from both earlier ones: moderate inputs (0.3–0.8 mV/ms), short I delay
  (1.7–2.0 ms), weak E→I coupling (J_ie ≈ 1.4), long E delay (9–12 ms).
- Noise-driven peaks within 0.4 Hz of the modes; rate_E SD 0.4–0.5 Hz.

**Across all robust searches** (rate_I ≥ rate_E kept): the nodes that stay fixed points under all
24 changes have rate_E 1–2.3 Hz (the 1 Hz family and all three 2 Hz nodes; among these 2 Hz s3,
rate_E 2.0 and rate_I 3.1 Hz, stays lightly damped alpha even at J_ei × 1.5 but loses alpha at
× 0.9); near 3 Hz with
rate_I ≥ rate_E one change in 24 tips each node into a limit cycle. A fully robust node at
rate_E ≥ 3 Hz has so far required rate_I < rate_E.

## Network with the chosen node (`aln_network.py`, `scan_aln_network.py`)

Decision 2026-12-18: node "2 Hz s3" (rate_E 2.0, rate_I 3.1 Hz, 9.56 Hz mode damped 8.8 /s).
Network: neurolib's ALN on its 80-region 'hcp' connectome (Cmat row sums 1.8 on average; fibre
lengths 130 mm on average), all regions identical, coupling c_gl·Ke_gl·Σ_j C_ij r_E,j(t − L_ij/v)
into E (neurolib rescales c_gl internally by tau_se/J_ee, here × 1.14). The slowest network mode
is measured as for the node: noise-free runs with and without a 1 ms pulse along a random spatial
pattern; growth rate from the RMS (over regions) of the difference in 100 ms windows from 0.5 to
3 s after the pulse, frequency from its spectrum (0.4 Hz resolution), participation ratio of its
late spatial pattern. Without coupling this gives −8.84 /s at 9.6 Hz (single node: −8.78 /s,
9.56 Hz).

- **Without a held operating point there is no threshold.** Coupling adds excitatory input, so
  rates rise (c_gl 0.3: rate_E 5.5 Hz on average, 2.4–8.2 Hz) and the nodes become more damped;
  the slowest response stays at about −8 /s and retreats into a few weakly connected regions
  (participation 0.66 → 0.08).
- **Held operating point**: a constant per-region E input offset, found iteratively, keeps every
  region at the isolated node's rate_E (2.0 Hz; 3–6 iterations; offsets down to −0.32 mV/ms at
  c_gl 0.3, against mue_ext 0.70). Network input cannot be cancelled exactly as in WC: it passes
  through the synaptic gating and also changes the input variance, so the rate is held instead.
  With the hold, the network mode loses damping almost linearly with coupling:

  | c_gl | 0 | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 |
  |---|---|---|---|---|---|---|---|
  | 5 m/s (mean delay 26 ms) | −8.8 /s, 9.6 Hz | −6.7, 10.0 | −4.5, 10.4 | −3.0, 10.8 | −1.7, 11.2 | −0.6, 11.2 | limit cycle |
  | 10 m/s (13 ms) | −8.8, 9.6 | −6.8, 10.0 | −4.8, 10.0 | −3.3, 9.6 | −2.0, 9.6 | −0.8, 9.6 | limit cycle |
  | 20 m/s (6.5 ms) | −8.8, 9.6 | −6.6, 10.0 | −4.3, 9.6 | −2.4, 9.2 | −0.7, 8.8 | limit cycle | limit cycle |

  Threshold (linear interpolation): c_gl ≈ 0.28, 0.28 and 0.22 at 5, 10 and 20 m/s, close to
  neurolib's default 0.3. The mode stays at 8.8–11.2 Hz and is global (participation 0.70–0.89):
  with identical regions the network locks into one collective mode, as the homogeneous driven SL
  model did (control_v2 follow-up 2). Structured envelope FC there needed regional differences.

## Region-level parameters: `ei_shared.aln`

Decision 2026-12-18: fork neurolib's ALN integrator. `ei_shared.aln.time_integration(params)` is
a drop-in replacement for neurolib's `timeIntegration` (same parameter dictionary, same outputs)
in which every local parameter may be a scalar or a length-N array: mue/mui_ext_mean,
sigmae/sigmai_ext, sigma_ou, Ke, Ki, de, di, tau_se, tau_si, cee, cie, cei, cii, the four J's, a, b,
EA, tauA. Still network-wide: the neuron parameters (the lookup tables are for one neuron),
tau_ou, c_gl and Ke_gl; neurolib's rescaling of c_gl by tau_se/J_ee uses the receiving region's
values. neurolib's `filter_sigma` and `distr_delay` options (one state shared by all regions)
are refused; both are off by default. The module carries neurolib's MIT notice.

Tests (tests/test_aln.py):
- identical regions reproduce neurolib bit for bit, for neurolib's defaults (noise, coupling) and
  two other settings (adaptation, stronger coupling, external currents and rates, other delays);
  a change of one region's J_ee by 1e-12 is detected;
- uncoupled regions with their own inputs, tau_si, de, di, J_ei and b equal one-region neurolib
  runs bit for bit;
- wrong shapes and the shared-state options are refused.

`aln_network.py` now integrates with the fork, and the rate hold keeps each region at its own
uncoupled rate (one uncoupled run gives every region's rate, two more its gain). Homogeneous
results are unchanged: unheld growth rates identical, held ones within 0.001 /s.

## Regional gradient in J_ei (`scan_aln_gradient.py`)

Decision 2026-12-18: grade J_ei (the I→E coupling), as the damping was graded in the SL model.
The chosen node's alpha mode against J_ei (`aln_node.measure`, noise-free):

| J_ei × | 0.92 | 0.96 | 1.00 | 1.04 | 1.08 | 1.12 | 1.2–1.32 | 1.36–1.6 |
|---|---|---|---|---|---|---|---|---|
| damping (/s) | −29 | −14.6 | −8.8 | −5.5 | −4.1 | −2.6 | −2.6…−3.8 | −5…−9 |
| frequency (Hz) | 5.6 | 8.4 | 9.6 | 10.1 | 10.7 | 10.6 | 11.1–11.6 | 11.4–11.9 |
| rate_E (Hz) | 3.9 | 2.6 | 2.0 | 1.6 | 1.4 | 1.2 | 0.7–0.9 | 0.4–0.7 |

Below × 0.92 the alpha mode is lost (rate_E 7–15 Hz); above × 1.12 the damping no longer falls.
Gradient: J_ei,n = J_ei · (s_lo + (s_hi − s_lo) · g_n), with g_n from the SL study (posterior →
anterior, or the Yeo-7 hierarchy; g = 1 least damped), s_hi = 1.12 and s_lo = 0.96 ("wide",
−15…−2.6 /s, close to the SL gradient of 15 /s) or 1.0 ("narrow", −8.8…−2.6 /s); identical regions
at × 1.12 for comparison. Each region held at its own uncoupled rate (hold error ≤ 0.005 Hz up to
c_gl 0.24); 10 m/s; c_gl 0.02–0.30.

- **Threshold**: c_gl ≈ 0.09–0.12 for all five variants (uniform node × 1.0: 0.28), set by the
  least damped regions; wide and narrow spans barely differ. (A mode decaying slower than about
  0.1 /s is counted as self-sustained, so the boundary is the threshold to within that.)
- **Mode structure** (c_gl 0.02–0.10, below threshold):

  | variant | participation | r(pattern, own gradient) | frequency |
  |---|---|---|---|
  | identical regions × 1.12 | 0.76–0.80 | – (global) | 10.4–10.8 Hz |
  | posterior–anterior, wide | 0.31–0.50 | 0.75–0.84 | 10.8–11.2 Hz |
  | posterior–anterior, narrow | 0.33–0.47 | 0.70–0.79 | 10.8–11.6 Hz |
  | hierarchy, wide | 0.27–0.34 | 0.63–0.75 | 10.8–12.0 Hz |
  | hierarchy, narrow | 0.29–0.37 | 0.63–0.65 | 10.8–11.6 Hz |

  With a gradient the slowest mode is regional and follows the gradient, as in the driven SL
  model with regional differences (participation 0.29–0.48 there); with identical regions it is
  global. The mode sits in upper alpha (10.8–12 Hz), above the SL setting of 10 Hz; s_hi = 1.08
  (10.7 Hz, −4.1 /s) would lower it.

## Noise-driven runs with provisional readouts (`aln_score.py`, `score_aln_gradient.py`)

Decision 2026-12-18: provisional readouts before a current-based MEG proxy. MEG-like signal: each
region's E rate at 1 kHz; BOLD: the balloon model driven by the alpha-band envelope of the E rate
(as SL's BOLD by |z|). Features: `stuart_landau.features`, now shared by both studies (moved out
of `stuart_landau.score`; SL scores unchanged on all 22 features of a test point). Runs: 7.2 s
chunks with `ei_shared.aln`, each continuing from the full state of the previous one (identical
to one uninterrupted run); OU noise σ_ou = 0.01 on every region's inputs (linear regime: alpha
envelope CV 0.51, as for Gaussian noise; rate_E SD 0.22–0.24 Hz at rate_E 1.6–1.8 Hz); regions
held at their uncoupled rates. Thresholds by bisection (`aln_network.threshold`, to 0.002, 10 m/s):
c_gl 0.121 (posterior–anterior wide), 0.109 (narrow), 0.100 (hierarchy wide), 0.098 (narrow);
just above them the noise-free network grows an 11.09 Hz oscillation (+0.05 /s at 1.0×,
+0.2 /s at 1.1×). Scored at 0.9, 0.95, 0.98 and 0.995 × threshold, 600 s each (MEG features on the
first 238 s), 8.5 min per point.

Model-side results (all 16 points):

- **Spectra**: posterior alpha peak in every point, 11.1–11.2 Hz, fitted width 2.3–2.6 Hz;
  occipital/frontal alpha power 1.19 (narrow spans) to 1.50 (wide spans); relative alpha power
  0.75–0.85; aperiodic exponent 1.66–1.71.
- **Almost no envelope or BOLD FC**: mean alpha orthogonalised AEC 0.002–0.004, raw 0.001–0.003;
  beta orthogonalised AEC 0.001–0.002; mean BOLD FC 0.001–0.003. Moving from 0.9 to 0.995 ×
  threshold barely changes them.
- **Why**: the collective mode is there but very narrow. At 0.995 × threshold (posterior–anterior
  wide, 160 s, 40 s Welch windows) a posterior region's peak is 11.1 Hz, 0.13–0.15 Hz wide (about
  0.4 /s damping), 16–37 × the median 8–13 Hz power; in a 0.6 Hz band around it the envelope
  correlation is 0.035–0.04 on average and up to 0.51–0.58 for some pairs. Across 8–13 Hz,
  though, each region's own broad resonance (damped 2.6–15 /s) carries most of the power, and the
  band-limited envelopes are almost independent.

So with these settings the J_ei-graded ALN network reproduces the alpha spectra but not the
envelope or BOLD FC that the driven SL model with regional differences gave. In SL the least
damped nodes were at −5 /s; here they are at −2.6 /s, and the threshold is reached with weak
coupling (c_gl ≈ 0.1), so the network mode adds little to the regions' own resonances.

## Damped top of the J_ei gradient

Decision 2026-12-18: top the gradient at J_ei × 1.04 (−5.5 /s, 10.1 Hz, as SL's −5 /s), spans
× 1.0–1.04 (−8.8…−5.5 /s) and × 0.96–1.04 (−14.6…−5.5 /s), along both gradients; scored as above
at 0.95 and 0.98 × threshold (10 m/s, σ_ou 0.01, 600 s).

- **Threshold** c_gl 0.178 (posterior–anterior × 0.96–1.04), 0.189 (× 1.0–1.04), 0.198 and 0.203
  (hierarchy), about twice the first gradient's; just below it the mode involves more regions
  (participation 0.43–0.70) at 11.2–12.4 Hz.
- **Model-side results** (8 points): mean alpha orthogonalised AEC 0.005–0.008 (first gradient
  0.002–0.004), raw 0.005–0.012 (0.001–0.003); mean BOLD FC 0.006–0.024 (0.001–0.003); posterior
  alpha peak 10.9–11.2 Hz, fitted width 3.2–4.1 Hz; occipital/frontal alpha 1.13–1.46; relative
  alpha power 0.76–0.86. Better in the expected direction, but envelope and BOLD FC stay weak.
- **Band edge**: the reference alpha band for envelope FC is 8–12 Hz (t.f2.bands_hz.alpha), and
  the network mode sits at 11–12.4 Hz, at or above the upper edge, where the band-pass already
  attenuates (12–13 Hz is in no band). The SL modes were near 10 Hz. Part of the weak alpha FC may
  be the mode's frequency, not the model.
- **20 m/s** (noise-free check): faster conduction lowers the mode to 9.6–10.4 Hz, inside the
  band; thresholds c_gl 0.179–0.228; the mode involves more regions (participation 0.63–0.85 at
  0.95 × threshold; SL with regional differences: 0.29–0.48).

## Damped top at 20 m/s

Decision 2026-12-19: the damped-top variants scored at 20 m/s (thresholds to 0.001:
c_gl 0.228 posterior–anterior × 0.96–1.04, 0.179 × 1.0–1.04, 0.198 and 0.186 hierarchy), at 0.95
and 0.98 × threshold, otherwise as above. Just below threshold the slowest mode is at 9.6–10.4 Hz
(inside the 8–12 Hz reference band) with participation 0.65–0.85; in the hierarchy × 0.96–1.04
variant it still decays at −0.75 /s there, so another mode sets that threshold.

- **Envelope and BOLD FC rise again** (8 points): mean alpha orthogonalised AEC 0.008–0.039
  (10 m/s: 0.005–0.008), raw 0.010–0.059; mean BOLD FC 0.013–0.16 (10 m/s: 0.006–0.024). The
  largest values are in the posterior–anterior × 0.96–1.04 variant (alpha AEC 0.034–0.039, BOLD
  FC 0.14–0.16), the range of the driven SL model with regional differences.
- **Spectra barely change**: posterior alpha peak 10.9–11.0 Hz (the regions' own resonances
  still carry most of the band), fitted width 2.1–3.7 Hz; occipital/frontal alpha 1.12–1.41,
  lower than SL's 1.76–2.0; relative alpha power 0.78–0.87.

So the band edge was part of the problem: with the network mode inside the band, the ALN network
gives envelope and BOLD FC of SL's order in its best variant. The alpha topography (occipital
dominance) stays weaker than SL's.

## Wider posterior–anterior span at 20 m/s

Decision 2026-12-19: J_ei × 0.92–1.04 along the posterior–anterior gradient (back −5.5 /s at
10.1 Hz; front −29 /s at 5.6 Hz, rate_E 3.9 Hz uncoupled), threshold c_gl 0.230 at 20 m/s (mode
just below: 9.6 Hz, participation 0.71), scored at 0.9, 0.95 and 0.98 × threshold.

- **Occipital dominance as in SL**: occipital/frontal alpha 2.14–2.25 (× 0.96–1.04: 1.31–1.34;
  SL with regional differences: 1.76–2.0); relative alpha power 0.69–0.71.
- **Envelope and BOLD FC**: mean alpha orthogonalised AEC 0.019–0.031, raw 0.024–0.041; mean
  BOLD FC 0.055–0.10; beta orthogonalised AEC mean unchanged.
- **Spectra**: posterior alpha 10.9–11.0 Hz, fitted width 2.2–3.2 Hz; exponent 1.63–1.64.

This is the first ALN configuration whose spectra, alpha topography and FC strength are all of
the order of the driven SL model with regional differences.

## Seeds and noise level (`check_aln_seeds.py`)

Decision 2026-12-19: the × 0.92–1.04 posterior–anterior variant at 20 m/s and 0.95 × threshold,
noise seeds 1–4 at σ_ou 0.01 and seeds 1–2 at σ_ou 0.02 (600 s each).

- **Seeds (σ_ou 0.01)**: stable. Occipital/frontal alpha 2.16–2.18; relative alpha power 0.70;
  posterior alpha 10.9–11.0 Hz, fitted width 2.0–2.8 Hz; mean alpha orthogonalised AEC
  0.026–0.035, raw 0.034–0.047; mean BOLD FC 0.083–0.12.
- **Double noise (σ_ou 0.02)**: spectra and topography unchanged (occipital/frontal 2.15–2.16),
  but envelope and BOLD FC fall: mean alpha orthogonalised AEC 0.010–0.012, raw 0.013–0.017,
  mean BOLD FC 0.021–0.022. Rate SD 0.50 Hz (σ_ou 0.01: 0.29 Hz) at a mean rate of 2.59 Hz
  (2.52 Hz), so the network is no longer in its linear regime: stronger fluctuations damp the
  collective mode. FC near threshold therefore depends on the noise amplitude, which is a free
  parameter; σ_ou 0.01 is in the linear range.

## Noise amplitude versus distance to threshold

Decision 2026-12-19: same variant, σ_ou 0.02 at 0.98 and 0.995 × threshold and σ_ou 0.005 at
0.95 × threshold (seeds 1, 2; `check_aln_seeds.py noise`).

- **No trade-off**: at σ_ou 0.02, moving from 0.95 to 0.995 × the noise-free threshold barely
  changes FC (mean alpha orthogonalised AEC 0.010–0.014, mean BOLD FC 0.021–0.030).
- **Less noise, much more FC**: at σ_ou 0.005 mean alpha orthogonalised AEC is 0.063–0.072, raw
  0.084–0.096, mean BOLD FC 0.25 (σ_ou 0.01: 0.026–0.035, 0.034–0.047, 0.083–0.12). So σ_ou 0.01
  is not in the linear range either. Rate SD 0.17 Hz.
- **Unchanged**: occipital/frontal alpha 2.1–2.2 at every noise level; posterior alpha 11.0–11.1 Hz,
  narrower at low noise (fitted width 1.0–1.7 Hz at σ_ou 0.005, 3.6–3.8 Hz at 0.02).

Interpretation: input fluctuations damp the collective mode (presumably by smoothing the rate
transfer function, i.e. lowering the effective gain), so the noise-free threshold is not the
threshold under noise; at σ_ou 0.02 the network sits well below its effective threshold even at
0.995 × the noise-free one. Noise amplitude and coupling therefore have to be chosen together,
and distance to threshold should be measured under noise.

## Threshold under noise (`scan_aln_noisy.py`, `check_aln_seeds.py above`)

Decision 2026-12-19: coupling scan of the same variant at c_gl 0.95–1.3 × the noise-free
threshold, σ_ou 0.01 and 0.02 (120 s each, model-side indicators only), then 600 s scores above
the noise-free threshold (σ_ou 0.02 at 1.1, 1.2, 1.3 ×; σ_ou 0.01 at 1.05, 1.1 ×).

- **No sharp threshold under noise**: the noise-free network oscillates from 1.0 × on, but with
  noise every indicator changes smoothly. Posterior 8–12 Hz envelope CV falls from 0.50 to 0.42
  (σ_ou 0.01) and only to 0.48 (σ_ou 0.02) by 1.3 × (0.52 for a noise-driven resonance); mean
  envelope correlation rises from 0.027 to 0.14 (σ_ou 0.01) and 0.013 to 0.046 (σ_ou 0.02). From
  1.2 × the posterior peak moves from 11.2 to 9.4 Hz, where the network mode overtakes the
  regions' own resonances. σ_ou 0.02 needs about 1.15–1.2 × to reach the envelope correlation of
  σ_ou 0.01 at 0.95 ×.
- **Scores above the noise-free threshold**: mean FC keeps rising (alpha orthogonalised AEC up to
  0.064 at σ_ou 0.01 and 1.1 ×, mean BOLD FC up to 0.23), but the regional structure fades:
  occipital/frontal alpha falls to 1.8–1.9, the posterior peak moves towards the 9.4–10 Hz
  network mode at σ_ou 0.01, and the network mode, which involves most regions, dominates.

So above the noise-free threshold FC strength is bought with the loss of the regional alpha
structure. The working points with the most structure remain just below the noise-free
threshold at low noise (σ_ou 0.005–0.01, 0.95–0.98 ×), where the regime is a noise-driven damped
network mode.

## Synaptic-current MEG proxy (`aln_score.score_proxies`, `score_aln_proxy.py`)

Decision 2026-12-19: a current-based MEG proxy. `ei_shared.aln.time_integration` can now record
the mean synaptic input to each E population (`record_every`, block means; the integration is
unchanged, tests in tests/test_aln.py): the excitatory part Jee_max · seem (local and long-range)
and the inhibitory part Jei_max · seim. Proxies, all from the same run:

- **syn_abs** (primary): |Jee seem| + |Jei seim|, the sum of absolute synaptic currents onto the
  pyramidal population (Mazzoni et al. 2008); apical excitation and perisomatic inhibition give
  dipoles of the same orientation;
- **syn_net**: Jee seem + Jei seim, the net mean input;
- **rate**: the provisional E-rate readout. BOLD stays driven by the alpha envelope of the E rate.

Scored at the best working points (× 0.92–1.04 posterior–anterior, 20 m/s): σ_ou 0.01 at 0.95 ×
(seeds 1, 2) and 0.98 ×, σ_ou 0.005 at 0.95 ×.

- **syn_abs behaves like the rate**: occipital/frontal alpha 2.14–2.20 (rate 2.13–2.18), relative
  alpha power 0.71–0.74, aperiodic exponent 1.63–1.65 (rate 1.63–1.64); mean alpha orthogonalised
  AEC 0.030–0.071 (rate 0.026–0.063), slightly higher; beta AEC slightly lower. The fitted posterior
  peak is less stable (9.5–10.8 Hz; the network mode at 9.5 Hz and the regional resonances near
  11 Hz are both visible, and the fit picks one or the other).
- **syn_net differs in the aperiodic part**: exponent 0.66 (the inhibitory part, low-pass filtered
  by tau_si ≈ 20 ms, partly cancels the slow excitatory part); occipital/frontal alpha 1.92–2.00;
  mean alpha AEC similar to syn_abs.

So the readout changes the aperiodic exponent (rate and syn_abs ≈ 1.64, syn_net ≈ 0.66) but not
the envelope FC structure: the remaining gap to SL in the alpha envelope FC pattern comes from the
dynamics, not from the MEG proxy.

## Why the alpha envelope-FC pattern differs from SL's (`pattern_gap.py`)

Decision 2026-12-19: investigate the alpha orthogonalised-AEC pattern. Compared: ALN at the best
working point (× 0.92–1.04 posterior–anterior, 20 m/s, 0.95 ×; σ_ou 0.01 and 0.005; rate and
syn_abs proxies) and driven SL with regional differences (posterior–anterior, 0.95 × k_crit,
frequency draws 1 and 4), 238 s each. Model-side results:

- **The two models' patterns are almost unrelated**: edge-wise r 0.11–0.21 between ALN and SL
  (ALN proxies and noise levels among themselves 0.82–0.98; the two SL draws 0.67). Both follow
  structural coupling about equally (r with log SC 0.38 ALN, 0.31–0.37 SL).
- **SL concentrates AEC on posterior–posterior pairs, ALN hardly does**: mean z-scored AEC of
  the 153 posterior–posterior pairs 2.2–2.3 in SL, 0.3–0.5 in ALN; node AEC strength follows
  the gradient with r 0.74–0.77 in SL, 0.46–0.64 in ALN. ALN's alpha power is posterior (its
  power topography is not the problem), but its posterior envelopes do not co-fluctuate more
  than elsewhere.
- **Mechanism: two alpha components in ALN's posterior regions.** Posterior coherence is high
  at the network mode (0.78 at 9–10 Hz) but low where the regions' own resonances sit (0.39 at
  10–11 Hz, 0.33 at 11–12 Hz), and those bins carry as much posterior power (relative power per
  1 Hz bin 1.4 at 9–10 Hz, 1.0 and 1.7 at 10–12 Hz). The 8–12 Hz envelope mixes a shared and a
  regionally independent component, so even raw AEC among posterior pairs is low (0.12; SL
  0.34–0.38; z 0.9 vs 2.4–2.6). In SL each region has one oscillator and the shared mode is made
  of it.
- **Small phase lags add to it**: posterior 8–12 Hz phase locking 0.29 (SL 0.39–0.46) with a
  median lag of 18° (SL 30–44°), so orthogonalisation removes about half of ALN's posterior
  envelope correlation (orthogonalised/raw 0.49; SL 0.58–0.69). SL's lags come from its random
  regional frequency spread (σ_f 1 Hz); ALN's posterior regions are nearly identical.

So the gap is dynamical: the network mode (9.6 Hz at 20 m/s) and the posterior regions'
own resonances (about 11 Hz with the network around them) do not coincide, and the posterior
regions lack the frequency spread that gives SL its phase lags.

## Conduction speed (`scan_aln_speed.py`)

Decision 2026-12-19: move the network mode onto the regions' own resonance with the conduction
speed. × 0.92–1.04 posterior–anterior variant, 10–20 m/s; per speed the noise-free threshold and
a held noisy run at 0.95 × (σ_ou 0.01, 238 s, syn_abs), model-side measures; then 12 and 14 m/s
scored over 600 s.

- **Two network modes**: up to 14 m/s the slowest mode is at 11.2 Hz (thresholds c_gl
  0.208–0.221, participation 0.51–0.61), from 15 m/s at 9.6 Hz (0.230–0.246, 0.63–0.71). The
  posterior peak stays at 11.0–11.1 Hz except at 20 m/s (9.5 Hz).
- **Alignment does not help**: with the 11.2 Hz mode on the regional resonance (10–14 m/s),
  posterior coherence at 10–12 Hz stays 0.28–0.37 and the 11.2 Hz mode locks with large lags
  (median 36–63°, phase locking 0.17–0.20). Posterior–posterior envelope concentration (mean
  z-scored orthogonalised AEC) is 0.41–0.55 at every speed; raw 0.60–0.91, highest at 20 m/s.
- **Scored at 12 and 14 m/s**: mean alpha orthogonalised AEC 0.007–0.011 and mean BOLD FC
  0.013–0.022, below 20 m/s (0.030 and 0.083 at the same point); occipital/frontal alpha 2.09–2.31.

So the speed does not close the gap: 20 m/s stays the best speed. At no speed does a
posterior-concentrated shared component dominate the regions' own alpha fluctuations.

## BOLD readout (`score_aln_bold.py`)

Decision 2026-12-19: settle the BOLD readout. Six drives of the same balloon model (linear
regime as for SL, TR 0.72 s, no GSR), from the same 600 s runs at the best working point
(× 0.92–1.04 posterior–anterior, 20 m/s, 0.95 ×; σ_ou 0.01 seeds 1, 2; σ_ou 0.005):

| drive | mean BOLD FC σ_ou 0.01 | σ_ou 0.005 | share of drive power at 0.008–0.1 Hz |
|---|---|---|---|
| alpha envelope of the E rate (provisional) | 0.083–0.091 | 0.25 | 6 % (10 %) |
| alpha envelope of syn_abs | 0.098–0.109 | 0.27 | 6 % (11 %) |
| 1–45 Hz envelope of syn_abs | 0.072–0.077 | 0.22 | 4 % (7 %) |
| E rate | 0.037–0.040 | 0.09 | 0.1 % |
| syn_abs (sum of absolute synaptic currents) | 0.059–0.063 | 0.11 | < 0.1 % |
| syn_exc (excitatory input) | 0.073–0.078 | 0.13 | < 0.1 % |

- **Envelope (band-limited power) drives give the stronger BOLD FC**, as for SL and unlike WC:
  the noise-driven activity itself has almost no power below 0.1 Hz, its band-limited power
  does. The direct drives still give some BOLD FC because the balloon model integrates the fast
  fluctuations' slow tail.
- The provisional readout gives the same values as before (check of the path).
- Mean BOLD FC stays below the HCP group level at σ_ou 0.01 for every drive; at σ_ou 0.005 the
  envelope drives reach 0.22–0.27.

## Readouts v1 adopted (`aln_score.score`, `score_aln_v1.py`)

Decision 2026-12-19: BOLD from the 1–45 Hz envelope of syn_abs. With the syn_abs MEG proxy these
are the ALN readouts v1, now the default of `aln_score.score` (`readout="v1"`):

- **MEG**: syn_abs = |Jee seem| + |Jei seim|, the sum of absolute synaptic currents onto each E
  population, 1 kHz, first 238 s;
- **BOLD**: balloon model (linear regime, TR 0.72 s, no GSR) driven by the 1–45 Hz Hilbert
  envelope of syn_abs over the whole run: the broadband band-limited power of the MEG proxy.
  BOLD follows the power of synaptic and field activity (Logothetis et al. 2001), and alpha
  power alone relates negatively to BOLD, so no alpha-only drive; in this model the 1–45 Hz
  power is mostly alpha, so little is lost against the best drive in the comparison.

The provisional readouts stay available (`readout="provisional"`) and are what
`score_aln_gradient.py` and `check_aln_seeds.py` used for their recorded results. These ALN
readouts are model-specific; the criteria (docs/criteria_v1.md) are unchanged.

Working point with readouts v1 (× 0.92–1.04 posterior–anterior, 20 m/s; 600 s): the scoring
path reproduces the separate MEG-proxy and BOLD-readout runs to float32 rounding (≤ 1.2e-7).

| | σ_ou 0.01, 0.95 × (seeds 1, 2) | σ_ou 0.01, 0.98 × | σ_ou 0.005, 0.95 × |
|---|---|---|---|
| posterior alpha peak, fitted width | 10.4–10.8 Hz, 2.2 Hz | 9.5 Hz, 1.0 Hz | 10.2 Hz, 1.0 Hz |
| occipital/frontal alpha | 2.20 | 2.16 | 2.14 |
| relative alpha power | 0.71 | 0.71 | 0.74 |
| aperiodic exponent | 1.64 | 1.63 | 1.65 |
| mean alpha orthogonalised AEC (raw) | 0.030–0.034 (0.043–0.050) | 0.037 (0.052) | 0.071 (0.097) |
| mean BOLD FC | 0.072–0.077 | 0.090 | 0.224 |

## Next steps

1. **Pattern gap**: conduction speed ruled out; untested: a random regional spread of the local
   resonance (as SL's σ_f), which adds lags but not shared power. Otherwise document the gap as a
   limitation of the ALN control.
2. **Readouts**: settled for ALN (readouts v1: syn_abs MEG, broadband-envelope BOLD).
3. **Against SL and HCP**: the alpha envelope-FC pattern differs from SL's, the aperiodic
   exponent (1.64 with syn_abs) is steeper than SL's, and mean BOLD FC at σ_ou 0.01 is below
   the HCP subject range.
