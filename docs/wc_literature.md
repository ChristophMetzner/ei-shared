# Wilson–Cowan parameters in whole-brain models: what others used

Literature check for the control working point (December 2026). Sources: full texts from PubMed
Central where available, and the source code of The Virtual Brain (TVB). Values are as the papers
state them. "–" means not stated in the text that could be read.

## Notation

Papers name the local couplings differently, so this table uses one convention:

- **E→E**, **I→E**, **E→I**, **I→I**: the source population, then the target population.
- In neurolib/ei-shared these are `c_excexc`, `c_inhexc`, `c_excinh` and `c_inhinh`.
- **a** is the sigmoid gain (slope), and **θ** is its threshold.
- **a·c** is the coupling multiplied by its target population's gain. That product is what sets
  the strength inside the sigmoid. It is the fairest basis for comparison when the sigmoids differ,
  but it is only approximate: some models multiply by a refractory factor (1 − E) and others do not.

## Parameter sets

| study | rhythm | τ_E / τ_I (ms) | E→E | I→E | E→I | I→I | a_E / a_I | θ_E / θ_I | drive | refractory (1−E)? | noise | coupling / delays |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Deco et al. 2009** [1] → **Abeysuriya et al. 2018** [2] | ~11 Hz (alpha) | **10 / 20** | 3.5 | 2.5 | 3.75 | 0 | 4 / 4 (σ = 0.25) | 1 / 1 | P = 0.31; isolated node's Hopf at 0.34 | no | Gaussian SD 0.01 per step | C up to ~0.2 (SC log, max-normalised); velocity varied |
| **Castaldo et al. 2023** [3] | ~40 Hz (gamma) | chosen for 40 Hz (values in the supplement) | 3.5 | 2.5 (homeostatic) | 3.75 | 0 | as [2] | as [2] | P, μ tuned just below Hopf | no | SD 0.01 | mean delay 2–8 ms |
| **Papadopoulos et al. 2020** [4] = **neurolib defaults** | gamma | **2.5 / 3.75** | 16 | 12 | 15 | 3 | 1.5 / 1.5 | 3 / 3 | P_E 0.5–0.85 | yes | white noise SD 5·10⁻⁵ | C 0–5 (in-strength-normalised); 10 m/s |
| **Muldoon et al. 2016** [5] (WC 1972 values) | ~20 Hz when driven | **8 / 8** | 16 | 12 | 15 | 3 | 1.3 / 2 | 4 / 3.7 | P = 0 at rest (1.25 when stimulated) | yes | SD 10⁻⁵ | c_5 1.0–1.5; 10 m/s |
| **TVB defaults** [6] (WC 1972, fig. 4) | – | **10 / 10** | 12 | 4 | 13 | 11 | 1.2 / 1 | 2.8 / 4 | 0 | yes | – | – |
| TVB table "SanzLeonetAl 2014" [6] (from [7]) | ~20 Hz | **10 / 10** | 10 | 6 | 10 | 1 | 1.2 / 2 | 2 / 3.5 | P = 0.5 | no | – | – |
| **Daffertshofer & van Wijk 2011** [7] | self-sustained oscillations | dimensionless | 5 | 6 | 10 | 1 | 1.2 / 2 | 2 / 3.5 | – | no | – | η, small |
| **Hellyer et al. 2016** [8] | none (fMRI timescale) | **20 / 20** | network-scaled | 1 (or homeostatic) | 0.5 | 0 | 5, sigmoid − 0.5 | 0 | noise only | no | SD 0.25 | S 0.8–2.5; ~11 m/s |
| **Ponce-Alvarez 2025** [9] | fMRI timescale | τ_E = 2 τ_I (dimensionless) | 12 | 12 | 16 | 4 | 1 / 1 | 0 / 0 | h_E −3.8…0.5, h_I −2.5 | no | white | g = 1.5‖W‖; also long-range E→I |
| **Dimulescu et al. 2025** [10] (neurolib, sleep slow oscillations) | < 1 Hz (with adaptation) | **2.5 / 3.75** | 16 | 12 | 12 | 3 | 1 / 1 | 5 / 5 | 0–8 | yes | OU, σ 0.49 | K_gl 0.5; 80 m/s |

**a·c, the coupling strength inside the sigmoid**, set against our wide-search candidates. neurolib
multiplies the couplings by a = 1.5, as in [4]; the order of the columns is E→E / I→E / E→I / I→I.

| set | a·c, E→E / I→E / E→I / I→I | τ_E / τ_I |
|---|---|---|
| Deco 2009 / Abeysuriya 2018 (alpha) | 14 / 10 / 15 / 0 | 10 / 20 |
| Papadopoulos 2020 = neurolib default (gamma) | 24 / 18 / 22.5 / 4.5 | 2.5 / 3.75 |
| Muldoon 2016 (~20 Hz) | 21 / 16 / 30 / 6 | 8 / 8 |
| our best wide-search candidate (13.9 Hz, cand 3275) | 19 / 51 / 19 / 3 | 9.9 / 22.8 |
| median of our 26 clear-peak candidates | 19 / 39 / 31 / 6 | 6.7 / 12.7 |

## What this says about our search

1. **Alpha WC models use slow time constants.** The only published whole-brain WC set tuned to
   alpha (Deco 2009 → Abeysuriya 2018) uses τ_E = 10 ms and τ_I = 20 ms. Abeysuriya et al. state
   that the time constants set the frequency, while their ratio sets the Hopf point. The gamma
   models use τ = 2.5 / 3.75 ms, neurolib's default. Our search found the same lever independently:
   our lowest-frequency candidate has τ_E 9.9 and τ_I 22.8 ms, almost exactly the published alpha
   set. Moving tau_exc away from neurolib's 2.5 ms is therefore established practice when the
   target is alpha, not an artefact of our search.

2. **The published alpha set sits just below a Hopf bifurcation.** That is where the clear peak
   comes from. Deco 2009 and Abeysuriya 2018 put each node "just below its oscillatory threshold"
   (P 0.31 against 0.34). Mapped onto neurolib's equations and checked with criteria-v0
   (sigma_ou 0.002), this set gives:
   - with P 0.31 and K_gl 0.02–0.1: a clear peak at **9.5–10.1 Hz in every node**, passing H1–H3;
   - from K_gl 0.2: the network starts to oscillate (fails H1);
   - **H4 fails**: halving I→E pushes it into oscillation in every node and in the hub set, and
     H5 fails too;
   - with P 0.2 the peak disappears (median 19–22 Hz, under 10 % of nodes with a clear peak).

   This is the same trade-off as in our pilot: a clear rhythm means being close to instability,
   and then losing half of the inhibition tips the network over.

3. **The literature handles inhibitory perturbations with homeostasis, not with headroom.**
   Abeysuriya 2018, Castaldo 2023 and Hellyer 2016 all let I→E adapt (inhibitory synaptic
   plasticity towards a target E rate). That re-stabilises the network when the balance is
   disturbed. None of the papers checks whether a fixed working point tolerates −50 % inhibition.
   H4 is our own requirement, and it is stricter than anything in this literature.

4. **Noise.** Published noise levels are small and not directly comparable, because they use white
   noise per integration step, OU noise or different units: 10⁻⁵ to 10⁻² for the oscillatory
   models, larger only at fMRI timescales or for sleep slow oscillations. Our 0.002 OU is in the
   same range as the oscillatory models.

5. **Our candidates' signature has no published counterpart: strong I→E.** In a·c terms our
   candidates have I→E of 39–51, against 10–18 in the published sets. That is how they buy
   headroom: halving I→E still leaves inhibition strong. It is a legitimate model choice, but a
   thesis using it should say that it departs from the published sets.

Follow-ups: the published alpha set with plasticity is checked in [control_isp.md](control_isp.md);
a search without plasticity found alpha points with full headroom ([control_criteria.md](control_criteria.md)).

## Sources

Retrieved via PubMed / PubMed Central, except [6] (TVB source code on GitHub).

1. Deco G, Jirsa V, McIntosh AR, Sporns O, Kötter R (2009). Key role of coupling, delay, and noise
   in resting brain fluctuations. PNAS 106:10302. https://doi.org/10.1073/pnas.0901831106 (abstract
   only; parameters via [2])
2. Abeysuriya RG et al. (2018). A biophysical model of dynamic balancing of excitation and
   inhibition in fast oscillatory large-scale networks. PLoS Comput Biol 14:e1006007.
   https://doi.org/10.1371/journal.pcbi.1006007
3. Castaldo F et al. (2023). Multi-modal and multi-model interrogation of large-scale functional
   brain networks. NeuroImage 277:120236. https://doi.org/10.1016/j.neuroimage.2023.120236
4. Papadopoulos L, Lynn CW, Battaglia D, Bassett DS (2020). Relations between large-scale brain
   connectivity and effects of regional stimulation depend on collective dynamical state. PLoS
   Comput Biol 16:e1008144. https://doi.org/10.1371/journal.pcbi.1008144
5. Muldoon SF et al. (2016). Stimulation-based control of dynamic brain networks. PLoS Comput Biol
   12:e1005076. https://doi.org/10.1371/journal.pcbi.1005076
6. The Virtual Brain, `tvb_library/tvb/simulator/models/wilson_cowan.py` (tvb-root, master),
   https://github.com/the-virtual-brain/tvb-root
7. Daffertshofer A, van Wijk BCM (2011). On the influence of amplitude on the connectivity between
   phases. Front Neuroinform 5:6. https://doi.org/10.3389/fninf.2011.00006
8. Hellyer PJ, Jachs B, Clopath C, Leech R (2016). Local inhibitory plasticity tunes macroscopic
   brain dynamics and allows the emergence of functional brain networks. NeuroImage 124:85.
   https://doi.org/10.1016/j.neuroimage.2015.08.069
9. Ponce-Alvarez A (2025). Network mechanisms underlying the regional diversity of variance and
   time scales of the brain's spontaneous activity fluctuations. J Neurosci 45.
   https://doi.org/10.1523/JNEUROSCI.1699-24.2024
10. Dimulescu C et al. (2025). On the robustness of the emergent spatiotemporal dynamics in
    biophysically realistic and phenomenological whole-brain models at multiple network
    resolutions. Front Netw Physiol 5:1589566. https://doi.org/10.3389/fnetp.2025.1589566

Also relevant, not read in full: Tewarie et al. 2019 (NeuroImage 186:211,
https://doi.org/10.1016/j.neuroimage.2018.10.079): WC with delays; theta-, alpha- and beta-band
networks emerge very near the bifurcation. Williams et al. 2023 (NeuroImage 279:120318,
https://doi.org/10.1016/j.neuroimage.2023.120318): a network model fitted to alpha-band MEG phase
synchronisation with Bayesian inference.
