"""One input format for every source of signals: simulations, MEG, EEG.

A :class:`Recording` holds signals x samples (continuous) or epochs x signals x samples, the
sampling rate and a name per signal (region or channel), optionally a network label per signal.
Use :func:`from_array`, :func:`from_mne` (an ``mne.io.Raw`` or ``mne.Epochs``) or, for S2,
``ei_shared.sim``'s results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

KINDS = ("simulation", "meg", "eeg", "lfp", "other")


@dataclass(frozen=True)
class Recording:
    data: np.ndarray  # (signals, samples) or (epochs, signals, samples)
    fs: float
    names: tuple[str, ...]
    kind: str = "other"
    networks: tuple[str, ...] | None = None  # one label per signal, for network summaries
    contiguous: bool = True  # epochs are consecutive pieces of one recording
    subject_id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        d = np.asarray(self.data)
        if d.ndim not in (2, 3):
            raise ValueError("data must be signals x samples or epochs x signals x samples")
        n = d.shape[-2]
        if len(self.names) != n:
            raise ValueError(f"{len(self.names)} names for {n} signals")
        if self.networks is not None and len(self.networks) != n:
            raise ValueError(f"{len(self.networks)} network labels for {n} signals")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if not np.isfinite(d).all():
            raise ValueError("data contain NaN or infinite values; mark bad segments instead")
        if self.fs <= 0:
            raise ValueError("fs must be positive")

    @property
    def epochs(self) -> np.ndarray:
        """Always epochs x signals x samples (a continuous recording is one epoch)."""
        d = np.asarray(self.data, dtype=float)
        return d[None] if d.ndim == 2 else d

    @property
    def n_signals(self) -> int:
        return int(np.asarray(self.data).shape[-2])

    @property
    def duration_s(self) -> float:
        e = self.epochs
        return e.shape[0] * e.shape[-1] / self.fs


def from_array(
    data,
    fs: float,
    names=None,
    kind: str = "other",
    networks=None,
    contiguous: bool = True,
    subject_id: str = "",
    **meta,
) -> Recording:
    d = np.asarray(data, dtype=float)
    names = tuple(names) if names is not None else tuple(f"s{i}" for i in range(d.shape[-2]))
    return Recording(
        d, float(fs), tuple(str(n) for n in names), kind,
        None if networks is None else tuple(str(x) for x in networks),
        contiguous, subject_id, dict(meta),
    )  # fmt: skip


def from_mne(
    inst, picks=None, kind: str | None = None, networks=None, subject_id: str = ""
) -> Recording:
    """From ``mne.io.Raw`` (continuous) or ``mne.Epochs`` (not contiguous).

    ``picks`` as in mne (default: all data channels); bad channels are dropped. A Raw with
    bad-segment annotations is refused: epoch it first (``mne.make_fixed_length_epochs`` drops
    epochs that overlap bad segments). ``kind`` is taken from the channel types if not given.
    """
    import mne

    inst = inst.copy()
    if not inst.preload:
        inst.load_data()
    inst = inst.pick("data" if picks is None else picks, exclude="bads")
    types = set(inst.get_channel_types())
    if kind is None:
        kind = "meg" if types <= {"mag", "grad"} else "eeg" if types == {"eeg"} else "other"
    fs = float(inst.info["sfreq"])
    names = tuple(inst.ch_names)
    if isinstance(inst, mne.BaseEpochs):
        return from_array(inst.get_data(), fs, names, kind, networks, False, subject_id)
    if any(str(d).lower().startswith("bad") for d in inst.annotations.description):
        raise ValueError("the recording has bad segments; epoch it first")
    return from_array(inst.get_data(), fs, names, kind, networks, True, subject_id)
