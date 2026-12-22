"""The shared feature set, features-v0 (prep item S3): the same code for simulated and
empirical M/EEG.

>>> from ei_shared import features
>>> rec = features.from_mne(raw)                         # or features.from_array(x, fs, names)
>>> fs = features.compute(rec)                           # spectra, AEC raw/orth, wPLI
>>> fs.nodes                                             # one row per signal
>>> features.subject_row(fs)                             # one row per subject

Settings: :mod:`ei_shared.features.settings` (the methods note of the empirical MEG features;
decision 2026-12-22). Definitions of every feature: docs/features_v0.md.
"""

from .fc import band_connectivity, connectivity, static_fc, summarise, upper, wpli
from .recording import Recording, from_array, from_mne
from .settings import FEATURES_VERSION, settings_record
from .spectra import band_power, fit, spectral_table, spectrum, spectrum_of, table_from_spectrum
from .table import FeatureSet, compute, subject_row

__all__ = [
    "FEATURES_VERSION",
    "FeatureSet",
    "Recording",
    "band_connectivity",
    "band_power",
    "compute",
    "connectivity",
    "fit",
    "from_array",
    "from_mne",
    "settings_record",
    "spectral_table",
    "spectrum",
    "spectrum_of",
    "static_fc",
    "subject_row",
    "summarise",
    "table_from_spectrum",
    "upper",
    "wpli",
]
