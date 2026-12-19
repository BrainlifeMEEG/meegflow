"""Synthetic EEG for multiverse tests.

64 scalp channels (standard 10-10 names), two mastoids, four EOG electrodes,
bipolar VEOG/HEOG, a reference channel that is all zeros, and four-digit event
codes [category 1/2][old 0/1][behaviour 1-4][subsequent 0/1/9]. An optional
negative deflection is added for category 1 only, at occipital sites and
150-200 ms, so tests know exactly where an effect is.
"""

import numpy as np
import mne

SCALP = ["Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7", "FT7", "FC5", "FC3", "FC1", "C1", "C3", "C5", "T7",
         "TP7", "CP5", "CP3", "CP1", "P1", "P3", "P5", "P7", "P9", "PO7", "PO3", "O1", "Iz", "Oz", "POz",
         "Pz", "CPz", "Fpz", "Fp2", "AF8", "AF4", "AFz", "Fz", "F2", "F4", "F6", "F8", "FT8", "FC6", "FC4",
         "FC2", "FCz", "Cz", "C2", "C4", "C6", "T8", "TP8", "CP6", "CP4", "CP2", "P2", "P4", "P6", "P8",
         "P10", "PO8", "PO4", "O2"]
EXTRA = ["M1", "M2", "Afp9", "Afp10", "IO1", "IO2", "VEOG", "HEOG"]
OCC = ["O1", "Oz", "O2", "PO7", "PO8", "Iz"]


def make_raw(seed=0, n_trials=240, effect_uv=0.0, sfreq=256.0, blink_rate=0.2, drift_uv=20.0,
             prefix="", extra_markers=False, bad_channels=()):
    rng = np.random.default_rng(seed)
    names = SCALP + EXTRA
    soa = 1.6
    n_times = int((n_trials * soa + 3) * sfreq)
    t = np.arange(n_times) / sfreq
    # channels differ in noise level (electrode impedance); bad_channels are much noisier
    scale = 5e-6 * np.exp(rng.normal(0, 0.15, (len(names), 1)))
    scale[[names.index(c) for c in bad_channels]] *= 6
    data = rng.standard_normal((len(names), n_times)) * scale
    # slow drift (removed by a high-pass)
    data += drift_uv * 1e-6 * np.sin(2 * np.pi * 0.03 * t + rng.uniform(0, 6, (len(names), 1)))
    # blinks: frontal + VEOG
    veog = names.index("VEOG")
    blink = np.zeros(n_times)
    for b in rng.uniform(0, t[-1], int(blink_rate * t[-1])):
        i = int(b * sfreq)
        w = np.hanning(int(0.3 * sfreq))
        blink[i:i + len(w)] += w[: max(0, min(len(w), n_times - i))] * 150e-6
    gain = np.array([0.8 if n.startswith(("Fp", "AF", "Afp")) else 0.3 if n.startswith("F") else 0.05
                     for n in names])
    data += gain[:, None] * blink
    data[veog] = blink + rng.standard_normal(n_times) * 3e-6
    # events
    onsets = 1.0 + np.arange(n_trials) * soa
    cat = rng.integers(1, 3, n_trials)
    old = (np.arange(n_trials) % 2).astype(int)
    beh = np.where(old == 1, rng.choice([1, 2], n_trials, p=[0.7, 0.3]), rng.choice([3, 4], n_trials, p=[0.2, 0.8]))
    sub = rng.choice([0, 1, 9], n_trials)
    codes = [f"{c}{o}{b}{s}" for c, o, b, s in zip(cat, old, beh, sub)]
    # N1-like response for everyone, extra negativity for category 1 at occipital sites
    erp_t = np.arange(int(0.6 * sfreq)) / sfreq
    n1 = -np.exp(-((erp_t - 0.17) ** 2) / (2 * 0.02 ** 2))
    occ = np.array([names.index(c) for c in OCC])
    for on, c in zip(onsets, cat):
        i = int(on * sfreq)
        data[occ, i:i + len(erp_t)] += 4e-6 * n1
        if c == 1 and effect_uv:
            data[occ, i:i + len(erp_t)] += effect_uv * 1e-6 * n1
    data[names.index("POz")] = 0.0  # recording reference
    types = ["eeg"] * (len(SCALP) + 6) + ["eeg", "eeg"]
    info = mne.create_info(names, sfreq, types)
    raw = mne.io.RawArray(data, info, verbose="error")
    mont = mne.channels.make_standard_montage("standard_1005")
    raw.set_montage(mont, on_missing="ignore")
    desc = [prefix + c for c in codes]
    if extra_markers:  # e.g. a recording-start marker and button presses that are not stimuli
        onsets = list(onsets) + [0.01] + [o + 0.8 for o in onsets[:10]]
        desc = desc + ["New Segment/"] + ["Response/R  1"] * 10
    raw.set_annotations(mne.Annotations(onsets, [0.0] * len(desc), desc))
    return raw
