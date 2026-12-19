"""Specifications used by the tests."""

SMALL = """
multiverse:
  name: test
  seed: 1
  default: {hp: "0.1", base: pre200}
  universe:
    - op: set_channel_types
      mapping: {VEOG: eog, HEOG: eog, IO1: eog, IO2: eog, Afp9: eog, Afp10: eog}
    - fork: hp
      options:
        "0.1": {op: filter, l_freq: 0.1, h_freq: 30}
        "1":   {op: filter, l_freq: 1.0, h_freq: 30}
    - op: reference
      ref_channels: average
      exclude: [M1, M2]
    - op: drop_channels
      names: [M1, M2]
    - op: epoch
      tmin: -0.2
      tmax: 0.6
      event_regex: '^\\d{4}$'
    - fork: base
      options:
        pre200: {op: baseline, window: [-0.2, 0]}
        pre100: {op: baseline, window: [-0.1, 0]}
  analyses:
    N1:
      conditions: {manmade: '^1', natural: '^2'}
      contrast: [manmade, natural]
      channels: {occipital: [O1, Oz, O2], frontal: [Fz, F1, F2]}
      windows: {early: [0.05, 0.10], n1: [0.15, 0.20]}
      scores:
        mean: {kind: mean}
        peak: {kind: peak, polarity: neg}
        amean: {kind: adaptive_mean, polarity: neg, half_width: 0.01}
    hits:
      conditions:
        fork: trials
        options:
          all: {hit: '^.11', miss: '^.12'}
          cat1: {hit: '^111', miss: '^112'}
      contrast: [hit, miss]
      min_trials: 5
      cluster:
        windows: {all: [0.0, 0.6]}
        thresholds: {p05: 0.05}
        n_permutations: 100
"""
