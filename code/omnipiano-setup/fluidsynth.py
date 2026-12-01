"""Silent stand-in for pyfluidsynth (no native libfluidsynth needed).

Every call is accepted; get_samples returns silence (interleaved stereo int16), so
OmniPiano's video recording works, just without sound.
"""
import numpy as np


class Synth:
    def __init__(self, *args, **kwargs):
        pass

    def sfload(self, *args, **kwargs):
        return 1

    def get_samples(self, n=1024):
        return np.zeros(2 * int(n), dtype=np.int16)

    def __getattr__(self, name):  # start, delete, noteon, noteoff, cc, program_select, ...
        return lambda *args, **kwargs: 0
