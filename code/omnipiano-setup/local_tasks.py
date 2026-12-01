"""Extra OmniPiano tasks built from pieces bundled with OmniPiano's RoboPianist copy (no PIG needed).

Each copies the official Twinkle two-hand General-RL TaskSpec and only swaps the piece, so hand
layout, fingering objective (OT), lookahead, control step and rewards are the official ones.
IDs start with "OmniPianoLocal-" so they are never mistaken for official benchmark IDs.
"""
import dataclasses
import omnipiano
from omnipiano.envs import registration as R

TEMPLATE = "OmniPiano-TwinkleTwinkleLittleStar-TwoHand-GeneralRL-v0"
PIECES = {
    "TwinkleRousseau": "RoboPianist-debug-TwinkleTwinkleRousseau-v0",      # 34 notes, two hands
    "NocturneRousseau": "RoboPianist-debug-NocturneRousseau-v0",
    "CMajorScaleTwoHands": "RoboPianist-debug-CMajorScaleTwoHands-v0",
    "DMajorScaleTwoHands": "RoboPianist-debug-DMajorScaleTwoHands-v0",
    "CMajorChordProgressionTwoHands": "RoboPianist-debug-CMajorChordProgressionTwoHands-v0",
}


def env_id(piece):
    return f"OmniPianoLocal-{piece}-TwoHand-GeneralRL-v0"


def register_all():
    base = R._registry[TEMPLATE]
    for piece, base_env in PIECES.items():
        if env_id(piece) not in R._registry:
            omnipiano.register(env_id(piece), **{f.name: getattr(base, f.name) for f in dataclasses.fields(base)
                                                  if f.name != "base_env_name"}, base_env_name=base_env)
    return [env_id(p) for p in PIECES]


ALL = [TEMPLATE] + [env_id(p) for p in PIECES]
