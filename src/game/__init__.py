from .car import Car, CarParams
from .env import EnvConfig, RacingEnv
from .batch import BatchEnv, evaluate_batch, simulate_batch
from .simulation import evaluate, simulate, simulate_population
from .track import Track, load_track

from .track_design import TEST as TEST_TRACKS, TRAIN as TRAIN_TRACKS, VAL as VAL_TRACKS  # noqa: E402,F401

# TRAIN_TRACKS: fitness del AG. VAL_TRACKS: todas las decisiones. TEST_TRACKS: solo la evaluación final.
ALL_TRACKS = TRAIN_TRACKS + VAL_TRACKS + TEST_TRACKS
