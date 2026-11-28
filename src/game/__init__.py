from .car import Car, CarParams
from .env import EnvConfig, RacingEnv
from .simulation import evaluate, simulate, simulate_population
from .track import Track, load_track

TRAIN_TRACKS = ["train_ovalo", "train_chicanes", "train_horquillas"]
TEST_TRACK = "test_circuito"  # solo para la evaluación final
