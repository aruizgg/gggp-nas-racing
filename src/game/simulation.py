"""Simulación sin gráficos: evalúa un controlador en una o varias pistas."""
import numpy as np

from .env import RacingEnv


def simulate(controller, track, config=None, record=False):
    """Ejecuta un episodio. `controller(obs) -> [giro, aceleración]`.

    Devuelve (fitness, info). Con `record=True`, info["trajectory"] contiene
    las posiciones (x, y) del coche en cada paso.
    """
    env = RacingEnv(track, config)
    obs = env.reset()
    fitness = 0.0
    traj = [env.car.pos.copy()] if record else None
    while True:
        obs, r, terminated, truncated, info = env.step(controller(obs))
        fitness += r
        if record:
            traj.append(env.car.pos.copy())
        if terminated or truncated:
            break
    if record:
        info["trajectory"] = np.array(traj)
    return fitness, info


def evaluate(controller, tracks, config=None):
    """Fitness medio en varias pistas."""
    return float(np.mean([simulate(controller, t, config)[0] for t in tracks]))


def simulate_population(controllers, tracks, config=None, on_step=None):
    """Corre todos los controladores en todas las pistas a la vez, paso a paso.

    Da los mismos resultados que `simulate` uno a uno (la simulación es
    determinista); sirve para ver la población entera conduciendo.
    `on_step(envs, alive)` se llama tras cada paso: envs[p][i] es el entorno del
    individuo i en la pista p y alive[p, i] indica si su episodio sigue.
    Devuelve la matriz de fitness (n_individuos, n_pistas).
    """
    n, m = len(controllers), len(tracks)
    envs = [[RacingEnv(t, config) for _ in range(n)] for t in tracks]
    obs = [[e.reset() for e in row] for row in envs]
    fitness = np.zeros((m, n))
    alive = np.ones((m, n), dtype=bool)
    while alive.any():
        for p, i in zip(*np.nonzero(alive)):
            obs[p][i], r, terminated, truncated, _ = envs[p][i].step(controllers[i](obs[p][i]))
            fitness[p, i] += r
            if terminated or truncated:
                alive[p, i] = False
        if on_step:
            on_step(envs, alive)
    return fitness.T
