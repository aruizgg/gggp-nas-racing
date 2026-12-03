"""Simulación vectorizada: N coches en la misma pista a la vez con numpy.

Reproduce exactamente las mismas reglas que RacingEnv + Car (física, rayos,
progreso, choque, fin de tiempo, atasco), pero avanza todos los coches con
operaciones de matrices en lugar de un bucle de Python por coche. Sirve para
evaluar de una vez toda la población del AG, cuyos individuos comparten
arquitectura (ver BatchNetwork en src/nn).

Los dos cálculos caros por paso (rayos y localización sobre la línea central)
se compilan con numba: con numpy vectorizado la simulación solo iba ~2× más
rápida porque el coste es aritmético (7 rayos × ~400 segmentos por coche);
compilados, sin matrices intermedias y descartando pronto los cortes más
lejanos que el mejor encontrado, ~6× respecto a la simulación coche a coche.
Las fórmulas son las mismas que en sensors.cast_rays y Track.locate.
"""
import numpy as np
from numba import njit

from .car import CarParams
from .env import EnvConfig
from .sensors import ray_angles


@njit(cache=True)
def _rays(pos, angle, idx, rel, wall_a, wall_e, local, n, max_range):
    """Distancia al primer borde de cada rayo de cada coche (M, R).
    Segmentos candidatos: los de la ventana `local` alrededor de idx en los dos
    bordes, o todos si `local` está vacío."""
    M, R = len(idx), len(rel)
    out = np.empty((M, R))
    nl = local.size
    S = 2 * n if nl == 0 else 2 * nl
    for m in range(M):
        px, py = pos[m, 0], pos[m, 1]
        for r in range(R):
            a = angle[m] + rel[r]
            dx, dy = np.cos(a), np.sin(a)
            best = np.inf
            for k in range(S):
                if nl == 0:
                    j = k
                else:
                    j = (idx[m] + local[k % nl]) % n + (n if k >= nl else 0)
                ex, ey = wall_e[j, 0], wall_e[j, 1]
                denom = dx * ey - dy * ex
                if abs(denom) <= 1e-12:
                    continue
                wx, wy = wall_a[j, 0] - px, wall_a[j, 1] - py
                t = (wx * ey - wy * ex) / denom
                if t < 0 or t >= best:
                    continue
                u = (wx * dy - wy * dx) / denom
                if u >= 0 and u <= 1:
                    best = t
            out[m, r] = min(best, max_range)
    return out


@njit(cache=True)
def _locate(pos, idx, center, seg_len, s, n, window):
    """Proyección de cada coche sobre la línea central, buscando en idx ± window."""
    M = len(idx)
    io, so, do = np.empty(M, np.int64), np.empty(M), np.empty(M)
    for m in range(M):
        best = np.inf
        for o in range(-window, window + 1):
            i = (idx[m] + o) % n
            j = (i + 1) % n
            ax, ay = center[i, 0], center[i, 1]
            bx, by = center[j, 0] - ax, center[j, 1] - ay
            rx, ry = pos[m, 0] - ax, pos[m, 1] - ay
            tt = min(max((rx * bx + ry * by) / seg_len[i] ** 2, 0.0), 1.0)
            qx, qy = rx - bx * tt, ry - by * tt
            d = np.sqrt(qx * qx + qy * qy)
            if d < best:
                best, io[m], so[m] = d, i, s[i] + tt * seg_len[i]
        do[m] = best
    return io, so, do


class BatchEnv:
    def __init__(self, track, n, config=None):
        self.track, self.n = track, n
        self.cfg = config or EnvConfig()
        self.car = self.cfg.car or CarParams()
        self.rel_angles = ray_angles(self.cfg.n_rays, self.cfg.fov)
        self.total_len = self.cfg.laps * track.length
        self.max_steps = int(self.total_len / (self.cfg.min_avg_speed * self.cfg.dt))
        w = int(np.ceil(2 * self.cfg.max_range / track.seg_len.mean()))
        # Ventana de segmentos candidatos para los rayos (vacía = todos), como RacingEnv
        self.local = np.arange(-w, w + 1, dtype=np.int64) if 2 * w + 1 < track.n else np.zeros(0, np.int64)
        self.window = 10  # ventana de locate (igual que Track.locate)

    def reset(self):
        t, n = self.track, self.n
        self.pos = np.tile(t.start_pos, (n, 1)).astype(float)
        self.angle = np.full(n, t.start_angle)
        self.v = np.zeros(n)
        i, s, _ = t.locate(t.start_pos)
        self.idx = np.full(n, i, dtype=np.int64)
        self.s = np.full(n, s)
        self.progress = np.zeros(n)
        self.best_progress = np.zeros(n)
        self.last_improve = np.zeros(n, dtype=int)
        self.steps = 0
        self.alive = np.ones(n, dtype=bool)
        self.fitness = np.zeros(n)
        self.end_step = np.zeros(n, dtype=int)
        self.crashed = np.zeros(n, dtype=bool)
        self.finished = np.zeros(n, dtype=bool)
        return self._obs(np.arange(n))

    def _obs(self, ids):
        """Observaciones de los coches `ids`: rayos normalizados + velocidad."""
        t, cfg = self.track, self.cfg
        rays = _rays(self.pos[ids], self.angle[ids], self.idx[ids], self.rel_angles,
                     t.wall_a, t.wall_e, self.local, t.n, cfg.max_range)
        return np.column_stack([rays / cfg.max_range, self.v[ids] / self.car.max_speed])

    def _locate(self, ids):
        t = self.track
        return _locate(self.pos[ids], self.idx[ids], t.center, t.seg_len, t.s, t.n, self.window)

    def step(self, actions):
        """Avanza un paso los coches vivos. `actions` (M, 2) para los vivos, en su orden.
        Devuelve las observaciones de los que siguen vivos (en el orden de self.alive)."""
        cfg, t, p = self.cfg, self.track, self.car
        ids = np.nonzero(self.alive)[0]
        steer = np.clip(actions[:, 0], -1, 1)
        throttle = np.clip(actions[:, 1], -1, 1)

        v = self.v[ids]
        v = v + (throttle * np.where(throttle >= 0, p.accel, p.brake) - p.drag * v) * cfg.dt
        v = np.maximum(v, 0.0)
        omega = np.minimum(p.max_turn_rate * np.minimum(v / 5.0, 1.0), p.max_lat_accel / np.maximum(v, 1e-6))
        ang = self.angle[ids] + steer * omega * cfg.dt
        self.v[ids], self.angle[ids] = v, ang
        self.pos[ids] += (v * cfg.dt)[:, None] * np.column_stack([np.cos(ang), np.sin(ang)])
        self.steps += 1

        i, s_new, lateral = self._locate(ids)
        ds = (s_new - self.s[ids] + t.length / 2) % t.length - t.length / 2
        self.idx[ids], self.s[ids] = i, s_new
        old = np.minimum(self.progress[ids], self.total_len)
        prog = self.progress[ids] + ds
        self.progress[ids] = prog
        reward = (np.minimum(prog, self.total_len) - old) / self.total_len

        improved = prog > self.best_progress[ids] + 1.0
        self.best_progress[ids[improved]] = prog[improved]
        self.last_improve[ids[improved]] = self.steps

        crashed = lateral > t.width / 2
        finished = prog >= self.total_len
        stuck = self.steps - self.last_improve[ids] > cfg.stuck_steps
        timeout = self.steps >= self.max_steps
        reward = np.where(crashed, reward - cfg.crash_penalty,
                          np.where(finished, reward + 1.0 - self.steps / self.max_steps, reward))
        self.fitness[ids] += reward

        done = crashed | finished | stuck | timeout
        self.crashed[ids] = crashed
        self.finished[ids] = finished & ~crashed
        self.end_step[ids[done]] = self.steps
        self.alive[ids[done]] = False
        still = ids[~done]
        return self._obs(still) if len(still) else np.zeros((0, cfg.n_rays + 1))


def simulate_batch(policy, track, n, config=None):
    """Corre n coches a la vez. `policy(obs, ids) -> acciones` recibe las
    observaciones de los coches vivos (M, I) y sus índices. Devuelve el fitness (n,)."""
    env = BatchEnv(track, n, config)
    obs = env.reset()
    while env.alive.any():
        ids = np.nonzero(env.alive)[0]
        obs = env.step(policy(obs, ids))
    return env.fitness


def evaluate_batch(policy, tracks, n, config=None):
    """Fitness medio en varias pistas de n coches a la vez (equivale a evaluate)."""
    return np.mean([simulate_batch(policy, t, n, config) for t in tracks], axis=0)
