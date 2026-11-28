"""Entorno de carreras con interfaz estilo Gymnasium (reset / step).

Observación (I = n_rays + 1): distancias de los rayos normalizadas a [0, 1] y
velocidad normalizada. Acción (O = 2): [giro, aceleración] en [-1, 1].

La suma de recompensas de un episodio es el rendimiento del coche:
    progreso (fracción de las vueltas pedidas, en [0, 1])
  − penalización si choca
  + bonus en [0, 1] si termina, mayor cuanto antes termine.
"""
from dataclasses import dataclass, field

import numpy as np

from .car import Car, CarParams
from .sensors import cast_rays, ray_angles


@dataclass
class EnvConfig:
    dt: float = 0.1
    n_rays: int = 7
    fov: float = np.pi            # rayos entre -90° y +90°
    max_range: float = 50.0
    laps: int = 1
    crash_penalty: float = 0.2
    min_avg_speed: float = 5.0    # define el límite de tiempo: laps·L / (min_avg_speed·dt) pasos
    stuck_steps: int = 50         # sin avanzar 1 m en este nº de pasos → fin del episodio
    car: CarParams = field(default_factory=CarParams)


class RacingEnv:
    def __init__(self, track, config=None):
        self.track = track
        self.cfg = config or EnvConfig()
        self.rel_angles = ray_angles(self.cfg.n_rays, self.cfg.fov)
        self.total_len = self.cfg.laps * track.length
        self.max_steps = int(self.total_len / (self.cfg.min_avg_speed * self.cfg.dt))
        self.obs_size = self.cfg.n_rays + 1
        self.action_size = 2
        # Solo se comprueban los segmentos de borde a menos de 2·max_range de
        # longitud de arco del coche: un rayo no puede alcanzar paredes más lejanas
        # sin atravesar antes un borde (mucho más rápido que mirar toda la pista).
        w = int(np.ceil(2 * self.cfg.max_range / track.seg_len.mean()))
        self.local = np.arange(-w, w + 1) if 2 * w + 1 < track.n else None

    def reset(self):
        t = self.track
        self.car = Car(t.start_pos, t.start_angle, self.cfg.car)
        self.idx, self.s, _ = t.locate(self.car.pos)
        self.progress = 0.0          # metros recorridos a lo largo de la línea central
        self.best_progress = 0.0
        self.last_improve = 0
        self.steps = 0
        return self._obs()

    def _obs(self):
        t = self.track
        if self.local is None:
            seg = slice(None)
        else:
            i = (self.idx + self.local) % t.n
            seg = np.concatenate([i, i + t.n])  # bordes izquierdo y derecho
        self.rays = cast_rays(self.car.pos, self.car.angle, self.rel_angles,
                              t.wall_a[seg], t.wall_b[seg], self.cfg.max_range, t.wall_e[seg])
        return np.append(self.rays / self.cfg.max_range,
                         self.car.v / self.cfg.car.max_speed)

    def step(self, action):
        cfg, t = self.cfg, self.track
        self.car.step(action[0], action[1], cfg.dt)
        self.steps += 1

        self.idx, s_new, lateral = t.locate(self.car.pos, hint=self.idx)
        ds = (s_new - self.s + t.length / 2) % t.length - t.length / 2  # avance con vuelta
        self.s = s_new
        old = min(self.progress, self.total_len)
        self.progress += ds
        reward = (min(self.progress, self.total_len) - old) / self.total_len

        if self.progress > self.best_progress + 1.0:
            self.best_progress = self.progress
            self.last_improve = self.steps

        crashed = lateral > t.width / 2
        finished = self.progress >= self.total_len
        stuck = self.steps - self.last_improve > cfg.stuck_steps
        timeout = self.steps >= self.max_steps

        if crashed:
            reward -= cfg.crash_penalty
        elif finished:
            reward += 1.0 - self.steps / self.max_steps

        terminated = crashed or finished
        truncated = (stuck or timeout) and not terminated
        info = {"crashed": crashed, "finished": finished, "stuck": stuck,
                "steps": self.steps, "progress": self.progress / self.total_len}
        obs = self._obs()
        return obs, reward, terminated, truncated, info
