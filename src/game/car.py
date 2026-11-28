"""Coche con física simple (modelo cinemático con límite de agarre lateral)."""
from dataclasses import dataclass

import numpy as np


@dataclass
class CarParams:
    accel: float = 12.0        # aceleración máxima (m/s²)
    brake: float = 25.0        # deceleración máxima al frenar (m/s²)
    drag: float = 0.4          # rozamiento proporcional a v → v_max = accel / drag = 30 m/s
    max_turn_rate: float = 2.5 # velocidad de giro máxima a baja velocidad (rad/s)
    max_lat_accel: float = 15.0  # agarre: aceleración lateral máxima (m/s²) → a alta velocidad gira menos
    max_speed: float = 30.0    # para normalizar la velocidad del sensor


class Car:
    def __init__(self, pos, angle, params=None):
        self.p = params or CarParams()
        self.pos = np.array(pos, dtype=float)
        self.angle = float(angle)
        self.v = 0.0

    def step(self, steer, throttle, dt):
        """Avanza un paso. `steer` y `throttle` en [-1, 1]; throttle < 0 frena."""
        steer = float(np.clip(steer, -1, 1))
        throttle = float(np.clip(throttle, -1, 1))
        p = self.p

        if throttle >= 0:
            self.v += (throttle * p.accel - p.drag * self.v) * dt
        else:
            self.v += (throttle * p.brake - p.drag * self.v) * dt
        self.v = max(self.v, 0.0)  # sin marcha atrás

        # Giro: proporcional a la velocidad (no gira parado) y limitado por el agarre
        # lateral (v·ω ≤ a_lat), lo que obliga a frenar antes de las curvas cerradas.
        omega_max = min(p.max_turn_rate * min(self.v / 5.0, 1.0),
                        p.max_lat_accel / max(self.v, 1e-6))
        self.angle += steer * omega_max * dt
        self.pos += self.v * dt * np.array([np.cos(self.angle), np.sin(self.angle)])
