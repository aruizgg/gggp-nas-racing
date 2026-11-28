"""Controladores hechos a mano (referencia para validar el entorno)."""
import numpy as np


def make_rule_controller(n_rays=7, k_steer=2.0, target_front=0.6):
    """Gira hacia el lado con más espacio y frena si el rayo frontal es corto.

    obs = [rayos normalizados (derecha → izquierda)..., velocidad normalizada].
    """
    half = n_rays // 2
    front = half  # el rayo central mira al frente

    def controller(obs):
        rays, v = obs[:n_rays], obs[n_rays]
        right, left = rays[:half].mean(), rays[-half:].mean()
        steer = np.clip(k_steer * (left - right), -1, 1)
        # Velocidad objetivo según el espacio libre delante.
        v_target = np.clip(rays[front] / target_front, 0.15, 1.0)
        throttle = np.clip(4.0 * (v_target - v), -1, 1)
        return np.array([steer, throttle])

    return controller
