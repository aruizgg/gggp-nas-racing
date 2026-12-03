"""Conduce el coche con el teclado (flechas) o mira el controlador hecho a mano.

Uso:
  python scripts/play_manual.py [pista]          # teclado: ← → giran, ↑ acelera, ↓ frena
  python scripts/play_manual.py [pista] --auto   # controlador hecho a mano
R reinicia, Esc sale.
"""
import sys
from pathlib import Path

import numpy as np
import pygame

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.game import RacingEnv, load_track  # noqa: E402
from src.game.controllers import make_rule_controller  # noqa: E402
from src.game.render import Renderer  # noqa: E402


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    auto = "--auto" in sys.argv
    track = load_track(args[0] if args else "train_rapida")
    env = RacingEnv(track)
    ren = Renderer(track)
    ctrl = make_rule_controller(env.cfg.n_rays)
    clock = pygame.time.Clock()
    obs, fitness, status = env.reset(), 0.0, ""

    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                obs, fitness, status = env.reset(), 0.0, ""

        if not status:
            if auto:
                action = ctrl(obs)
            else:
                k = pygame.key.get_pressed()
                action = np.array([k[pygame.K_LEFT] - k[pygame.K_RIGHT],
                                   k[pygame.K_UP] - k[pygame.K_DOWN]], dtype=float)
            obs, r, term, trunc, info = env.step(action)
            fitness += r
            if term or trunc:
                motivo = "termina" if info["finished"] else "choca" if info["crashed"] else "fin de tiempo / parado"
                status = f"{motivo}: fitness = {fitness:.3f} (R para reiniciar)"

        ren.draw(env, status)
        clock.tick(int(1 / env.cfg.dt))  # tiempo real
    ren.close()


if __name__ == "__main__":
    main()
