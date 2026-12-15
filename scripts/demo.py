"""Demostración: el controlador final de la NAS frente al controlador hecho a mano.

Los dos coches corren a la vez en la misma pista (cada uno en su propio
entorno; no chocan entre sí). La red final es `n8 linear n2 linear n2` con los
pesos de su mejor entrenamiento en validación, los mismos de la evaluación final.

Uso:
  python scripts/demo.py [pista] [--x N]            # ventana; N = aceleración (1 = tiempo real)
  python scripts/demo.py [pista] --record out.mp4   # graba un vídeo sin abrir ventana (necesita ffmpeg)
Por defecto, test_tecnica. Espacio pausa, R reinicia, Esc sale.
"""
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FINAL = "n8 linear n2 linear n2"
TRAININGS = ROOT / "experiments" / "2026-12-03_nas_3ent_finalistas" / "entrenamientos"
SIZE, FPS = (1280, 720), 30
BG, ASPHALT, BORDER, TEXT, MUTED = (252, 252, 251), (217, 216, 212), (82, 81, 78), (11, 11, 11), (82, 81, 78)
CARS = [("NAS: " + FINAL, (42, 120, 214)), ("Controlador a mano", (235, 104, 52))]


def final_network():
    from src.nn import Network, str_to_word
    runs = [pickle.loads(p.read_bytes()) for p in TRAININGS.glob(f"{FINAL.replace(' ', '_')}__run*.pkl")]
    best = max(runs, key=lambda r: r["r_val"])  # elegido por validación, como en la evaluación final
    return Network(str_to_word(FINAL)).set_weights(np.array(best["weights"]))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    record = sys.argv[sys.argv.index("--record") + 1] if "--record" in sys.argv else None
    if record:
        args = [a for a in args if a != record]
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    speed = int(sys.argv[sys.argv.index("--x") + 1]) if "--x" in sys.argv else (3 if record else 1)
    import pygame
    from src.game import RacingEnv, load_track
    from src.game.controllers import make_rule_controller

    track = load_track(args[0] if args else "test_tecnica")
    controllers = [final_network(), make_rule_controller()]
    pygame.init()
    screen = pygame.display.set_mode(SIZE)
    pygame.display.set_caption(f"Demo: {track.name}")
    font, small = pygame.font.SysFont("arial", 26), pygame.font.SysFont("arial", 21)

    # Metros → píxeles, dejando arriba sitio para el rótulo.
    top, margin = 110, 30
    pts = np.vstack([track.left, track.right])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    scale = min((SIZE[0] - 2 * margin) / (hi[0] - lo[0]), (SIZE[1] - top - margin) / (hi[1] - lo[1]))
    off = np.array([(SIZE[0] - (hi[0] - lo[0]) * scale) / 2, top + (SIZE[1] - top - margin - (hi[1] - lo[1]) * scale) / 2])
    height = (hi[1] - lo[1]) * scale

    def px(p):
        q = (np.asarray(p) - lo) * scale
        q = np.atleast_2d(q)
        return np.column_stack([off[0] + q[:, 0], off[1] + height - q[:, 1]])

    background = pygame.Surface(SIZE)
    background.fill(BG)
    pygame.draw.polygon(background, ASPHALT, px(track.outer))
    pygame.draw.polygon(background, BG, px(track.inner))
    for b in (track.left, track.right):
        pygame.draw.lines(background, BORDER, True, px(b), 2)

    def reset():
        envs = [RacingEnv(track) for _ in controllers]
        return envs, [e.reset() for e in envs], [None] * len(envs), [[e.car.pos.copy()] for e in envs]

    envs, obs, done, trails = reset()
    dt = envs[0].cfg.dt
    steps, paused, running = 0, False, True
    clock = pygame.time.Clock()
    proc = None
    if record:
        proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                                 "-pix_fmt", "yuv420p", "-crf", "20", record], stdin=subprocess.PIPE)
    sim_per_frame = speed * round(1 / dt) / FPS  # pasos de simulación por fotograma
    acc, tail = 0.0, 0
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                paused = not paused
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                envs, obs, done, trails = reset()
                steps = 0
        if not paused:
            acc += sim_per_frame
            while acc >= 1:
                acc -= 1
                if all(done):
                    break
                steps += 1
                for i, (env, ctrl) in enumerate(zip(envs, controllers)):
                    if done[i]:
                        continue
                    obs[i], _, term, trunc, info = env.step(ctrl(obs[i]))
                    trails[i].append(env.car.pos.copy())
                    if term or trunc:
                        done[i] = (f"vuelta en {steps * dt:.1f} s" if info["finished"]
                                   else "choca" if info["crashed"] else "se para")

        screen.blit(background, (0, 0))
        for (name, color), env, trail in zip(CARS, envs, trails):
            if len(trail) > 1:
                pygame.draw.lines(screen, color, False, px(np.array(trail)), 2)
            car = env.car
            c, s = np.cos(car.angle), np.sin(car.angle)
            body = 2.2 * np.array([[3, 0], [-2, 1.5], [-2, -1.5]]) @ np.array([[c, s], [-s, c]]) + car.pos
            pygame.draw.polygon(screen, color, px(body))
        screen.blit(font.render(f"Pista de test: {track.name}   ·   t = {steps * dt:5.1f} s   ·   x{speed}", True, TEXT),
                    (24, 16))
        for k, ((name, color), env, d) in enumerate(zip(CARS, envs, done)):
            y = 54 + 26 * k
            pygame.draw.rect(screen, color, (24, y + 4, 16, 16))
            state = d or f"{env.car.v * 3.6:5.0f} km/h   {env.progress / env.total_len:5.0%}"
            screen.blit(small.render(f"{name}:  {state}", True, MUTED), (48, y))
        pygame.display.flip()

        if proc:
            proc.stdin.write(pygame.image.tostring(screen, "RGB"))
            if all(done):
                tail += 1
                running = tail < 2 * FPS  # 2 s con el resultado en pantalla
        else:
            clock.tick(FPS)
    if proc:
        proc.stdin.close()
        proc.wait()
    pygame.quit()


if __name__ == "__main__":
    main()
