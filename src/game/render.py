"""Visualización opcional con pygame (no se usa durante el entrenamiento)."""
import numpy as np
import pygame

BG, ASPHALT, BORDER = (252, 252, 251), (217, 216, 212), (82, 81, 78)
CAR, RAY, TEXT = (42, 120, 214), (235, 104, 52), (11, 11, 11)


class Renderer:
    def __init__(self, track, size=(1000, 800), margin=30):
        pygame.init()
        self.screen = pygame.display.set_mode(size)
        pygame.display.set_caption(track.name)
        self.font = pygame.font.SysFont(None, 24)
        self.track = track
        # Escala y desplazamiento para encajar la pista en la ventana.
        pts = np.vstack([track.left, track.right])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        self.scale = min((size[0] - 2 * margin) / (hi[0] - lo[0]),
                         (size[1] - 2 * margin) / (hi[1] - lo[1]))
        self.lo, self.margin, self.h = lo, margin, size[1]

    def to_px(self, p):
        p = (np.asarray(p) - self.lo) * self.scale + self.margin
        return np.column_stack([p[..., 0], self.h - p[..., 1]]) if p.ndim > 1 else (p[0], self.h - p[1])

    def draw(self, env, text=""):
        t = self.track
        self.screen.fill(BG)
        pygame.draw.polygon(self.screen, ASPHALT, self.to_px(t.outer))
        pygame.draw.polygon(self.screen, BG, self.to_px(t.inner))
        for b in (t.left, t.right):
            pygame.draw.lines(self.screen, BORDER, True, self.to_px(b), 2)

        car = env.car
        for a, d in zip(env.rel_angles, env.rays):
            end = car.pos + d * np.array([np.cos(car.angle + a), np.sin(car.angle + a)])
            pygame.draw.line(self.screen, RAY, self.to_px(car.pos), self.to_px(end), 1)
        # Coche como triángulo apuntando en su dirección.
        c, s = np.cos(car.angle), np.sin(car.angle)
        body = np.array([[3, 0], [-2, 1.5], [-2, -1.5]]) @ np.array([[c, s], [-s, c]]) + car.pos
        pygame.draw.polygon(self.screen, CAR, self.to_px(body))

        info = f"v = {car.v:5.1f} m/s   progreso = {env.progress / env.total_len:6.1%}   {text}"
        self.screen.blit(self.font.render(info, True, TEXT), (10, 10))
        pygame.display.flip()

    def close(self):
        pygame.quit()


DEAD, LEADER, MUTED = (170, 169, 164), (235, 104, 52), (82, 81, 78)
# (fotogramas por segundo, pasos de simulación por fotograma); dt = 0.1 s → 10 pasos/s reales.
SPEEDS = [(10, 1), (20, 1), (60, 1), (60, 2), (60, 4), (60, 8), (60, 16)]


class PopulationRenderer:
    """Dibuja toda la población conduciendo a la vez, una pista por panel.

    Se usa como `on_step` de `simulate_population`. Teclas: espacio pausa,
    +/− velocidad, S salta el resto de la generación, F modo rápido (sin
    dibujar) hasta volver a pulsarla, Esc termina tras la generación actual.
    """

    def __init__(self, tracks, panel=500, header=78, margin=16):
        pygame.init()
        self.tracks = tracks
        self.panel, self.header = panel, header
        self.screen = pygame.display.set_mode((panel * len(tracks), panel + header))
        pygame.display.set_caption("Entrenamiento: AG real")
        self.font = pygame.font.SysFont(None, 22)
        self.small = pygame.font.SysFont(None, 19)
        self.clock = pygame.time.Clock()
        self.speed = 2
        self.paused = self.skip = self.fast = self.quit = False
        self.info = {}
        self.steps = 0

        # Transformación metros → píxeles de cada panel y fondo con las pistas dibujado una vez.
        self.view = []
        self.background = pygame.Surface(self.screen.get_size())
        self.background.fill(BG)
        for k, t in enumerate(tracks):
            pts = np.vstack([t.left, t.right])
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            scale = (panel - 2 * margin) / max(hi - lo)
            off = np.array([k * panel, header]) + (panel - (hi - lo) * scale) / 2
            self.view.append((lo, scale, off, (hi[1] - lo[1]) * scale))
            pygame.draw.polygon(self.background, ASPHALT, self.to_px(t.outer, k))
            pygame.draw.polygon(self.background, BG, self.to_px(t.inner, k))
            for b in (t.left, t.right):
                pygame.draw.lines(self.background, BORDER, True, self.to_px(b, k), 1)

    def to_px(self, p, k):
        """Metros → píxeles del panel k (en pantalla la y crece hacia abajo)."""
        lo, scale, off, height = self.view[k]
        q = (np.asarray(p) - lo) * scale
        return np.column_stack([off[0] + q[:, 0], off[1] + height - q[:, 1]])

    # --- control ------------------------------------------------------------
    def start_generation(self, info):
        """info: textos del rótulo (generación, mejor y media anteriores, referencia...)."""
        self.info, self.skip, self.steps = info, False, 0
        self._events()
        if self.fast or self.quit:
            self._draw_status("Modo rápido (F para volver a ver)" if self.fast else "Terminando...")

    def _events(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                self.quit = True
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif e.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    self.speed = min(self.speed + 1, len(SPEEDS) - 1)
                elif e.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    self.speed = max(self.speed - 1, 0)
                elif e.key == pygame.K_s:
                    self.skip = True
                elif e.key == pygame.K_f:
                    self.fast = not self.fast

    def __call__(self, envs, alive):
        self.steps += 1
        if self.quit or self.skip or self.fast:
            if self.steps % 25 == 0:
                self._events()
            return
        fps, per_frame = SPEEDS[self.speed]
        if self.steps % per_frame:
            return
        self._events()
        self._draw(envs, alive)
        self.clock.tick(fps)
        while self.paused and not self.quit:
            self._events()
            self._draw(envs, alive, paused=True)
            self.clock.tick(20)

    # --- dibujo -------------------------------------------------------------
    def _car(self, car, k, color, size):
        c, s = np.cos(car.angle), np.sin(car.angle)
        body = size * np.array([[3, 0], [-2, 1.5], [-2, -1.5]]) @ np.array([[c, s], [-s, c]]) + car.pos
        pygame.draw.polygon(self.screen, color, self.to_px(body, k))

    def _header(self, lines):
        y = 8
        for i, text in enumerate(lines):
            font = self.font if i == 0 else self.small
            self.screen.blit(font.render(text, True, TEXT if i < 2 else MUTED), (12, y))
            y += 24 if i == 0 else 21

    def _draw(self, envs, alive, paused=False):
        self.screen.blit(self.background, (0, 0))
        for k, row in enumerate(envs):
            # Muertos primero (debajo), vivos encima y el que va primero resaltado.
            for e, a in zip(row, alive[k]):
                if not a:
                    self._car(e.car, k, DEAD, 1.2)
            for e, a in zip(row, alive[k]):
                if a:
                    self._car(e.car, k, CAR, 1.5)
            lead = max(row, key=lambda e: e.progress)
            self._car(lead.car, k, LEADER, 2.2)
            label = f"{self.tracks[k].name}   vivos {alive[k].sum()}/{len(row)}   1.º: {lead.progress / lead.total_len:.0%}"
            self.screen.blit(self.small.render(label, True, TEXT), (k * self.panel + 12, self.header + 4))
        sim_t = self.steps * envs[0][0].cfg.dt
        speed = SPEEDS[self.speed][0] * SPEEDS[self.speed][1] // 10
        self._header([
            f"{self.info.get('title', '')}   ·   t = {sim_t:5.1f} s   ·   x{speed}" + ("   ·   PAUSA" if paused else ""),
            self.info.get("stats", ""),
            "[espacio] pausa   [+/−] velocidad   [S] saltar generación   [F] modo rápido   [Esc] terminar",
        ])
        pygame.display.flip()

    def _draw_status(self, msg):
        self.screen.blit(self.background, (0, 0))
        self._header([f"{self.info.get('title', '')}   ·   {msg}", self.info.get("stats", ""),
                      "[F] volver a ver   [Esc] terminar"])
        pygame.display.flip()

    def close(self):
        pygame.quit()
