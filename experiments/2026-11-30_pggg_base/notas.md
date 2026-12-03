# Fase 4, paso 2: PGGG base y duración

**Qué se quería probar:** si la PGGG base encuentra arquitecturas variadas y cuántas generaciones necesita. PGGG base: gramática ambigua (Tema 4.2), inicialización GBIM, cruce WX, mutación GBM con pm 0.05, torneo k = 3, reemplazo generacional con 1 élite, 20 individuos, D = 18. Fitness artificial: menos la distancia al objetivo. 6 objetivos (`minima`, `ancha`, `profunda_estrecha`, `profunda_ancha`, `cuello_botella`, `intermedia`; ver `config.json`) × 10 semillas, durante 100 generaciones (1 920 evaluaciones). Como el élite conserva al mejor, cada ejecución dice qué se habría logrado parando en G = 10, 20, 30, 50 y 100. Sin juego.

**Resultado (ejecuciones que encuentran el objetivo exacto, de 10 · distancia mediana del mejor):**

| Objetivo | G = 10 | G = 20 | G = 30 | G = 50 | G = 100 |
|---|---|---|---|---|---|
| minima | 10 · 0 | 10 · 0 | 10 · 0 | 10 · 0 | 10 · 0 |
| ancha | 6 · 0 | 8 · 0 | 8 · 0 | 8 · 0 | 8 · 0 |
| cuello_botella | 1 · 3 | 4 · 1 | 6 · 0 | 7 · 0 | 7 · 0 |
| intermedia | 1 · 1 | 2 · 1 | 2 · 1 | 2 · 1 | 6 · 0 |
| profunda_estrecha | 0 · 3 | 1 · 1 | 1 · 1 | 2 · 1 | 3 · 1 |
| profunda_ancha | 0 · 5 | 0 · 2 | 0 · 1 | 2 · 1 | 2 · 1 |
| **Total** | 18/60 · 2 | **25/60 · 1** | 27/60 · 0.5 | 31/60 · 0.5 | 36/60 · 0 |

- **La búsqueda llega a todo el espacio:** en 20 generaciones la distancia baja de 8–17 a 0–2 en todos los objetivos. La capa de 16 neuronas, lejísimos de la población inicial (GBIM genera casi siempre capas de 1–6 neuronas), se encuentra en 8 de 10 ejecuciones antes de la generación 12: WX intercambia trozos de la cadena `N ::= n N` cortados en puntos distintos y las capas crecen de golpe.
- **Lo difícil es el último paso:** muchas ejecuciones llegan pronto a distancia 1 (una neurona o una activación) y se quedan ahí decenas de generaciones (en `intermedia`, el salto a 0 llega entre las generaciones 70 y 95). Fallan sobre todo los objetivos profundos.
- **No es falta de diversidad:** la población mantiene un 60–90 % de arquitecturas distintas (salvo en `minima`, que converge al encontrarla). Lo que falta es un ajuste fino: GBM sustituye un subárbol entero por otro aleatorio y WX explora peor con gramáticas ambiguas (Tema 3.2).
- **Profundidad:** los árboles crecen hasta la que exige cada objetivo (≈ 16 en `ancha`, ≈ 3 en `minima`) y se estabilizan; no hay explosión de código por encima de lo necesario.

**Conclusión:** la PGGG base funciona en todos los objetivos. El presupuesto se fija en **G = 20 (400 evaluaciones)**: ahí ya ha hecho casi todo el recorrido (distancia mediana 1); de 20 a 100 generaciones pasa de 25 a 36 aciertos de 60 al quíntuple de coste. El paso 3 compara gramáticas y operadores buscando mejorar el ajuste fino. Gráficas: `plots/distancia_base.png` (un panel por objetivo) y `plots/encontrado_diversidad_base.png` (% encontrado, diversidad y profundidad). Datos por G en `cortes.csv`.
