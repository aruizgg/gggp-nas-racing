# Fase 4, paso 4: parámetros de la PGGG

**Qué se quería probar:** si algún parámetro mejora a la PGGG que salió del paso 3 (gramática depurada, GBIM, WX, GBM con pm 0.05, torneo k = 3, generacional con 1 élite, 20 individuos, D = 18). Cada variante cambia **un solo parámetro**, con el mismo presupuesto de evaluaciones (evaluaciones = población + (población − 1) × generaciones ≈ 400: 10 × 43, 20 × 20 y 40 × 9). Fitness artificial, 6 objetivos × 30 semillas; comparación con la base por la distancia final del mejor (permutación bilateral estratificada por objetivo). pm no se repite: en el paso 3, pm = 0.2 no difería de 0.05 (p = 0.18).

**Resultado (objetivos exactos, de 180 · distancia media · p frente a la base · exactos por objetivo: mínima, ancha, profunda estrecha, profunda ancha, cuello de botella, intermedia):**

| Grupo | Variante | Evaluaciones | Exactos | Distancia | p | Por objetivo |
|---|---|---|---|---|---|---|
| — | **base: 20 × 20, D = 18, k = 3** | 400 | **85** | **0.97** | — | 29 18 4 4 13 17 |
| Población | 10 × 43 | 397 | 71 | 1.13 | 0.22 | 28 11 7 2 11 12 |
| | 40 × 9 | 391 | 65 | 1.44 | **0.0001** | 30 18 0 0 5 12 |
| Profundidad máxima | D = 22 | 400 | 89 | 0.89 | 0.53 | 30 19 3 3 14 20 |
| k del torneo | k = 2 | 400 | 63 | 1.17 | 0.09 | 29 12 1 1 7 13 |
| | k = 5 | 400 | 78 | 0.93 | 0.80 | 29 13 6 3 17 10 |

- La base reproduce exactamente la variante depurada del paso 3 (85/180, 0.97).
- **Población:** con 40 individuos solo caben 9 generaciones y la búsqueda no avanza (no encuentra ningún objetivo profundo); es la única variante significativamente peor. Con 10 individuos hay más generaciones, pero menos diversidad, y queda algo por debajo sin significación.
- **D = 22:** ampliar el espacio de búsqueda no perjudica ni ayuda; D = 18 es la mínima que permite el objetivo de 16 neuronas.
- **k del torneo:** k = 2 tiende a ser peor (menos presión selectiva para un presupuesto tan corto; p = 0.09); k = 5 no difiere.

**Conclusión:** se mantienen los parámetros de la base: 20 individuos × 20 generaciones, D = 18, k = 3 (y pm = 0.05). Con esto queda cerrada la PGGG de la fase 4. Queda abierto probar poblaciones más grandes en la fase final, con más presupuesto, si el coste de la NAS real lo permite. Gráficas, una por grupo: `plots/poblacion.png`, `plots/profundidad_maxima.png` y `plots/k_del_torneo.png`.
