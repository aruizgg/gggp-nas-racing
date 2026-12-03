# Fase 6, paso 3: reevaluación de las finalistas (NAS con un entrenamiento por arquitectura)

**Qué se quería probar:** cuál de las 10 mejores arquitecturas del paso 1 (`2026-12-01_nas_20x20`) es de verdad la mejor. Cada una se entrena con 10 semillas del AG final (run 0 = el entrenamiento que vio la NAS, runs 1–9 nuevos), junto con las dos redes fijas de la fase 3 como referencia; se ordenan por fitness medio (α = 0.573, Ct = 1 490) y se compara el R de cada una con el de la primera (permutación). Sin test.

**Resultado (R medio ± desviación de 10 entrenamientos · R mínimo · pares semilla-pista que terminan, de 20 · f medio · R que vio la NAS):**

| # | Arquitectura | Tipo | CA | R | R mín. | Pares | f | R NAS | p |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `n8 linear n2 linear n2` | finalista | 20 | 1.770 ± 0.021 | 1.710 | 20 | 0.5015 | 1.775 | — |
| 2 | `n8 linear n3 tanh n2` | finalista | 30 | 1.776 ± 0.010 | 1.755 | 20 | 0.5003 | 1.788 | 0.58 |
| 3 | `n8 tanh n2 tanh n2` | finalista | 20 | 1.764 ± 0.019 | 1.715 | 20 | 0.4997 | 1.775 | 0.52 |
| 4 | `n8 linear n2 tanh n3 linear n2` | finalista | 28 | 1.770 ± 0.016 | 1.728 | 20 | 0.4991 | 1.785 | 0.98 |
| 5 | `n8 tanh n4 tanh n2` | referencia | 40 | 1.781 ± 0.005 | 1.771 | 20 | 0.4988 | 1.786 | 0.08 |
| 6 | `n8 linear n2 linear n2 tanh n2` | finalista | 24 | 1.730 ± 0.053 | 1.637 | 20 | 0.4888 | 1.781 | 0.049 |
| 7 | `n8 tanh n6 tanh n4 tanh n2` | referencia | 80 | 1.767 ± 0.035 | 1.664 | 20 | 0.4833 | 1.777 | 0.82 |
| 8 | `n8 linear n2 tanh n2 linear n2` | finalista | 24 | 1.633 ± 0.425 | 0.357 | 18 | 0.4610 | 1.788 | 0.66 |
| 9 | `n8 tanh n2 linear n2` | finalista | 20 | 1.607 ± 0.453 | 0.251 | 18 | 0.4548 | 1.781 | 0.21 |
| 10 | `n8 relu n2 linear n3 linear n2` | finalista | 28 | 1.598 ± 0.455 | 0.244 | 18 | 0.4500 | 1.787 | 0.17 |
| 11 | `n8 tanh n2 linear n3 linear n2` | finalista | 28 | 1.535 ± 0.491 | 0.356 | 17 | 0.4318 | 1.786 | 0.31 |
| 12 | `n8 relu n2 linear n2` | finalista | 20 | 1.350 ± 0.574 | 0.256 | 15 | 0.3810 | 1.781 | 0.0009 |

- **Maldición del ganador:** todas las finalistas tenían en la NAS un R por encima de su media real. `n8 relu n2 linear n2`, la elegida por 7 de las 10 semillas, es la peor: falla 5 de 20 pares (R 1.350 ± 0.574). Es una red frágil que tuvo un entrenamiento afortunado.
- **La consistencia entre semillas del paso 1 era engañosa:** la semilla del AG interno se deriva de la palabra, así que todas las semillas de la PGGG veían el mismo R para cada arquitectura (el mismo entrenamiento afortunado).
- **Familia robusta:** las 4 primeras y la referencia de 40 conexiones terminan los 20 pares con R medio 1.76–1.78, sin diferencias significativas entre ellas (p ≥ 0.08). Las redes `… n2 linear n2` (relu o tanh de 2 neuronas hacia una capa lineal) son frágiles; las que terminan en tanh o son lineales de principio a fin, estables.

**Conclusión:** con un solo entrenamiento por arquitectura, la NAS premia redes frágiles. Se repite la búsqueda con el R medio de 3 entrenamientos (`2026-12-02_nas_3ent`). Gráfica: `plots/finalistas.png`. Datos: `ranking.csv`, `entrenamientos.csv`, `finalistas.json`.
