# Fase 6, paso 1: NAS con 10 semillas (20 × 20)

**Qué se quería probar:** qué arquitectura encuentra la NAS y si el resultado es consistente entre ejecuciones. PGGG de la fase 4 (gramática depurada, GBIM, WX, GBM pm 0.05, torneo 3, generacional con 1 élite, 20 individuos × 20 generaciones = 400 evaluaciones, D = 18) con el AG de la fase 3 como bucle interno (100 generaciones, un entrenamiento por arquitectura, `seed` = 0) y f = α·R/2 − (1−α)·CA/Ct, α = 0.573. 10 semillas de la PGGG (0–9). Las ejecuciones comparten la caché de arquitecturas entrenadas: como la semilla del AG interno se deriva de la palabra, el R de una arquitectura es el mismo en todas, y compartirla da el mismo resultado con menos entrenamientos. Sin test.

**Resultado (mejor arquitectura de cada semilla):**

| Semilla | Arquitectura | CA | R | f | Vistas | Entrenadas nuevas | Minutos |
|---|---|---|---|---|---|---|---|
| 0 | `n8 relu n2 linear n2` | 20 | 1.781 | 0.5045 | 70 | 70 | 106 |
| 1 | `n8 relu n2 linear n2` | 20 | 1.781 | 0.5045 | 44 | 28 | 41 |
| 2 | `n8 relu n2 linear n2` | 20 | 1.781 | 0.5045 | 76 | 45 | 56 |
| 3 | `n8 relu n2 linear n2` | 20 | 1.781 | 0.5045 | 61 | 27 | 37 |
| 4 | `n8 relu n2 linear n2` | 20 | 1.781 | 0.5045 | 44 | 17 | 36 |
| 5 | `n8 linear n2 tanh n2 linear n2` | 24 | 1.788 | 0.5055 | 76 | 44 | 91 |
| 6 | `n8 relu n2 linear n2` | 20 | 1.781 | 0.5045 | 52 | 27 | 29 |
| 7 | `n8 relu n2 linear n2` | 20 | 1.781 | 0.5045 | 55 | 21 | 48 |
| 8 | `n8 linear n3 tanh n2` | 30 | 1.788 | 0.5039 | 66 | 35 | 50 |
| 9 | `n8 tanh n2 linear n2` | 20 | 1.781 | 0.5045 | 59 | 13 | 47 |

- **Muy consistente:** 8 de 10 semillas eligen una capa oculta de 2 neuronas con salida lineal (7 relu, 1 tanh, que empatan en R); las otras dos, redes de la misma familia (2 capas de 2, o 1 capa de 3). f: media 0.5046, desviación 0.0004 (0.5039–0.5055).
- **10 mejores de todas las semillas:** `n8 linear n2 tanh n2 linear n2` (24, 1.788, 0.5055), `n8 relu n2 linear n2` (20, 1.781, 0.5045), `n8 tanh n2 linear n2` (20, 1.781, 0.5045), `n8 relu n2 linear n3 linear n2` (28, 1.787, 0.5039), `n8 linear n3 tanh n2` (30, 1.788, 0.5039), `n8 tanh n2 linear n3 linear n2` (28, 1.786, 0.5038), `n8 linear n2 linear n2 tanh n2` (24, 1.781, 0.5036), `n8 linear n2 tanh n3 linear n2` (28, 1.785, 0.5036), `n8 tanh n2 tanh n2` (20, 1.775, 0.5029), `n8 linear n2 linear n2` (20, 1.775, 0.5029). Entre la primera y la décima hay 0.0026 de f (≈ 0.013 de R), del orden del ruido de un entrenamiento.
- **Coste:** 327 arquitecturas distintas entrenadas en 9 horas (540 minutos de búsqueda). Sin la caché compartida habrían sido unas 700 (la suma de las vistas por semilla).

**Conclusión:** la NAS encuentra de forma consistente redes muy pequeñas (20–30 conexiones) que conducen tan bien como las redes fijas de la fase 3 (50–80 conexiones). Las finalistas están empatadas dentro del ruido de un entrenamiento; la arquitectura final se elegirá en el paso 3 reentrenándolas con varias semillas. Resultados por semilla en `s0/` … `s9/`; resumen en `resumen.csv`; todas las arquitecturas vistas, ordenadas por f, en `arquitecturas.csv`; caché en `cache.pkl`; gráfica: `plots/mejores_por_semilla.png`.
