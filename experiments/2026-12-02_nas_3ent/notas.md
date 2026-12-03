# Fase 6, paso 1 bis: NAS con 3 entrenamientos por arquitectura

**Qué se quería probar:** la NAS del paso 1, pero con el R de cada arquitectura igual a la **media de 3 entrenamientos** del AG (runs 0–2), para no premiar redes frágiles con un entrenamiento afortunado (paso 3). Misma PGGG (gramática depurada, GBIM, WX, GBM pm 0.05, torneo 3, generacional con 1 élite, 20 × 20, D = 18), mismo AG (100 generaciones), α = 0.573, 10 semillas de la PGGG (0–9). Los 327 entrenamientos del paso 1 se reutilizan como run 0. Cada entrenamiento se guardó en disco al terminar (`entrenamientos/`), y la ejecución se interrumpió y reanudó una vez (tras la semilla 7) sin repetir trabajo. Sin test.

**Resultado (mejor arquitectura de cada semilla):**

| Semilla | Arquitectura | CA | R (media de 3) | f | Vistas | Minutos |
|---|---|---|---|---|---|---|
| 0 | `n8 tanh n3 tanh n2` | 30 | 1.783 | 0.5024 | 62 | 141 |
| 1 | `n8 linear n2 linear n2` | 20 | 1.775 | 0.5028 | 47 | 89 |
| 2 | `n8 linear n2 linear n2` | 20 | 1.775 | 0.5028 | 55 | 47 |
| 3 | `n8 linear n2 linear n2` | 20 | 1.775 | 0.5028 | 62 | 92 |
| 4 | `n8 linear n2 linear n2` | 20 | 1.775 | 0.5028 | 42 | 44 |
| 5 | `n8 linear n2 linear n2` | 20 | 1.775 | 0.5028 | 57 | 77 |
| 6 | `n8 linear n3 tanh n2` | 30 | 1.784 | 0.5025 | 55 | 72 |
| 7 | `n8 tanh n3 tanh n2` | 30 | 1.783 | 0.5024 | 54 | 57 |
| 8 | `n8 tanh n3 tanh n2` | 30 | 1.783 | 0.5024 | 49 | 53 |
| 9 | `n8 linear n2 linear n2` | 20 | 1.775 | 0.5028 | 51 | 55 |

- **Todas las semillas acaban en la familia robusta** del paso 3: una capa oculta de 2–3 neuronas, lineal o tanh, con salida lineal o tanh. Ninguna elige las redes frágiles `… n2 linear n2`. f: 0.5027 ± 0.0002.
- **La más elegida (6/10) es el controlador lineal** `n8 linear n2 linear n2`; las otras dos ganadoras tienen 10 conexiones más y R algo mayor.
- **10 mejores de todas las semillas:** `n8 linear n2 linear n2` (20, 1.775, 0.5028), `n8 linear n3 tanh n2` (30, 1.784, 0.5025), `n8 tanh n3 tanh n2` (30, 1.783, 0.5024), `n8 tanh n2 tanh n2` (20, 1.772, 0.5021), `n8 tanh n3 linear n2` (30, 1.778, 0.5009), `n8 linear n3 linear n2` (30, 1.776, 0.5003), `n8 linear n4 linear n2` (40, 1.784, 0.4998), `n8 tanh n4 tanh n2` (40, 1.784, 0.4996; la red fija de 1 capa de la fase 3), `n8 relu n3 linear n2 tanh n2` (34, 1.776, 0.4993), `n8 tanh n3 linear n2 linear n2` (34, 1.775, 0.4989).
- **Coste:** 308 arquitecturas distintas, 1 058 entrenamientos (731 nuevos), unas 13 horas de búsqueda.

**Conclusión:** con 3 entrenamientos por arquitectura la NAS ya no premia redes frágiles y encuentra de forma consistente redes de una capa oculta de 2–3 neuronas. Las ganadoras siguen empatadas dentro del ruido; la arquitectura final se elige reevaluando las 10 mejores con 10 entrenamientos nuevos (runs 3–12), independientes de los que usó la NAS para seleccionarlas. Resumen en `resumen.csv`; todas las arquitecturas vistas en `arquitecturas.csv`; gráfica: `plots/mejores_por_semilla.png`.
