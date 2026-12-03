# Fase 6, paso 3 bis: reevaluación de las finalistas con entrenamientos nuevos

**Qué se quería probar:** cuál es la mejor de las 10 arquitecturas que encontró la NAS con 3 entrenamientos por arquitectura (`2026-12-02_nas_3ent`). Cada una se entrena con **10 semillas nuevas** del AG final (runs 3–12, que la NAS no usó, para que la elección no dependa de los entrenamientos que sirvieron para preseleccionarlas), junto con la red fija de 2 capas de la fase 3 como referencia (la de 1 capa, `n8 tanh n4 tanh n2`, ya estaba entre las 10). Se ordenan por fitness medio (α = 0.573, Ct = 1 490) y se compara el R de cada una con el de la primera (permutación). Reanudable: cada entrenamiento se guardó en disco. Sin test.

**Resultado (R medio ± desviación de 10 entrenamientos · R mínimo · pares semilla-pista que terminan, de 20 · f medio · R medio de 3 con el que la NAS vio la arquitectura · p frente a la primera):**

| # | Arquitectura | CA | R | R mín. | Pares | f | R NAS | p |
|---|---|---|---|---|---|---|---|---|
| 1 | `n8 linear n2 linear n2` | 20 | 1.770 ± 0.021 | 1.710 | 20 | **0.5016** | 1.775 | — |
| 2 | `n8 tanh n3 linear n2` | 30 | 1.776 ± 0.007 | 1.756 | 20 | 0.5003 | 1.778 | 0.62 |
| 3 | `n8 linear n3 tanh n2` | 30 | 1.774 ± 0.009 | 1.755 | 20 | 0.4997 | 1.784 | 0.83 |
| 4 | `n8 linear n3 linear n2` | 30 | 1.772 ± 0.017 | 1.724 | 20 | 0.4991 | 1.776 | 0.82 |
| 5 | `n8 tanh n4 tanh n2` | 40 | 1.780 ± 0.004 | 1.771 | 20 | 0.4985 | 1.784 | 0.12 |
| 6 | `n8 tanh n2 tanh n2` | 20 | 1.759 ± 0.021 | 1.715 | 20 | 0.4984 | 1.772 | 0.27 |
| 7 | `n8 linear n4 linear n2` | 40 | 1.778 ± 0.008 | 1.761 | 20 | 0.4980 | 1.784 | 0.43 |
| 8 | `n8 tanh n3 tanh n2` | 30 | 1.767 ± 0.026 | 1.694 | 20 | 0.4977 | 1.783 | 0.71 |
| 9 | `n8 tanh n3 linear n2 linear n2` | 34 | 1.737 ± 0.055 | 1.639 | 20 | 0.4881 | 1.775 | 0.11 |
| 10 | `n8 tanh n6 tanh n4 tanh n2` (referencia) | 80 | 1.767 ± 0.035 | 1.664 | 20 | 0.4834 | — | 0.81 |
| 11 | `n8 relu n3 linear n2 tanh n2` | 34 | 1.580 ± 0.475 | 0.162 | 18 | 0.4431 | 1.776 | 0.03 |

- **La maldición del ganador casi desaparece con 3 entrenamientos:** el R con que la NAS vio cada arquitectura supera al reevaluado en 0.002–0.016 (con un entrenamiento, hasta 0.43), y solo 1 de las 10 es frágil (la 11, significativamente peor), frente a 5 de 10 antes.
- **Las 8 primeras son equivalentes** (p ≥ 0.12): redes de una capa oculta de 2–4 neuronas que terminan los 20 pares.
- **Gana el controlador lineal por tamaño** (20 conexiones), no porque conduzca mejor; la que mejor conduce es `n8 tanh n4 tanh n2` (1.780 ± 0.004), con el doble de conexiones.

**Conclusión:** la arquitectura final es `n8 linear n2 linear n2` (criterio acordado: mayor fitness medio). Gráfica: `plots/finalistas.png`. Datos: `ranking.csv`, `entrenamientos.csv`, `finalistas.json`; los pesos de los 110 entrenamientos en `entrenamientos/`.
