# Fase 6, paso 4: evaluación final en test

**Qué se quería probar:** cómo generaliza a circuitos nuevos el controlador encontrado por la NAS. Es la **única vez** que se usan las pistas de test (`test_tecnica`, `test_rapida`); la arquitectura final y los pesos se fijaron antes sin mirarlas. Se evalúan:
- el modelo final, `n8 linear n2 linear n2`, con los pesos de su mejor entrenamiento en validación (de los 10 de la reevaluación);
- como referencia, `n8 tanh n4 tanh n2` (la que mejor conduce en validación) y `n8 tanh n6 tanh n4 tanh n2` (red fija de 2 capas de la fase 3), del mismo modo, y el controlador hecho a mano;
- además, los 10 entrenamientos de cada arquitectura, para ver cómo generaliza la arquitectura y no un entrenamiento concreto.

Antes se comprobó el script en seco con las pistas de validación en el lugar de las de test: reproducía exactamente los R de validación.

**Modelos concretos (pesos del mejor entrenamiento en validación):**

| Modelo | CA | R entren. | R val | **R test** | test_tecnica | test_rapida |
|---|---|---|---|---|---|---|
| **`n8 linear n2 linear n2` (final)** | 20 | 1.778 | 1.786 | **1.777** | 1.767, vuelta en 30.8 s | 1.786, vuelta en 33.0 s |
| `n8 tanh n4 tanh n2` | 40 | 1.781 | 1.787 | 1.268 | 0.746, choca | 1.790, 32.4 s |
| `n8 tanh n6 tanh n4 tanh n2` | 80 | 1.778 | 1.786 | 1.781 | 1.771, 30.3 s | 1.792, 32.2 s |
| Controlador hecho a mano | — | 1.699 | 1.714 | 1.706 | 1.693, 40.6 s | 1.718, 43.6 s |

**Cada arquitectura, con sus 10 entrenamientos:**

| Arquitectura | R val | R test | R test mín. | Pares de test que terminan |
|---|---|---|---|---|
| `n8 linear n2 linear n2` | 1.770 | 1.710 ± 0.166 | 1.217 | 19/20 |
| `n8 tanh n4 tanh n2` | 1.780 | 1.723 ± 0.152 | 1.268 | 19/20 |
| `n8 tanh n6 tanh n4 tanh n2` | 1.767 | 1.711 ± 0.154 | 1.260 | 19/20 |

- **El modelo final generaliza:** termina las dos pistas de test con R 1.777 (1.786 en validación) y da la vuelta en 30.8 y 33.0 s, un 25 % más rápido que el controlador hecho a mano (40.6 y 43.6 s). En las trayectorias toma la cuerda de las curvas; el controlador a mano va más por el centro y más despacio.
- **Las tres arquitecturas generalizan igual:** en test, 1.71–1.72 de media y 19/20 pares terminados cada una. Las redes de 40 y 80 conexiones no generalizan mejor que el controlador lineal de 20.
- **Pequeña caída de validación a test** (1.77 → 1.71 de media): en cada arquitectura, uno de los 10 entrenamientos choca en una pista de test. Al modelo de 40 conexiones le ocurre justo con el entrenamiento que mejor iba en validación (1.787 en validación, choca en `test_tecnica`): un solo modelo puede engañar, y por eso se evalúan los 10.

**Conclusión:** el controlador final, una red lineal de 20 pesos encontrada por la NAS, iguala en validación y en test a redes 2–4 veces mayores y supera claramente al controlador hecho a mano. Datos: `resultados.json`, `test_por_entrenamiento.csv`; gráfica: `plots/trayectorias_test.png`.
