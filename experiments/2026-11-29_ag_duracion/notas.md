# Fase 3, paso 1: duración del AG y elección del individuo final

**Qué se quería probar:** cuántas generaciones necesita el AG de pesos y qué individuo hay que quedarse. AG base de la teoría: torneo k = 3, BLX-α 0.5 (pc = 1), mutación gaussiana con pm 0.05 y σ 0.1, reemplazo elitista, población 50 e inicialización en [−1, 1]. Se ejecuta durante 200 generaciones con dos redes fijas, `n8 tanh n4 tanh n2` (46 parámetros) y `n8 tanh n6 tanh n4 tanh n2` (92), y 10 semillas cada una. El fitness es la media en las 4 pistas de entrenamiento; en cada generación se mide al mejor individuo en las 2 de validación. Se comparan dos reglas para elegir el individuo: el mejor en validación hasta la generación G, o el mejor en entrenamiento de la generación G. Sin test.

**Resultado (R_val medio del individuo elegido · pares semilla-pista que terminan, de 20):**

| Red | Regla | G = 50 | G = 100 | G = 200 |
|---|---|---|---|---|
| 1 capa oculta | mejor en validación | 1.536 · 18 | 1.564 · 18 | 1.592 · 18 |
| 1 capa oculta | última generación | 1.156 · 12 | 0.915 · 9 | 0.854 · 8 |
| 2 capas ocultas | mejor en validación | 1.554 · 18 | 1.754 · 20 | 1.777 · 20 |
| 2 capas ocultas | última generación | 1.342 · 14 | 1.540 · 17 | 1.232 · 13 |

- **Sobreajuste:** el entrenamiento mejora de forma continua, pero la validación del mejor individuo salta de generación en generación entre ≈ 1.78 (termina) y ≈ 0.16 (choca). En 7 de los 20 entrenamientos, el individuo de la última generación choca en validación aunque alguno anterior terminaba. Quedarse con el de la última generación empeora cuanto más se entrena.
- **Duración:** con la regla del mejor en validación, el número de pares que terminan ya no cambia desde la generación 75–100. De 50 a 100 generaciones la mejora es clara (+0.11 de media, p < 0.001); de 100 a 200 es significativa pero pequeña: +0.026 de media y +0.009 de mediana, es decir, vueltas algo más rápidas, no vueltas nuevas terminadas.
- **Un entrenamiento fallido:** con la semilla 0, la red de una capa se queda en 0.54 en entrenamiento desde la generación 25 y no termina ninguna pista. Es una convergencia prematura del AG base, que se estudiará con los operadores (paso 2).

**Conclusión:** el individuo final se elige por validación, no por entrenamiento. 100 generaciones (5 050 evaluaciones) recogen casi todo lo alcanzable; doblarlas cuesta el doble por una mejora pequeña. Se usan 100 generaciones como presupuesto común en los pasos 2 y 3, y se revisará la duración con la configuración final. Gráficas: `plots/curvas.png` y `plots/reglas_de_eleccion.png`.
