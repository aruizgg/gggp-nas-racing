# Fase 3, paso 4: presupuesto del AG interno

**Qué se quería probar:** cuántas generaciones necesita el AG de pesos final, que es el que se usará dentro de la NAS. Las 100 generaciones se fijaron en el paso 1 con el reemplazo elitista; ahora el AG es el que salió de los pasos 2 y 3 (torneo k = 3, BLX-α 0.5 con pc = 1, mutación gaussiana con pm 0.05 y σ 0.1, reemplazo generacional con 1 élite, 50 individuos). Se ejecuta durante 200 generaciones con las dos redes de los pasos anteriores y 10 semillas (20 entrenamientos). Como el individuo final se elige por validación, de cada ejecución se obtiene lo que se habría elegido cortando en G = 10, 20, 30, 50, 75, 100, 150 y 200. Sin test.

**Resultado (individuo elegido por validación; R_val medio ± desviación de 20 · pares semilla-pista que terminan, de 40):**

| G | Evaluaciones | R_val | Pares | Diferencia con G = 200 |
|---|---|---|---|---|
| 10 | 540 | 0.648 ± 0.546 | 14 | −1.136 |
| 20 | 1 030 | 1.345 ± 0.438 | 31 | −0.439 |
| 30 | 1 520 | 1.587 ± 0.251 | 37 | −0.197 |
| 50 | 2 500 | 1.711 ± 0.179 | 39 | −0.073 |
| 75 | 3 725 | 1.767 ± 0.036 | 40 | −0.017 |
| **100** | **4 950** | **1.779 ± 0.004** | **40** | **−0.004** |
| 150 | 7 400 | 1.782 ± 0.003 | 40 | −0.001 |
| 200 | 9 850 | 1.784 ± 0.004 | 40 | — |

- **Criterio:** el previsto era el menor G que no fuera significativamente peor que G = 200 (prueba de permutación pareada por red y semilla). No sirve: como se elige el mejor en validación de las generaciones 0..G, el R_val elegido nunca baja al aumentar G, todas las diferencias pareadas tienen el mismo signo y cualquier mejora mínima sale significativa (de 150 a 200, +0.001 con p = 0.0001). Se usa un criterio práctico: el menor G en el que terminan todos los pares y la distancia a G = 200 es mínima y estable entre semillas.
- **G = 100** reproduce exactamente la base del paso 3 (1.779 ± 0.004). De 100 a 200 generaciones se gana 0.005 (vueltas algo más rápidas) al doble de coste.
- **G = 75** termina todos los pares con un 25 % menos de evaluaciones, pero la dispersión entre semillas es nueve veces mayor (0.036).
- **Por debajo de 75, la red de 2 capas se queda atrás:** con G = 50, 1.658 frente a 1.763 de la de 1 capa; con G = 30, 1.461 frente a 1.714. La red más grande necesita más generaciones.
- **Quedarse con el mejor en entrenamiento de la última generación** sigue oscilando: con G = 200 da 1.542 y 1.402, frente a 1.782 y 1.785 eligiendo por validación.

**Conclusión:** se mantienen 100 generaciones (4 950 evaluaciones). En la NAS, este resultado es el fitness con el que se comparan arquitecturas: un presupuesto corto favorecería a las redes que aprenden rápido (las pequeñas) frente a las que conducen mejor. Con 100, las dos redes llegan al mismo nivel con un ruido de ± 0.004. Si el coste de la NAS fuera excesivo, 75 generaciones es la alternativa medida. Gráficas: `plots/curvas.png` (mejor en entrenamiento, su validación y genes convergidos por generación) y `plots/reglas_de_eleccion.png` (R_val frente a G con las dos reglas de elección). Datos por G en `presupuesto.csv`.
