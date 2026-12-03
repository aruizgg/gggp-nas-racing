# Fase 3, paso 2: operadores del AG real

**Qué se quería probar:** qué operador de la teoría conviene en cada etapa del AG de pesos. Se parte del AG base del paso 1 (torneo k = 3, BLX-α 0.5, mutación gaussiana con pm 0.05 y σ 0.1, reemplazo elitista, 50 individuos, 100 generaciones, individuo elegido por validación) y cada variante cambia **un solo operador**, con el mismo presupuesto (~5 050 evaluaciones; el estacionario hace 500 generaciones de 10 hijos). Cada configuración entrena las dos redes del paso 1 con 10 semillas: 20 entrenamientos por configuración y 220 en total. Dentro de cada grupo se comparan todas contra todas con una prueba de permutación bilateral sobre la media de R_val. La base reproduce exactamente el paso 1 a las 100 generaciones. Sin test.

**Resultado (R_val medio ± desviación de 20 · pares semilla-pista que terminan, de 40 · genes convergidos al final):**

| Grupo | Variante | R_val | Pares | Conv. | Diferencias significativas (p < 0.05) |
|---|---|---|---|---|---|
| Selección | torneo k = 2 | 1.723 ± 0.125 | 40 | 28 % | ninguna (frente a la base: p = 0.59; frente a la ruleta: p = 0.14) |
| | base: torneo k = 3 | 1.659 ± 0.346 | 38 | 42 % | |
| | ruleta | 1.594 ± 0.382 | 36 | 47 % | |
| Cruce | BLX-α 1 | 1.754 ± 0.030 | 40 | 26 % | mejor que el plano (p < 0.001) y que MMX (p < 0.001); frente a la base, p = 0.10 |
| | base: BLX-α 0.5 | 1.659 ± 0.346 | 38 | 42 % | mejor que el plano (p = 0.02) |
| | MMX | 1.460 ± 0.347 | 34 | 84 % | |
| | plano | 1.335 ± 0.547 | 31 | 87 % | |
| Mutación | base: pm 0.05 fija | 1.659 ± 0.346 | 38 | 42 % | ninguna (frente a pm dinámica: p = 0.44; frente a sin mutación: p = 0.29) |
| | pm dinámica | 1.554 ± 0.458 | 35 | 54 % | |
| | sin mutación | 1.522 ± 0.360 | 36 | 99 % | |
| Reemplazo | generacional con 1 élite | **1.779 ± 0.004** | **40** | 8 % | mejor que la base, el estacionario y el juicio final (p < 0.001 en los tres) |
| | juicio final (60 %) | 1.733 ± 0.054 | 40 | 29 % | frente a la base, p = 0.61 |
| | estacionario | 1.676 ± 0.299 | 38 | 50 % | frente a la base, p = 0.76 |
| | base: elitista | 1.659 ± 0.346 | 38 | 42 % | |

- **Exploración frente a explotación:** en todos los grupos, las variantes que más convergen (cruce plano 87 %, MMX 84 %, sin mutación 99 %) son las peores, y las que mantienen la población diversa (BLX-α 1 26 %, torneo k = 2 28 %, generacional 8 %) son las mejores.
- **Generacional con 1 élite:** los 20 entrenamientos terminan las dos pistas de validación, con una desviación de solo 0.004, y es el único cambio significativamente mejor que la base.
- **Juicio final:** con el umbral del 60 % se disparó en 11 de los 20 entrenamientos (hasta 18 veces). Mejora algo a la base sin significación y es peor que el generacional.
- **Mutación:** quitarla hace que la población converja casi del todo (99 %) y falle más; con reemplazo elitista, el cruce solo no mantiene la diversidad.

**Conclusión:** se adopta el reemplazo generacional con 1 élite y se mantiene el resto de la base. Torneo k = 2 y BLX-α 1 apuntan en la misma dirección (más exploración) pero no son significativos por separado; k y α se ajustarán en el paso 3, ya con el reemplazo generacional. No hace falta probar combinaciones de ganadores, porque solo hay uno. Gráficas, una por grupo: `plots/seleccion.png`, `plots/cruce.png`, `plots/mutacion.png` y `plots/reemplazo.png`. Cada una muestra el R_val de cada entrenamiento, los genes convergidos y el mejor en entrenamiento frente a las evaluaciones, y al pie las comparaciones por parejas.
