# Fase 3, paso 3: parámetros del AG real

**Qué se quería probar:** si algún parámetro del AG mejora a la base que salió del paso 2 (torneo k = 3, BLX-α 0.5 con pc = 1, mutación gaussiana con pm 0.05 y σ 0.1, reemplazo generacional con 1 élite, 50 individuos × 100 generaciones, individuo elegido por validación). Cada variante cambia **un solo parámetro**, con el mismo presupuesto (~4 950 evaluaciones; en el grupo de población, 30 × 170 y 100 × 49). Cada configuración entrena las dos redes de los pasos anteriores con 10 semillas: 20 entrenamientos por configuración y 240 en total. Dentro de cada grupo se comparan todas contra todas con una prueba de permutación bilateral sobre la media de R_val. Sin test.

**Resultado (R_val medio ± desviación de 20 · pares semilla-pista que terminan, de 40 · genes convergidos al final):**

| Parámetro | Variante | R_val | Pares | Conv. | Diferencias significativas (p < 0.05) |
|---|---|---|---|---|---|
| k del torneo | **base: k = 3** | **1.779 ± 0.004** | **40** | 8 % | mejor que k = 2 (p = 0.009) y que k = 5 (p < 0.001) |
| | k = 5 | 1.695 ± 0.177 | 38 | 36 % | frente a k = 2, p = 0.63 |
| | k = 2 | 1.645 ± 0.337 | 37 | 0 % | |
| α del BLX-α | **base: α = 0.5** | **1.779 ± 0.004** | **40** | 8 % | mejor que α = 0.25, 0.75 y 1 (p < 0.001 en los tres) |
| | α = 0.75 | 1.616 ± 0.249 | 38 | 0 % | entre las tres variantes, ninguna (p entre 0.29 y 0.65) |
| | α = 1 | 1.536 ± 0.303 | 37 | 0 % | |
| | α = 0.25 | 1.471 ± 0.516 | 34 | 59 % | |
| pm | **base: pm = 0.05** | **1.779 ± 0.004** | **40** | 8 % | mejor que pm = 0.01 (p < 0.001); frente a pm = 0.03, p = 0.053 |
| | pm = 0.03 | 1.774 ± 0.011 | 40 | 19 % | frente a pm = 0.01, p = 0.14 |
| | pm = 0.01 | 1.768 ± 0.015 | 40 | 47 % | |
| σ | **base: σ = 0.1** | **1.779 ± 0.004** | **40** | 8 % | mejor que σ = 0.05 (p < 0.001); frente a σ = 0.2, p = 0.33 |
| | σ = 0.2 | 1.775 ± 0.018 | 40 | 1 % | frente a σ = 0.05, p = 0.07 |
| | σ = 0.05 | 1.762 ± 0.025 | 40 | 37 % | |
| Población | **base: 50 × 100** | **1.779 ± 0.004** | **40** | 8 % | mejor que 30 × 170 (p = 0.041) y que 100 × 49 (p < 0.001) |
| | 30 × 170 | 1.774 ± 0.012 | 40 | 35 % | mejor que 100 × 49 (p = 0.006) |
| | 100 × 49 | 1.639 ± 0.275 | 38 | 0 % | |

- **Ninguna variante mejora a la base**, y 8 de las 11 son significativamente peores.
- **Exploración frente a explotación:** en k y en α, apartarse de la base hacia cualquiera de los dos lados empeora.
  - Las variantes que exploran más (k = 2, α = 0.75 y α = 1, población 100) dejan la población sin converger (0 %) y fallan pistas, sobre todo con la red de 2 capas: con el reemplazo generacional, que ya conserva la diversidad, la presión selectiva y la explotación se quedan cortas.
  - Las que explotan más (k = 5, α = 0.25) hacen converger la población antes de tiempo (36 % y 59 %) y alguna semilla se atasca.
- **α = 1 cambia de signo respecto al paso 2:** allí, con reemplazo elitista, era el mejor cruce (sin significación). Con el generacional, abrir más el intervalo de cruce sobra.
- **Mutación (pm y σ):** es el ajuste al que el AG es menos sensible. Todas las variantes terminan los 40 pares y las diferencias son de 0.005–0.018. Mutar menos (pm = 0.01, σ = 0.05) hace converger más la población y empeora un poco; σ = 0.2 no se distingue de la base.
- **Población:** con 100 individuos solo caben 49 generaciones y el AG no llega a explotar. Con 30 individuos converge más (35 %) y queda muy cerca de la base (diferencia de 0.006, significativa).

**Conclusión:** se mantiene la base sin cambios: torneo k = 3, BLX-α 0.5, pm 0.05, σ 0.1, 50 individuos y reemplazo generacional con 1 élite. Está en el equilibrio entre exploración y explotación, y todo lo que se aparta de él hacia un lado u otro empeora. Gráficas, una por parámetro: `plots/k_del_torneo.png`, `plots/alfa_del_BLX.png`, `plots/pm.png`, `plots/sigma.png` y `plots/poblacion.png`. Cada una muestra el R_val de cada entrenamiento, los genes convergidos y el mejor en entrenamiento frente a las evaluaciones, y al pie las comparaciones por parejas.
