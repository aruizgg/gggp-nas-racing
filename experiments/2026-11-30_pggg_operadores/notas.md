# Fase 4, paso 3: gramática y operadores de la PGGG

**Qué se quería probar:** si alguna gramática u operador de la teoría mejora a la PGGG base del paso 2 (gramática ambigua, GBIM, WX, GBM con pm 0.05, torneo k = 3, generacional con 1 élite, 20 individuos, D = 18). Cada variante cambia **una sola cosa**, con el mismo presupuesto (400 evaluaciones: 20 × 20 en el generacional, 20 × 19 en el elitista y 20 + 2 × 190 en el estacionario). Fitness artificial (menos la distancia al objetivo), 6 objetivos × **30 semillas** (180 ejecuciones por variante). Cada variante se compara con la base por la distancia final del mejor, con una prueba de permutación bilateral estratificada por objetivo. Una primera ejecución con 10 semillas tampoco dio diferencias significativas; como cada ejecución tarda una fracción de segundo, se repitió con 30 (las semillas 0–9 son las mismas ejecuciones).

**No probado:** GBX. En G_I,O,F equivale a WX: GBX solo cruza un nodo con otro de símbolo distinto si la regla del padre tiene otra producción de igual longitud que difiere solo en esa posición, y aquí no ocurre nunca (`H ::= H H | F N` difieren en las dos posiciones; `N ::= n N | n` tienen longitudes distintas; S, A, Z y F tienen una sola producción). Lo comprueba `test_gbx_equivale_a_wx_en_esta_gramatica`.

**Resultado (objetivos exactos, de 180 · distancia media del mejor · p frente a la base · exactos por objetivo: mínima, ancha, profunda estrecha, profunda ancha, cuello de botella, intermedia):**

| Grupo | Variante | Exactos | Distancia | p | Por objetivo |
|---|---|---|---|---|---|
| — | base | 78 | 1.08 | — | 29 22 4 1 13 9 |
| Gramática | depurada | 85 | 0.97 | 0.50 | 29 18 4 4 13 17 |
| Mutación | sin mutación | 72 | 1.18 | 0.59 | 29 17 1 1 11 13 |
| | mutación estándar | 82 | 1.02 | 0.74 | 29 22 4 0 13 14 |
| | pm = 0.2 | 89 | 0.89 | 0.18 | 30 19 3 2 17 18 |
| Inicialización | estándar | 77 | 1.21 | 0.49 | 30 16 3 0 15 13 |
| Reemplazo | elitista | 88 | 0.94 | 0.40 | 30 17 7 1 15 18 |
| | estacionario | 76 | 1.07 | 1.00 | 30 10 9 2 13 12 |

- **Ninguna variante difiere significativamente de la base**, ni con 30 semillas. Con 400 evaluaciones, todas encuentran entre 72 y 89 objetivos exactos de 180.
- **Reemplazo:** el elitista y el estacionario reducen mucho la diversidad (del 57 % de arquitecturas distintas al final al 13 % y al 8 %), pero no encuentran más.
- **Gramática:** rinden igual en la búsqueda, pero no evalúan las mismas redes. De las 72 000 redes que evalúa cada una (6 objetivos × 30 semillas × 400), con la ambigua el 1.4 % tiene más de 6 capas ocultas y hay redes de hasta 86 capas; con la depurada, el 0.3 % y como mucho 11 capas. Las conexiones son parecidas (media 61, máximo 376 frente a 407).
- **Inicialización:** en esta gramática, la estándar (producciones equiprobables, descartando los árboles que superan D) y GBIM generan árboles de tamaño parecido; no hay diferencia en la búsqueda.

**Conclusión:** se mantienen los operadores de la base (GBIM, WX, GBM con pm 0.05, generacional con 1 élite) y se adopta la **gramática depurada**: no busca mejor, pero evita proponer redes absurdas de decenas de capas, que en la NAS real costarían un entrenamiento completo cada una, y reduce el espacio de búsqueda (Tema 3.1). Gráficas, una por grupo: `plots/gramatica.png`, `plots/mutacion.png`, `plots/inicializacion.png` y `plots/reemplazo.png` (distancia final de cada ejecución, % que ha encontrado el objetivo y diversidad frente a las evaluaciones; al pie, las comparaciones con la base).
