# Fase 5, paso 1: muestra de arquitecturas entrenadas con el AG

**Qué se quería probar:** cómo se reparten el rendimiento en validación (R) y las conexiones (CA) de arquitecturas reales entrenadas con el AG, para elegir el peso α del fitness de la NAS, y cuánto cuesta cada entrenamiento. 40 arquitecturas distintas: 34 generadas con GBIM (gramática depurada, D = 18) y los 6 objetivos de la fase 4 (para incluir redes anchas y profundas, que GBIM casi no genera). Cada una se entrena una vez con el AG final (torneo 3, BLX-α 0.5, pm 0.05, σ 0.1, 50 individuos, generacional con 1 élite, 100 generaciones) y se elige el individuo con mejor R. Sin test.

**Resultado:**
- **Solo 14 de 40 terminan las dos pistas de validación** (16 con R > 1). Fallan sobre todo las de **salida sigmoid o relu** (no dan valores negativos: no giran a un lado ni frenan) y las que pasan por una neurona entre capas sigmoid.
- **Entre las que terminan, R va de 1.02 a 1.79**: las mejores (1.77–1.79) tienen al menos 3 neuronas en la capa más estrecha; las que pasan por una sola neurona terminan más despacio (1.53–1.61).
- **Las mejores conducen igual con tamaños muy distintos:** `n8 linear n3 tanh n2` (CA 30, R 1.788), `n8 relu n16 tanh n2` (160, 1.785), `n8 tanh n2 relu n9 tanh n2` (52, 1.780), `n8 relu n10 tanh n6 relu n4 linear n2` (172, 1.775), `n8 tanh n6 relu n4 tanh n2` (80, 1.773).
- **Coste:** mediana de 6.5 minutos por entrenamiento (máximo 18), sin relación con el tamaño de la red (correlación 0.01): depende de cuánto aguanta el coche en pista; las que chocan enseguida tardan 1 minuto. Las 40 tardaron unos 22 minutos con 11 procesos (~110 entrenamientos por hora).

**Elección de α:** el fitness es f = α·R/2 − (1−α)·CA/Ct, con Ct = 1 490 (conexiones máximas con la gramática depurada y D = 18). Multiplicado por 2/α (no cambia el orden) queda f' = R − λ·CA, con λ = 2(1−α)/(α·Ct) el valor de una conexión en unidades de R.
- *Cota inferior:* la red de 30 conexiones (1.788) y la de 172 (1.775) conducen igual; para que gane la pequeña, 142 conexiones deben costar más de 0.013: λ > 0.0001.
- *Cota superior:* una red de 10 conexiones que conduce claramente peor (1.589) no debe ganar a la de 30 (1.788): 20 conexiones no deben compensar 0.2 de R: λ < 0.01.
- Se elige **λ = 0.001 (100 conexiones = 0.1 de R)**, que da **α = 1 / (1 + λ·Ct/2) = 0.573**. Con λ entre 0.0005 y 0.002 (α entre 0.73 y 0.40) el orden de las mejores redes de la muestra no cambia; con λ = 0.005 (α = 0.21) ya ganan redes de 10 conexiones que conducen peor.

**Conclusión:** el rendimiento distingue arquitecturas, pero las que conducen bien empatan con tamaños muy distintos; con α = 0.573 gana la más pequeña entre las que conducen igual y nunca una que conduce peor. Una ejecución de la NAS (400 evaluaciones, menos las que ahorre la caché) costará unas 2.5–3.5 horas. Limitación: el R de cada arquitectura sale de un solo entrenamiento; en las redes que conducen bien es muy estable (± 0.004 entre semillas en la fase 3), pero en las que están en el límite puede infravalorarlas. Gráfica: `plots/rendimiento_y_coste.png` (R y minutos de entrenamiento frente a CA). Datos en `archs.csv`.
