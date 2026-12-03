"""Fitness artificial para validar la PGGG sin el juego (fase 4).

Mide lo lejos que está una arquitectura de una arquitectura objetivo; el óptimo
(fitness 0) es encontrarla exactamente.
"""
from src.nn import decode


def architecture_distance(word, target):
    """Distancia entre dos palabras, capa a capa (incluida la de salida):
    |Δ neuronas| + 1 si cambia la activación; una capa que sobra o falta cuesta
    sus neuronas + 1."""
    _, a = decode(word)
    _, b = decode(target)
    hidden_a, hidden_b = a[:-1], b[:-1]
    dist = int(a[-1][0] != b[-1][0])  # activación de salida
    for i in range(max(len(hidden_a), len(hidden_b))):
        if i < len(hidden_a) and i < len(hidden_b):
            (fa, ka), (fb, kb) = hidden_a[i], hidden_b[i]
            dist += abs(ka - kb) + int(fa != fb)
        else:
            dist += (hidden_a[i] if i < len(hidden_a) else hidden_b[i])[1] + 1
    return dist


def make_target_fitness(target):
    def fitness(word):
        return -float(architecture_distance(word, target))
    return fitness
