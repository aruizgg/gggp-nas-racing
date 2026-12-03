"""Red feed-forward densa construida a partir de una palabra de la gramática G_I,O,F.

Una palabra es una lista de tokens de la forma  n^I (F n^k)+ F n^O  (Tema 4.2):
cada grupo `F n...n` es una capa con su función de activación y su número de
neuronas, y el último grupo es la capa de salida. Ejemplo (I = 2, O = 1):

    ["n", "n", "tanh", "n", "n", "n", "linear", "n"]  ->  2 -> 3 (tanh) -> 1 (linear)
"""
import numpy as np

ACTIVATIONS = {
    "relu": lambda x: np.maximum(x, 0.0),
    "tanh": np.tanh,
    "sigmoid": lambda x: 0.5 * (1.0 + np.tanh(0.5 * x)),  # estable numéricamente
    "linear": lambda x: x,
}


def decode(word):
    """Palabra -> (nº de entradas, [(activación, nº de neuronas), ...]).

    La lista incluye las capas ocultas y, en último lugar, la de salida.
    """
    word = list(word)
    i = 0
    while i < len(word) and word[i] == "n":
        i += 1
    n_inputs = i
    if n_inputs == 0:
        raise ValueError("la palabra debe empezar por las neuronas de entrada (n^I)")

    layers = []
    while i < len(word):
        act = word[i]
        if act not in ACTIVATIONS:
            raise ValueError(f"se esperaba una función de activación y hay {act!r}")
        i += 1
        size = 0
        while i < len(word) and word[i] == "n":
            size += 1
            i += 1
        if size == 0:
            raise ValueError(f"la capa con activación {act!r} no tiene neuronas")
        layers.append((act, size))

    if len(layers) < 2:
        raise ValueError("la palabra debe tener al menos una capa oculta y la de salida")
    return n_inputs, layers


def word_to_str(word):
    """Representación compacta legible: ['n','n','tanh','n'] -> 'n2 tanh n1'."""
    n_inputs, layers = decode(word)
    return " ".join([f"n{n_inputs}"] + [f"{act} n{size}" for act, size in layers])


def str_to_word(text):
    """Inversa de word_to_str: 'n2 tanh n1' -> ['n','n','tanh','n']."""
    word = []
    for tok in text.split():
        word += ["n"] * int(tok[1:]) if tok.startswith("n") and tok[1:].isdigit() else [tok]
    decode(word)  # valida
    return word


class Network:
    """Red densa: cada capa está totalmente conectada con la anterior y tiene sesgos."""

    def __init__(self, word):
        self.word = list(word)
        self.n_inputs, self.layers = decode(self.word)
        self.n_outputs = self.layers[-1][1]
        sizes = [self.n_inputs] + [size for _, size in self.layers]
        self.shapes = list(zip(sizes[:-1], sizes[1:]))  # (entradas, salidas) de cada capa
        # Conexiones = nº de pesos (CA en la función de evaluación del Tema 4.2).
        self.n_connections = sum(a * b for a, b in self.shapes)
        self.n_params = self.n_connections + sum(b for _, b in self.shapes)
        self.weights = None

    def set_weights(self, vector):
        """Reparte el vector real del AG: para cada capa, W (fila a fila) y luego b."""
        vector = np.asarray(vector, dtype=float)
        if vector.shape != (self.n_params,):
            raise ValueError(f"se esperaban {self.n_params} parámetros y hay {vector.shape}")
        self.weights = []
        k = 0
        for n_in, n_out in self.shapes:
            W = vector[k:k + n_in * n_out].reshape(n_in, n_out)
            k += n_in * n_out
            b = vector[k:k + n_out]
            k += n_out
            self.weights.append((W, b))
        return self

    def __call__(self, x):
        """Propagación hacia delante. Sirve directamente como controlador: obs -> acción."""
        if self.weights is None:
            raise RuntimeError("faltan los pesos: llama antes a set_weights()")
        h = np.asarray(x, dtype=float)
        for (W, b), (act, _) in zip(self.weights, self.layers):
            h = ACTIVATIONS[act](h @ W + b)
        return h


class BatchNetwork:
    """La misma arquitectura con los pesos de N individuos a la vez (población del AG).

    `weights` es una matriz (N, n_params) con el mismo reparto que Network.set_weights.
    Llamada como política de simulate_batch: (obs de los coches vivos, sus índices) -> acciones.
    """

    def __init__(self, word, weights):
        self.net = Network(word)
        weights = np.asarray(weights, dtype=float)
        if weights.ndim != 2 or weights.shape[1] != self.net.n_params:
            raise ValueError(f"se esperaba una matriz (N, {self.net.n_params}) y hay {weights.shape}")
        self.layers = []
        k = 0
        for (n_in, n_out), (act, _) in zip(self.net.shapes, self.net.layers):
            W = weights[:, k:k + n_in * n_out].reshape(-1, n_in, n_out)
            k += n_in * n_out
            b = weights[:, k:k + n_out]
            k += n_out
            self.layers.append((W, b, ACTIVATIONS[act]))

    def __call__(self, obs, ids):
        h = np.asarray(obs, dtype=float)
        for W, b, f in self.layers:
            h = f(np.einsum("mi,mio->mo", h, W[ids]) + b[ids])
        return h
