"""Gramática G_I,O,F (Tema 4.2), árboles de derivación y tabla de longitudes (Tema 3.1).

    S ::= A H F Z        A ::= n^I        Z ::= n^O
    N ::= n N | n        F ::= f1 | f2 | ...
    H ::= H H | F N      (ambigua, la del Tema 4.2; la que se usa por defecto)
    H ::= F N H | F N    (depurada: lista de capas; genera las mismas palabras)

La palabra de un árbol son sus hojas de izquierda a derecha y se decodifica
con src.nn.decode.
"""
import math
from functools import lru_cache


class Node:
    """Nodo de un árbol de derivación. Las hojas son símbolos terminales."""

    __slots__ = ("symbol", "children")

    def __init__(self, symbol, children=None):
        self.symbol = symbol
        self.children = children or []

    def copy(self):
        return Node(self.symbol, [c.copy() for c in self.children])

    def depth(self):
        """Camino más largo hasta una hoja, sin contar la raíz (Tema 3.1)."""
        return 1 + max(c.depth() for c in self.children) if self.children else 0

    def word(self):
        if not self.children:
            return [self.symbol]
        return [s for c in self.children for s in c.word()]

    def nodes(self, depth=0, parent=None, index=None):
        """Recorre el árbol: (nodo, profundidad, padre, posición en el padre)."""
        yield self, depth, parent, index
        for i, c in enumerate(self.children):
            yield from c.nodes(depth + 1, self, i)

    def __repr__(self):
        return " ".join(self.word())


class Grammar:
    def __init__(self, n_inputs, n_outputs, activations=("relu", "tanh", "sigmoid", "linear"),
                 ambiguous=True):
        self.n_inputs, self.n_outputs = n_inputs, n_outputs
        self.activations = tuple(activations)
        self.ambiguous = ambiguous
        self.start = "S"
        self.productions = {
            "S": [("A", "H", "F", "Z")],
            "A": [("n",) * n_inputs],
            "Z": [("n",) * n_outputs],
            "H": [("H", "H"), ("F", "N")] if ambiguous else [("F", "N", "H"), ("F", "N")],
            "N": [("n", "N"), ("n",)],
            "F": [(a,) for a in self.activations],
        }
        self._compute_lengths()

    def is_terminal(self, symbol):
        return symbol not in self.productions

    def _compute_lengths(self):
        """Tabla de longitudes (Tema 3.1), por punto fijo:
        L(a) = 0 si a es terminal;  L(A ::= α) = 1 + máx L(B), B ∈ α;
        L(A) = mín de las longitudes de sus producciones."""
        self.length = {s: math.inf for s in self.productions}
        changed = True
        while changed:
            changed = False
            for s, prods in self.productions.items():
                best = min(self.production_length(p) for p in prods)
                if best < self.length[s]:
                    self.length[s], changed = best, True
        self.min_depth = self.length[self.start]  # d: profundidad mínima de un árbol

    def production_length(self, rhs):
        return 1 + max(0 if self.is_terminal(b) else self.length[b] for b in rhs)

    def variant(self):
        return "ambigua" if self.ambiguous else "depurada"

    def word_min_depth(self, word):
        """Profundidad mínima de un árbol de derivación de la palabra (la D mínima
        para poder generarla). Un H a profundidad P que deriva F N con k neuronas
        tiene su hoja más profunda en P + 1 + k; A, Z y la F de salida llegan a 2."""
        from src.nn import decode
        _, layers = decode(word)
        ks = [k for _, k in layers[:-1]]
        if not self.ambiguous:  # H ::= F N H | F N: la capa j cuelga del H a profundidad j
            return max(2, *(j + 1 + k for j, k in enumerate(ks, start=1)))

        @lru_cache(None)
        def cost(i, j):  # H ::= H H | F N: profundidad relativa mínima de un H con las capas i..j
            if i == j:
                return 1 + ks[i]
            return 1 + min(max(cost(i, s), cost(s + 1, j)) for s in range(i, j))

        return max(2, 1 + cost(0, len(ks) - 1))
