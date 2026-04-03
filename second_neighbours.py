"""
Modelo de Ising 2D: módulo de segundos vecinos
----------------------------------------------

Genera la estructura de segundos vecinos para una red cuadrada NxN
bajo condiciones de contorno periódicas.

Para cada posición (i, j) devuelve las 4 posiciones diagonales:
    - Arriba–Izquierda
    - Arriba–Derecha
    - Abajo–Izquierda
    - Abajo–Derecha

El resultado se devuelve como un diccionario:
    second_neighbors[(i, j)] = [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]
"""

def get_second_neighbors(L, dim=2):
    second_neighbors = {}

    if dim == 2:
        for i in range(L):
            for j in range(L):
                up_left     = ((i - 1) % L, (j - 1) % L)
                up_right    = ((i - 1) % L, (j + 1) % L)
                down_left   = ((i + 1) % L, (j - 1) % L)
                down_right  = ((i + 1) % L, (j + 1) % L)

                second_neighbors[(i, j)] = [
                    up_left, up_right, down_left, down_right
                ]

    else:  # Caso 1D: los segundos vecinos son i-2 e i+2
        for i in range(L):
            left2  = (i - 2) % L
            right2 = (i + 2) % L
            second_neighbors[i] = [left2, right2]

    return second_neighbors