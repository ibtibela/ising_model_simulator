# -*- coding: utf-8 -*-
# -*- coding: utf-8 -*-
"""
Modelo de Ising 2D: módulo de primeros vecinos
----------------------------------------------

Genera la estructura de primeros vecinos para una red cuadrada NxN
bajo condiciones de contorno periódicas.

Para cada posición (i, j) devuelve las 4 posiciones vecinas:
    - Arriba
    - Abajo
    - Izquierda
    - Derecha

El resultado se devuelve como un diccionario:
    neighbors[(i, j)] = [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]

Este módulo NO calcula energías ni simula Monte Carlo;
solo proporciona la información topológica de la red.

@author:
@date:   Nov 2025
"""
def get_neighbors(L, dim=2):
    neighbors = {}
    if dim == 2:
        for i in range(L):
            for j in range(L):
                up = ((i - 1) % L, j)
                down = ((i + 1) % L, j)
                left = (i, (j - 1) % L)
                right = (i, (j + 1) % L)
                neighbors[(i, j)] = [up, down, left, right]
    else: # 1D
        for i in range(L):
            left = (i - 1) % L
            right = (i + 1) % L
            neighbors[i] = [left, right]
    return neighbors