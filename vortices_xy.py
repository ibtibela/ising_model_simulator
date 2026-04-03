import numpy as np

def delta_theta(a, b):
    """
    Diferencia de ángulos manteniendo el resultado en (-pi, pi].
    """
    d = b - a
    d = (d + np.pi) % (2*np.pi) - np.pi
    return d

def detectar_vortices(spins):
    """
    Detecta vórtices (+1) y antivórtices (-1) en una red 2D de ángulos.
    Devuelve una matriz vorticidad de tamaño (Lx-1, Ly-1).
    """
    if spins.ndim != 2:
        raise ValueError("detectar_vortices está pensado para redes 2D.")

    Lx, Ly = spins.shape
    vorticidad = np.zeros((Lx - 1, Ly - 1), dtype=int)

    for i in range(Lx - 1):
        for j in range(Ly - 1):
            # Ángulos en la plaqueta (recorriendo el borde)
            theta_00 = spins[i, j]
            theta_10 = spins[i+1, j]
            theta_11 = spins[i+1, j+1]
            theta_01 = spins[i, j+1]

            d1 = delta_theta(theta_00, theta_10)
            d2 = delta_theta(theta_10, theta_11)
            d3 = delta_theta(theta_11, theta_01)
            d4 = delta_theta(theta_01, theta_00)

            suma = d1 + d2 + d3 + d4
            n_float = suma / (2*np.pi)
            
            # Valor absoluto del giro en unidades de 2π
            val = abs(n_float)
            
            # Solo aceptamos si está MUY cerca de 1
            if val > 0.9:
                vorticidad[i, j] = 1 if n_float > 0 else -1
            else:
                vorticidad[i, j] = 0    
                return vorticidad