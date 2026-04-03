import numpy as np
from energia import energia_xy

def paso_monte_carlo(spins, beta, neighbors_1, neighbors_2, h, J1=1.0, J2=0.0):
    L = spins.shape[0]
    N = spins.size

    for _ in range(N):
        # Elegir un sitio aleatorio
        if spins.ndim == 2:
            i, j = np.random.randint(0, L), np.random.randint(0, L)
            idx = (i, j)
        else:
            idx = np.random.randint(0, L)

        s = spins[idx]

        # Primeros vecinos
        suma_vecinos_1 = sum(spins[n] for n in neighbors_1[idx])

        # Segundos vecinos
        if neighbors_2 is not None:
            suma_vecinos_2 = sum(spins[n] for n in neighbors_2[idx])
        else:
            suma_vecinos_2 = 0

        # ΔE
        delta_e = 2 * J1 * s * suma_vecinos_1 \
                + 2 * J2 * s * suma_vecinos_2 \
                + 2 * h * s

        # Regla de Metropolis
        if delta_e <= 0 or np.random.rand() < np.exp(-delta_e * beta):
            spins[idx] *= -1

    return spins


def paso_monte_carlo_xy(spins, beta, neighbors_1, h, J1=1.0, delta_max=0.5):
    """
    Un paso de Monte Carlo (Metropolis) para el modelo XY.
    spins: array 2D o 1D de ángulos en radianes.
    beta: 1/T
    delta_max: amplitud máxima del cambio propuesto.
    """

    # Elegir un sitio aleatorio
    idx = tuple(np.random.randint(n) for n in spins.shape)

    theta_old = spins[idx]

    # Proponer un nuevo ángulo
    delta = np.random.uniform(-delta_max, delta_max)
    theta_new = theta_old + delta

    # Asegurar que está en [0, 2π)
    theta_new = theta_new % (2*np.pi)

    # Calcular energía antes y después
    E_old = energia_xy(spins, neighbors_1, h, J1)
    
    # Aplicar temporalmente el cambio
    spins[idx] = theta_new
    E_new = energia_xy(spins, neighbors_1, h, J1)

    # ΔE
    dE = E_new - E_old

    # Aceptar o rechazar
    if dE > 0 and np.random.rand() > np.exp(-beta * dE):
        # Rechazar → volver al valor anterior
        spins[idx] = theta_old