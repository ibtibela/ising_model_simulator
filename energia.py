import numpy as np

def calcular_energia(spins, neighbors_1, neighbors_2, h, J1=1.0, J2=0.0):
    """
    Calcula la energía total del sistema para 1D o 2D.
    Incluye primeros vecinos (J1) y segundos vecinos (J2 si existen).
    """
    energia_interaccion = 0.0

    # Caso 2D
    if spins.ndim == 2:
        L = spins.shape[0]
        for i in range(L):
            for j in range(L):
                s_i = spins[i, j]

                # Primeros vecinos
                for n_idx in neighbors_1[(i, j)]:
                    energia_interaccion += -J1 * s_i * spins[n_idx]

                # Segundos vecinos (solo si existen)
                if neighbors_2 is not None:
                    for n_idx in neighbors_2[(i, j)]:
                        energia_interaccion += -J2 * s_i * spins[n_idx]

    # Caso 1D
    else:
        L = spins.shape[0]
        for i in range(L):
            s_i = spins[i]

            # Primeros vecinos
            for n_idx in neighbors_1[i]:
                energia_interaccion += -J1 * s_i * spins[n_idx]

            # Segundos vecinos (solo si existen)
            if neighbors_2 is not None:
                for n_idx in neighbors_2[i]:
                    energia_interaccion += -J2 * s_i * spins[n_idx]

    # Evitar doble conteo
    energia_interaccion /= 2.0

    # Campo magnético
    energia_campo = -h * np.sum(spins)

    return energia_interaccion + energia_campo


def energia_xy(spins, neighbors_1, h, J1=1.0):
    """
    Energía del modelo XY:
    E = -J1 * sum_{<i,j>} cos(theta_i - theta_j)
        - h * sum_i cos(theta_i)
    """
    E = 0.0

    for idx, vecinos in neighbors_1.items():
        theta_i = spins[idx]
        for j in vecinos:
            theta_j = spins[j]
            E += -J1 * np.cos(theta_i - theta_j)

    # Campo externo (si lo usas)
    if h != 0:
        E += -h * np.sum(np.cos(spins))

    return E

