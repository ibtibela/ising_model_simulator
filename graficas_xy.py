import numpy as np
import matplotlib.pyplot as plt
from vortices_xy import detectar_vortices

def graficar_xy(spins, title="Espines XY (flechas)"):
    """
    Dibuja los espines XY como flechas usando quiver.
    spins: array 2D de ángulos en radianes.
    """
    if spins.ndim != 2:
        raise ValueError("graficar_xy está pensado para redes 2D.")

    Lx, Ly = spins.shape

    # Coordenadas de la red
    X, Y = np.meshgrid(np.arange(Ly), np.arange(Lx))  # ojo: orden (x,y)

    # Componentes del vector (cos θ, sin θ)
    U = np.cos(spins)
    V = np.sin(spins)

    plt.figure(figsize=(6, 6))
    plt.quiver(X, Y, U, V, pivot='mid', color='black', angles='xy', scale_units='xy', scale=1)
    plt.title(title)
    plt.axis('equal')
    plt.xlim(-0.5, Ly - 0.5)
    plt.ylim(Lx - 0.5, -0.5)  # invertir eje y para que no se vea del revés
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()
    plt.show()
    


def graficar_xy_con_vortices(spins, title="Espines XY con vórtices"):
    """
    Dibuja espines XY como flechas y marca vórtices (+1) y antivórtices (-1).
    """
    if spins.ndim != 2:
        raise ValueError("graficar_xy_con_vortices está pensado para redes 2D.")

    Lx, Ly = spins.shape

    # Coordenadas de red
    X, Y = np.meshgrid(np.arange(Ly), np.arange(Lx))

    U = np.cos(spins)
    V = np.sin(spins)

    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 6))
    plt.quiver(X, Y, U, V, pivot='mid', color='black', angles='xy',
               scale_units='xy', scale=1)
    plt.title(title)
    plt.axis('equal')
    plt.xlim(-0.5, Ly - 0.5)
    plt.ylim(Lx - 0.5, -0.5)
    plt.xlabel("x")
    plt.ylabel("y")

    # Detectar vórtices
    vorticidad = detectar_vortices(spins)

    # Coordenadas de las plaquetas (centros)
    Xp, Yp = np.meshgrid(np.arange(Ly - 1) + 0.5,
                         np.arange(Lx - 1) + 0.5)

    # Vórtices (+1): rojo
    mask_v = (vorticidad == 1)
    plt.scatter(Xp[mask_v], Yp[mask_v], c='red', s=40, label='vórtice (+1)')

    # Antivórtices (-1): azul
    mask_av = (vorticidad == -1)
    plt.scatter(Xp[mask_av], Yp[mask_av], c='blue', s=40, label='antivórtice (-1)')

    if np.any(mask_v) or np.any(mask_av):
        plt.legend(loc='upper right')

    plt.tight_layout()
    plt.show()