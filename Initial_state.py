import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def initial_state(L, dim=2, state= "random", modelo="ising", plot=True):
    shape = (L, L) if dim == 2 else (L,)
    if modelo == "ising":
        if state == "random":
            return np.random.choice([-1, 1], size=shape)
        return np.ones(shape) if state == "up" else -np.ones(shape)
    else:  # Modelo XY
        if state == "uniform":
            # Todos los espines apuntan al mismo ángulo (0 radianes)
            return np.zeros(shape)
    
        elif state == "random":
            # Espines completamente aleatorios
            return np.random.uniform(0, 2*np.pi, size=shape)
    
        else:
            # Por si el usuario escribe algo raro
            print(f"Aviso: estado '{state}' no reconocido en XY. Usando random.")
            return np.random.uniform(0, 2*np.pi, size=shape)    
    
    

def plot_state(spins, title="Estado del sistema"):
    """
    Blanco = +1 (up)
    Negro  = -1 (down)
    """
    # 1. Convertimos los spines (-1, 1) a índices (0, 1) para el mapa de colores
    # -1 se convierte en 0 (Negro)
    # +1 se convierte en 1 (Blanco)
    plot_data = ((spins + 1) // 2).astype(int)

    cmap = ListedColormap(["black", "white"])

    plt.figure(figsize=(10, 2) if spins.ndim == 1 else (5, 5))

    # Es vital usar vmin=0 y vmax=1
    if spins.ndim == 1:
        plt.imshow(plot_data.reshape(1, -1), cmap=cmap, aspect='auto', 
                   origin="lower", interpolation="nearest", vmin=0, vmax=1)
        plt.yticks([])
    else:
        plt.imshow(plot_data, cmap=cmap, origin="lower", 
                   interpolation="nearest", vmin=0, vmax=1)
        plt.yticks([])

    plt.title(title)
    plt.xticks([])
    plt.tight_layout()
    plt.show()


# ============================
# BLOQUE DE PRUEBA
# ============================
# ... (aquí van nuestras funciones initial_state y plot_state) ...

if __name__ == "__main__":
    L = 6 
    
    # --- PRUEBA 1D ---
    # 1. Generamos el estado y lo guardamos en 's1'
    s1 = initial_state(L, dim=1, state="random")
    s2 = initial_state(L, dim=1, state="down")
    s3 = initial_state(L, dim=1, state="up")
    # 2. Pasamos 's1' a la función de dibujo
    plot_state(s1, title="Cadena 1D Aleatoria")
    plot_state(s2, title="down")
    plot_state(s3, title="up")

    # --- PRUEBA 2D ---
    
    L_2d = 20
    s4 = initial_state(L, dim=2, state="random")
    s5 = initial_state(L, dim=2, state="down")
    s6 = initial_state(L, dim=2, state="up")
   # 2. Pasamos 's1' a la función de dibujo
    plot_state(s4, title="Cadena 1D Aleatoria")
    plot_state(s5, title="down")
    plot_state(s6, title="up")
