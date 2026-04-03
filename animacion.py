import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os
from matplotlib.animation import PillowWriter

def animar_termalizacion(spins, beta, neighbors_1, neighbors_2,
                         h, T_anim, units, J1=1.0, J2=0.0,
                         pasos=200, intervalo=50):

    # Temperatura reducida (siempre 1/beta)
    T_reduced = 1.0 / beta

    # Título inicial según unidades
    if units == "physical":
        titulo_base = f"Termalización — T = {T_anim:.2f} K"
    else:
        titulo_base = f"Termalización — T = {T_reduced:.2f} (reduced)"

    fig, ax = plt.subplots()
    # Mostrar correctamente en 1D o 2D
    if spins.ndim == 1:
        img = ax.imshow(spins.reshape(1, -1), cmap="cividis", vmin=-1, vmax=1)
    else:
        img = ax.imshow(spins, cmap="cividis", vmin=-1, vmax=1)    
    ax.set_title(titulo_base)
    ax.axis("off")

    def actualizar(frame):
        from Montecarlo import paso_monte_carlo
        paso_monte_carlo(spins, beta, neighbors_1, neighbors_2, h, J1, J2)
        # Actualizar correctamente en 1D o 2D
        if spins.ndim == 1:
            img.set_data(spins.reshape(1, -1))
        else:
            img.set_data(spins)
        # Actualizar título correctamente según unidades
        if units == "physical":
            ax.set_title(f"Termalización — T = {T_anim:.2f} K — Frame {frame}/{pasos}")
        else:
            ax.set_title(f"Termalización — T = {T_reduced:.2f} (reduced) — Frame {frame}/{pasos}")

        return [img]

    ani = animation.FuncAnimation(
        fig, actualizar, frames=range(pasos), interval=intervalo,
        blit=False, repeat=False
    )

    # Guardar GIF en la carpeta del script
    ruta = os.path.dirname(os.path.abspath(__file__))
    gif_path = os.path.join(ruta, "termalizacion.gif")
    ani.save(gif_path, writer=PillowWriter(fps=20))

    print("GIF guardado en:", gif_path)

    return ani