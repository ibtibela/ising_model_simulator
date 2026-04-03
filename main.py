import numpy as np
import matplotlib.pyplot as plt

# Importación de tus funciones originales y los nuevos módulos
from first_neighbours import get_neighbors
from second_neighbours import get_second_neighbors
from Initial_state import initial_state
from energia import calcular_energia
from Montecarlo import paso_monte_carlo, paso_monte_carlo_xy
from observables import calcular_observables
from animacion import animar_termalizacion
from graficas_xy import graficar_xy, graficar_xy_con_vortices

def cargar_configuracion(nombre_archivo):
    """Lee los parámetros desde un archivo de texto con valores por defecto y avisos."""
    
    # ============================
    # VALORES POR DEFECTO
    # ============================
    defaults = {
        'dimension': 2,
        'tamaño_red': 20,
        'campo_magnetico': 0.0,
        'pasos_termalizacion': 1000,
        'pasos_montecarlo': 2000,
        'num_temperaturas': 40,
        't_inicial': 1.0,
        't_final': 3.0,
        'J1': 1.0,
        'J2': 0.0,
        'units': 'reduced',
        'J_physical': 1.0e-21,
        'usar_segundos_vecinos': 'no',
        'animar_termalizacion': 'no',
        'state': 'random',
        'model': 'ising'
    }
    params = {}

    try:
        with open(nombre_archivo, 'r', encoding='utf-8') as f:
            for linea in f:

                linea = linea.strip()

                # Ignorar líneas vacías o comentarios
                if not linea or linea.startswith('#'):
                    continue

                # Ignorar comentarios al final de la línea
                if '#' in linea:
                    linea = linea.split('#', 1)[0].strip()

                if ':' in linea:
                    clave, valor = linea.split(':', 1)
                    clave = clave.strip()
                    valor = valor.strip()

                    # Si el valor está vacío → usar default
                    if valor == "":
                        print(f"⚠️  Aviso: '{clave}' está vacío. Usando valor por defecto: {defaults[clave]}")
                        params[clave] = defaults[clave]
                        continue

                    # Claves que NO deben convertirse a float
                    claves_texto = ['usar_segundos_vecinos', 'animar_termalizacion', 'units', 'state', 'model']
                    if clave in claves_texto:
                        params[clave] = valor.lower()
                    else:
                        try:
                            params[clave] = float(valor)
                        except ValueError:
                            print(f"⚠️  Aviso: '{clave}' tiene un valor no numérico ('{valor}'). Usando valor por defecto: {defaults[clave]}")
                            params[clave] = defaults[clave]

        # ============================
        # COMPLETAR CLAVES FALTANTES
        # ============================
        for clave, valor_defecto in defaults.items():
            if clave not in params:
                print(f"⚠️  Aviso: Falta '{clave}' en el archivo. Usando valor por defecto: {valor_defecto}")
                params[clave] = valor_defecto

        return params

    except FileNotFoundError:
        print(f"❌ Error: No se encontró el archivo '{nombre_archivo}'")
        return None



    
def main():
    print("--- Simulación del Modelo de Ising desde Archivo ---")
    
    # Leer configuración
    config = cargar_configuracion("config.txt")

    if not config:
        return

    # Asignación de variables desde el diccionario
    dim = int(config['dimension'])
    L = int(config['tamaño_red'])
    h = config['campo_magnetico']
    pasos_term = int(config['pasos_termalizacion'])
    pasos_mc = int(config['pasos_montecarlo'])
    n_temps = int(config['num_temperaturas'])
    t_min = config['t_inicial']
    t_max = config['t_final']
    state = config['state']
    model = config['model']
    if model not in ['ising', 'xy']:
        print(f"❌ Error: modelo '{model}' no reconocido. Usa 'ising' o 'xy'.")
        return

    # ============================
    # CONVERSIÓN DE UNIDADES
    # ============================
    
    units = config.get("units", "reduced")
    J_physical = config.get("J_physical", 1.0e-21)
    
    if units == "physical":
        kB = 1.380649e-23
    
        # Temperaturas físicas (Kelvin) → reducidas
        t_min = (kB * t_min) / J_physical
        t_max = (kB * t_max) / J_physical
    
        # Campo físico (Tesla) → reducido
        h = h / J_physical
    
        # J1 siempre es 1.0 (relativo)
        J1 = 1.0
        # J2 ya es relativo → no se convierte
    
    else:
        kB = 1.0
        J1 = 1.0
    # Leer si se quiere ver la animación de la termalización
   
    animar_raw = config.get('animar_termalizacion', 'no')
    animar = str(animar_raw).strip().lower() in ['si', 's', 'yes', 'y', 'true', '1']


    # Leer si se usan segundos vecinos (si / no / etc.)
    usar_segundos_raw = config.get('usar_segundos_vecinos', 'no')
    usar_segundos = str(usar_segundos_raw).strip().lower() in ['si', 'sí', 's', 'yes', 'y', 'true', '1']
    
    # Construir vecinos
    neighbors_1 = get_neighbors(L, dim)
    
    if usar_segundos:
        neighbors_2 = get_second_neighbors(L, dim)
        J2 = config.get('J2', 0.0)   # lee J2 del archivo
    else:
        neighbors_2 = None
        J2 = 0.0
        
    print("--------------------------------------------------")
    print("Configuración cargada:")
    print(f"  Dimensión: {dim}D")
    print(f"  Tamaño de red: L = {L}")
    print(f"  Pasos Monte Carlo por temperatura = {pasos_mc}")
    print(f"  Initial state = {state}")
    print(f"  Modelo: {model}")
    
    # ============================
    # Unidades y parámetros físicos
    # ============================
    if units == "physical":
        print("  Unidades: FÍSICAS (Kelvin, Tesla → convertidas internamente)")
        print(f"  J_physical = {J_physical} J")
        print(f"  Campo magnético físico h = {config['campo_magnetico']} T")
        print(f"  Temperatura inicial: {config['t_inicial']} K")
        print(f"  Temperatura final:   {config['t_final']} K")
    else:
        print("  Unidades: REDUCIDAS (kB = 1, J1 = 1)")
        print(f"  Campo magnético reducido h = {h}")
        print(f"  Temperatura inicial: {t_min} (reduced)")
        print(f"  Temperatura final:   {t_max} (reduced)")
    
    # ============================
    # Segundos vecinos
    # ============================
    if usar_segundos:
        print("  Segundos vecinos: ACTIVADOS (modelo J1–J2)")
        print(f"  Valor de J2 = {J2}")
    else:
        print("  Segundos vecinos: DESACTIVADOS (solo primeros vecinos)")
        print("  Valor de J2 = 0 (forzado)")
    
    # ============================
    # J1
    # ============================
    print("  J1 = 1.0 (fijado como unidad de energía)")
    
    # ============================
    # Aviso sobre J2
    # ============================
    if usar_segundos:
        if J2 >= 1.0:
            print("  ⚠️ Advertencia: J2 ≥ J1 puede producir un modelo no realista o Tc muy alta.")
        else:
            print("  Recomendación: J2 < J1 produce un modelo más realista y estable.")    
    # Animación
    if animar:
        print("  Animación de termalización: ACTIVADA")
    else:
        print("  Animación de termalización: DESACTIVADA")
    
    print("--------------------------------------------------")       

    # ---------------------------------------------------------
    # Animación de termalización (si el usuario la quiere)
    # ---------------------------------------------------------
    
    if animar:
        print("Iniciando animación de termalización...")
    
        spins_anim = initial_state(L, dim, state=state, modelo=model, plot=False) 
        # Temperatura para mostrar en la animación
        if units == "physical":
            T_anim_display = config['t_inicial']   # Kelvin reales
        else:
            T_anim_display = t_min                 # Temperatura reducida
        
        beta_anim = 1.0 / t_min   # SIEMPRE se simula con temperatura reducida            
        ani = animar_termalizacion(
            spins_anim,
            beta_anim,
            neighbors_1,
            neighbors_2,
            h,
            T_anim_display,
            units,
            J1=1.0,
            J2=J2,
            pasos=300,
            intervalo=30
        )        
        plt.show()   
    if model == "ising":
    
        # Inicialización
        temperaturas = np.linspace(t_min, t_max, n_temps)
    
        # Convertir temperaturas reducidas → Kelvin solo para graficar
        if units == "physical":
            temperaturas_plot = [(J_physical * T) / kB for T in temperaturas]
        else:
            temperaturas_plot = temperaturas
    
        res = {'E': [], 'M': [], 'Cv': [], 'Chi': []}
    
        for T in temperaturas:
            beta = 1.0 / T
            spins = initial_state(L, dim, state=state, modelo=model, plot=False)
            # Termalización
            for _ in range(pasos_term):
                paso_monte_carlo(spins, beta, neighbors_1, neighbors_2, h, J1=1.0, J2=J2)
    
            # Producción
            e_lista, m_lista = [], []
            for _ in range(pasos_mc):
                paso_monte_carlo(spins, beta, neighbors_1, neighbors_2, h, J1=1.0, J2=J2)
                e_lista.append(calcular_energia(spins, neighbors_1, neighbors_2, h, J1=1.0, J2=J2))
                m_lista.append(np.sum(spins))
    
            e, m, cv, chi = calcular_observables(e_lista, m_lista, T, L, dim)
            if units == "physical":
                e = e * J_physical
    
            res['E'].append(e)
            res['M'].append(m)
            res['Cv'].append(cv)
            res['Chi'].append(chi)
    
            print(f"Procesada T = {T:.3f}")
    # ---------------------------------------------------------
    # Cálculo de Tc (solo existe en 2D)
    # ---------------------------------------------------------
    
        if dim == 2:
            idx_tc = np.argmax(res['Chi'])
            tc_estimada = temperaturas[idx_tc]
        
            if units == "physical":
                tc_fisica = (tc_estimada * J_physical) / kB
                print(f"\nTemperatura de Curie estimada: {tc_fisica:.4f} K")
            else:
                print(f"\nTemperatura de Curie estimada: {tc_estimada:.4f} (reduced)")
        
        else:
            # En 1D NO hay transición de fase
            print("\nEl modelo de Ising 1D no presenta transición de fase (Tc no definida).")    
        
        # Gráficas
        # ---------------------------------------------------------
    
        # Etiquetas según unidades
        if units == "physical":
            label_T = "Temperatura (K)"
            label_E = "Energía Media (J)"
            titulo_principal = f"Ising {dim}D: L={L}, h={config['campo_magnetico']} T  |  Energía en J, T en K"
        else:
            label_T = "Temperatura (reduced)"
            label_E = "Energía Media (reduced)"
            titulo_principal = f"Ising {dim}D: L={L}, h={h} (reduced)  |  Unidades reducidas"
    
        fig, axs = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(titulo_principal)
    
        # Energía
        axs[0, 0].plot(temperaturas_plot, res['E'], 'b-o')
        axs[0, 0].set_ylabel(label_E)
    
        # Magnetización
        axs[0, 1].plot(temperaturas_plot, res['M'], 'r-o')
        axs[0, 1].set_ylabel("Magnetización (adimensional)")
    
        # Calor específico
        axs[1, 0].plot(temperaturas_plot, res['Cv'], 'g-o')
        axs[1, 0].set_ylabel("Calor Específico (reduced)")
    
        # Susceptibilidad
        axs[1, 1].plot(temperaturas_plot, res['Chi'], 'y-o')
        axs[1, 1].set_ylabel("Susceptibilidad (reduced)")
    
        # Eje X para todas
        for ax in axs.flat:
            ax.set_xlabel(label_T)
            ax.grid(True, alpha=0.3)

        # ---------------------------------------------------------
        # Cuadrícula de estados finales para varias temperaturas
        # ---------------------------------------------------------
        if dim == 2 and model == "ising":

            temps_mostrar = np.linspace(t_min, t_max, 9)
            # Convertir temperaturas reducidas → Kelvin solo para mostrar
            if units == "physical":
                temps_mostrar_fisicas = [(J_physical * T) / kB for T in temps_mostrar]
            else:
                temps_mostrar_fisicas = temps_mostrar
            
            fig2, axs2 = plt.subplots(3, 3, figsize=(10, 10))
        
            if units == "physical":
                fig2.suptitle("Estados finales del sistema (Temperatura en K)")
            else:
                fig2.suptitle("Estados finales del sistema (Temperatura reducida)")
        
            for ax, T_fisica, T_reducida in zip(axs2.flat, temps_mostrar_fisicas, temps_mostrar):
            
                # SIEMPRE se simula con temperatura reducida
                beta = 1.0 / T_reducida
            
                spins_temp = initial_state(L, dim, state=state, modelo=model, plot=False)    
                for _ in range(pasos_term):
                    paso_monte_carlo(spins_temp, beta, neighbors_1, neighbors_2, h, J1=1.0, J2=J2)
            
                # Mostrar correctamente en 1D o 2D
                if spins_temp.ndim == 1:
                    ax.imshow(spins_temp.reshape(1, -1), cmap="cividis", vmin=-1, vmax=1)
                else:
                    ax.imshow(spins_temp, cmap="cividis", vmin=-1, vmax=1)    
                if units == "physical":
                    ax.set_title(f"T = {T_fisica:.2f} K")
                else:
                    ax.set_title(f"T = {T_reducida:.2f} (reduced)")
            
                ax.axis("off")
                
            plt.tight_layout()
            plt.show()
        
    elif model == "xy":
        print("\n--- MODELO XY ACTIVADO ---")
        print("Mostrando mapa de espines y función de correlación...")
    
        # 1. Estado inicial XY
        spins = initial_state(L, dim, state=state, modelo="xy", plot=False)
    
        # 2. Termalización XY (temporal, hasta que implementemos MC XY)
        total_term = pasos_term * L * L
        
        for paso in range(total_term):
            paso_monte_carlo_xy(spins, beta=1.0/t_min, neighbors_1=neighbors_1, h=h, J1=1.0)
        
            if paso % (total_term // 10 or 1) == 0:
                print(f"Progreso termalización XY: {100 * paso / total_term:.1f}%")        
        # 3. Graficar espines XY
        graficar_xy_con_vortices(spins, title=f"XY con vórtices (T = {t_min:.3f})")    
        # 4. Correlación angular
        # graficar_correlacion_xy(spins)

if __name__ == "__main__":
    main()