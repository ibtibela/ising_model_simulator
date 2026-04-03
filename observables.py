import numpy as np

def calcular_observables(energias, magnetizaciones, T, L, dim):
    """
    Extrae los promedios de la simulación[cite: 173, 174].
    """
    N = L * L if dim == 2 else L #Calculo el número de spines para normalizar
    beta = 1.0 / T
    
    e_media = np.mean(energias) / N
    # Magnetización media (parámetro de orden) [cite: 42, 43, 174]
    m_media = np.mean(np.abs(magnetizaciones)) / N
    
    # Calor específico: fluctuación de la energía [cite: 176]
    cv = (beta**2) * np.var(energias) / N
    
    # Susceptibilidad magnética: fluctuación de la magnetización [cite: 49, 175]
    chi = beta * np.var(np.abs(magnetizaciones)) / N
    
    return e_media, m_media, cv, chi