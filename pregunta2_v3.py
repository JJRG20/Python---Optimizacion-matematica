# Pregunta 2

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("Pregunta 2")
print()

print("Encontrar el mínimo de la función de Rosenbrock:")
print("f(x, y) = (1 - x)^2 + 100*(y - x^2)^2")
print("Punto inicial: (-1, -1)")
print()

# Función de Rosenbrock
def rosenbrock(x):
    return (1 - x[0])**2 + 100*(x[1] - x[0]**2)**2

# Gradiente de la función de Rosenbrock
def grad_rosenbrock(x):
    dx = -2*(1 - x[0]) - 400*x[0]*(x[1] - x[0]**2)
    dy = 200*(x[1] - x[0]**2)
    return np.array([dx, dy])

# Descenso de gradiente con tasa de aprendizaje fija
def dg_fijo(x_actual, alpha, max_iter, tol):
    x_historial = [x_actual.copy()]
    f_historial = [rosenbrock(x_actual)]
    alpha_historial = [alpha]
    for k in range(max_iter):
        grad = grad_rosenbrock(x_actual)
        x_nuevo = x_actual - alpha*grad
        x_historial.append(x_nuevo.copy())
        f_historial.append(rosenbrock(x_nuevo))
        alpha_historial.append(alpha)
        criterio_grad = np.linalg.norm(grad_rosenbrock(x_nuevo))
        criterio_cambio = np.linalg.norm(x_nuevo - x_actual)
        if criterio_grad < tol or criterio_cambio < tol:
            break
        x_actual = x_nuevo
    
    return x_nuevo, np.array(x_historial), np.array(f_historial), np.array(alpha_historial)

# Decaimiento por tiempo: alpha_k = alpha_0/(1 + k*tau)
def dg_tiempo(x_actual, alpha_0, tau, max_iter, tol):
    x_historial = [x_actual.copy()]
    f_historial = [rosenbrock(x_actual)]
    alpha_historial = [alpha_0]
    for k in range(max_iter):
        alpha_k = alpha_0/(1 + k*tau)
        alpha_historial.append(alpha_k)
        grad = grad_rosenbrock(x_actual)
        x_nuevo = x_actual - alpha_k*grad
        x_historial.append(x_nuevo.copy())
        f_historial.append(rosenbrock(x_nuevo))
        criterio_grad = np.linalg.norm(grad_rosenbrock(x_nuevo))
        criterio_cambio = np.linalg.norm(x_nuevo - x_actual)
        if criterio_grad < tol or criterio_cambio < tol:
            break
        x_actual = x_nuevo
    
    return x_nuevo, np.array(x_historial), np.array(f_historial), np.array(alpha_historial)

# Decaimiento por pasos: alpha_k = alpha_0*d^(floor(k/s))
def dg_pasos(x_actual, alpha_0, d, s, max_iter, tol):
    x_historial = [x_actual.copy()]
    f_historial = [rosenbrock(x_actual)]
    alpha_historial = [alpha_0]
    for k in range(max_iter):
        alpha_k = alpha_0*(d**(k // s))  # Floor division
        alpha_historial.append(alpha_k)
        grad = grad_rosenbrock(x_actual)
        x_nuevo = x_actual - alpha_k*grad
        x_historial.append(x_nuevo.copy())
        f_historial.append(rosenbrock(x_nuevo))
        criterio_grad = np.linalg.norm(grad_rosenbrock(x_nuevo))
        criterio_cambio = np.linalg.norm(x_nuevo - x_actual)
        if criterio_grad < tol or criterio_cambio < tol:
            break
        x_actual = x_nuevo
    
    return x_nuevo, np.array(x_historial), np.array(f_historial), np.array(alpha_historial)

# Decaimiento exponencial: alpha_k = alpha_0*e^(-k*tau)
def dg_exponencial(x_actual, alpha_0, tau, max_iter, tol):
    x_historial = [x_actual.copy()]
    f_historial = [rosenbrock(x_actual)]
    alpha_historial = [alpha_0]
    for k in range(max_iter):
        alpha_k = alpha_0*np.exp(-k*tau)
        alpha_historial.append(alpha_k)
        grad = grad_rosenbrock(x_actual)
        x_nuevo = x_actual - alpha_k*grad
        x_historial.append(x_nuevo.copy())
        f_historial.append(rosenbrock(x_nuevo))
        criterio_grad = np.linalg.norm(grad_rosenbrock(x_nuevo))
        criterio_cambio = np.linalg.norm(x_nuevo - x_actual)
        if criterio_grad < tol or criterio_cambio < tol:
            break
        x_actual = x_nuevo
    
    return x_nuevo, np.array(x_historial), np.array(f_historial), np.array(alpha_historial)

# Experimentación

# Parámetros iniciales
x_inicial = np.array([-1, -1])
alpha_0 = 0.002
max_iter = 10000
tol = 1e-6

# Parámetros de decaimiento
tau = alpha_0/max_iter
d = 0.5
s = 2000

# Ejecutar los algoritmos
r_fijo = dg_fijo(x_inicial.copy(), alpha_0, max_iter, tol)
r_tiempo = dg_tiempo(x_inicial.copy(), alpha_0, tau, max_iter, tol)
r_pasos = dg_pasos(x_inicial.copy(), alpha_0, d, s, max_iter, tol)
r_exponencial = dg_exponencial(x_inicial.copy(), alpha_0, tau, max_iter, tol)

# Tabla comparativa
resultados = {'Estrategia': ['Alpha fijo',
                             'Decaimiento por tiempo',
                             'Decaimiento por pasos',
                             'Decaimiento exponencial'],
              'x_final': [f"({r_fijo[0][0]:.6f}, {r_fijo[0][1]:.6f})",
                          f"({r_tiempo[0][0]:.6f}, {r_tiempo[0][1]:.6f})",
                          f"({r_pasos[0][0]:.6f}, {r_pasos[0][1]:.6f})",
                          f"({r_exponencial[0][0]:.6f}, {r_exponencial[0][1]:.6f})"],
              'f(x,y)_final': [f"{r_fijo[2][-1]:.6e}",
                               f"{r_tiempo[2][-1]:.6e}",
                               f"{r_pasos[2][-1]:.6e}",
                               f"{r_exponencial[2][-1]:.6e}"],
              'Iteraciones': [len(r_fijo[1]) - 1,
                              len(r_tiempo[1]) - 1,
                              len(r_pasos[1]) - 1,
                              len(r_exponencial[1]) - 1]
}

df = pd.DataFrame(resultados)

print("Tabla comparativa")
print(df.to_string(index=False))
print("-"*70)

# Visualizaciones

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfico de evolución de f(x, y)
ax1 = axes[0]
ax1.semilogy(range(len(r_fijo[2])), r_fijo[2], 
             label='Alpha fijo', linewidth=2, alpha=0.8)
ax1.semilogy(range(len(r_tiempo[2])), r_tiempo[2], 
             label='Decaimiento por tiempo', linewidth=2, alpha=0.8)
ax1.semilogy(range(len(r_pasos[2])), r_pasos[2], 
             label='Decaimiento por pasos', linewidth=2, alpha=0.8)
ax1.semilogy(range(len(r_exponencial[2])), r_exponencial[2], 
             label='Decaimiento exponencial', linewidth=2, alpha=0.8)

ax1.set_xlabel('Iteración', fontsize=11)
ax1.set_ylabel('f(x, y) [escala logarítmica]', fontsize=11)
ax1.set_title('Evolución del valor de la función de Rosenbrock', fontsize=12, fontweight='bold')
ax1.legend(loc='best', fontsize=9)
ax1.grid(True, alpha=0.3)

# Gráfico de evolución de alpha_k
ax2 = axes[1]
iteraciones_max = max(len(r_tiempo[3]), len(r_pasos[3]), len(r_exponencial[3]))
ax2.plot(range(len(r_tiempo[3])), r_tiempo[3], 
         label='Decaimiento por tiempo', linewidth=2, alpha=0.8)
ax2.plot(range(len(r_pasos[3])), r_pasos[3], 
         label='Decaimiento por pasos', linewidth=2, alpha=0.8)
ax2.plot(range(len(r_exponencial[3])), r_exponencial[3], 
         label='Decaimiento exponencial', linewidth=2, alpha=0.8)

ax2.set_xlabel('Iteración', fontsize=11)
ax2.set_ylabel('Tasa de aprendizaje (alpha_k)', fontsize=11)
ax2.set_title('Evolución de la tasa de aprendizaje', fontsize=12, fontweight='bold')
ax2.legend(loc='best', fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Conclusiones
print("Conclusiones")
print()
print("1. Convergencia:")
print(f"   - Alpha fijo: {len(r_fijo[1])-1} iteraciones")
print(f"   - Decaimiento por tiempo: {len(r_tiempo[1])-1} iteraciones")
print(f"   - Decaimiento por pasos: {len(r_pasos[1])-1} iteraciones")
print(f"   - Decaimiento exponencial: {len(r_exponencial[1])-1} iteraciones")
print()
print("2. Mejor estrategia:")
peor_idx = np.argmax([len(r_fijo[1]), len(r_tiempo[1]), len(r_pasos[1]), len(r_exponencial[1])])
estrategias_nombres = ['Alpha fijo', 'Decaimiento por tiempo', 'Decaimiento por pasos', 'Decaimiento exponencial']
print("   - Se intentó determinar la mejor estrategia, pero en su mayoría, todas presentaban")
print("     resultados muy parecidos. Por lo que se optó mejor identificar la peor estrategia")
print(f"     (mayor número de iteraciones), siendo esta {estrategias_nombres[peor_idx]}.")
print()
print("3. Análisis:")
print("""   - Para la función de Rosenbrock con alpha_0 = 0.002, una tasa constante o
     decaimiento suave funciona bien.

   - El decaimiento por pasos es demasiado agresivo: reduce Alpha en un 50%
     cada 2000 iteraciones, volviéndose demasiado pequeño prematuramente.

   - El decaimiento exponencial con Tau = 2e-7 es tan suave que es prácticamente
     equivalente a Alpha fijo durante las casi 8000 iteraciones.

   - Los parámetros de decaimiento importan más que la estrategia en sí. Con alpha_0
     tan pequeño (0.002), el decaimiento debe ser MUY gradual para este problema.""")
print("="*70)
