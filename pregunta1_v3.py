# Pregunta 1

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("Pregunta 1")
print()

print("Encontrar el mínimo de la función:")
print("f(x, y) = (x^2 + y -11)^2 + (x + y^2 - 7)^2")
print("Punto inicial: (-2.5, 2.5)")
print()

# Función objetivo
def f_multi(x):
    return (x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2

# Gradiente de la función
def grad_f_multi(x):
    dx = 4*x[0]*(x[0]**2 + x[1] - 11) + 2*(x[0] + x[1]**2 - 7)
    dy = 2*(x[0]**2 + x[1] - 11) + 4*x[1]*(x[0] + x[1]**2 - 7)
    return np.array([dx, dy])

# Algoritmo de descenso de gradiente (GD)
def dg_multi(x_inicial, alpha, max_iter = 10000, tol = 1e-6):
    resultados = []
    trayectorias = []
    for k in range(len(alpha)):
        x_actual = x_inicial.copy()
        x_historial = np.array([x_actual])
        for i in range(max_iter):
            x_nuevo = x_actual - alpha[k]*grad_f_multi(x_actual)
            x_historial = np.vstack((x_historial, x_nuevo))
            criterio_1 = np.linalg.norm(grad_f_multi(x_nuevo))
            criterio_2 = np.linalg.norm(x_nuevo - x_actual)
            if (criterio_1 < tol or criterio_2 < tol):
                resultados.append({'Algoritmo': 'GD',
                                   'Alpha': alpha[k],
                                   'Gamma': np.nan,
                                   'x': x_nuevo[0],
                                   'y': x_nuevo[1],
                                   'f(x, y)': f_multi(x_nuevo),
                                   'Iteraciones': i + 1})
                trayectorias.append(x_historial)
                break
            x_actual = x_nuevo
        else:
            resultados.append({'Algoritmo': 'GD',
                               'Alpha': alpha[k],
                               'Gamma': np.nan,
                               'x': x_actual[0],
                               'y': x_actual[1],
                               'f(x, y)': f_multi(x_actual),
                               'Iteraciones': max_iter})
            trayectorias.append(x_historial)
    
    return pd.DataFrame(resultados), trayectorias

# Algoritmo de descenso de gradiente con momento (GDM)
def dgm_multi(x_inicial, gamma, alpha_value, max_iter = 10000, tol = 1e-6):
    resultados = []
    trayectorias = []
    
    for k in range(len(gamma)):
        x_actual = x_inicial.copy()
        velocidad = np.zeros(2)
        x_historial = np.array([x_actual])
        
        for i in range(max_iter):
            velocidad = gamma[k]*velocidad + alpha_value*grad_f_multi(x_actual)
            x_nuevo = x_actual - velocidad
            x_historial = np.vstack((x_historial, x_nuevo))
            
            criterio_1 = np.linalg.norm(grad_f_multi(x_nuevo))
            criterio_2 = np.linalg.norm(x_nuevo - x_actual)
            
            if (criterio_1 < tol or criterio_2 < tol):
                resultados.append({'Algoritmo': 'GDM',
                                   'Alpha': alpha_value,
                                   'Gamma': gamma[k],
                                   'x': x_nuevo[0],
                                   'y': x_nuevo[1],
                                   'f(x, y)': f_multi(x_nuevo),
                                   'Iteraciones': i + 1})
                trayectorias.append(x_historial)
                break
            x_actual = x_nuevo
        else:
            resultados.append({'Algoritmo': 'GDM',
                               'Alpha': alpha_value,
                               'Gamma': gamma[k],
                               'x': x_actual[0],
                               'y': x_actual[1],
                               'f(x, y)': f_multi(x_actual),
                               'Iteraciones': max_iter})
            trayectorias.append(x_historial)
    
    return pd.DataFrame(resultados), trayectorias

# Ejecución de algoritmos

# Parámetros
x_inicial = np.array([-2.5, 2.5])
alpha = np.array([0.001, 0.005, 0.01])
alpha_gdm = alpha[1] # 0.005
gamma = np.array([0.5, 0.7, 0.9])

# Ejecutar GD
print("Método GD")
print()
r_gd, tray_gd = dg_multi(x_inicial, alpha)
print(r_gd)
print("-"*70)

# Ejecutar GDM
print("Método GDM")
print()
r_gdm, tray_gdm = dgm_multi(x_inicial, gamma, alpha_gdm)
print(r_gdm)
print("-"*70)

# Tabla comparativa
print("Tabla comparativa")
print()
df_completo = pd.concat([r_gd, r_gdm], ignore_index=True)
print(df_completo.to_string(index=False))
print("-"*70)

# Identificar mejores configuraciones
mejor_gd = r_gd.loc[r_gd['Iteraciones'].idxmin()]
mejor_gdm = r_gdm.loc[r_gdm['Iteraciones'].idxmin()]

# Visualización

# Crear malla para el gráfico de contorno
x_range = np.linspace(-5, 5, 200)
y_range = np.linspace(-5, 5, 200)
X, Y = np.meshgrid(x_range, y_range)
Z = f_multi([X, Y])

# Índices de las mejores configuraciones
idx_mejor_gd = r_gd['Iteraciones'].idxmin()
idx_mejor_gdm = r_gdm['Iteraciones'].idxmin()

# Crear figura
plt.figure(figsize = (10, 8))
contour = plt.contour(X, Y, Z, levels = 30, cmap = 'viridis', alpha = 0.6)
plt.clabel(contour, inline = 1, fontsize = 8)

# Graficar trayectoria de mejor GD
tray_gd_mejor = tray_gd[idx_mejor_gd]
plt.plot(tray_gd_mejor[:, 0], tray_gd_mejor[:, 1], 
         'b-', linewidth = 2, label = f'GD (Alpha = {mejor_gd["Alpha"]:.3f})', alpha = 0.7)
plt.scatter(tray_gd_mejor[:, 0], tray_gd_mejor[:, 1], 
            c = 'blue', s = 20, zorder = 5)

# Graficar trayectoria de mejor GDM
tray_gdm_mejor = tray_gdm[idx_mejor_gdm]
plt.plot(tray_gdm_mejor[:, 0], tray_gdm_mejor[:, 1], 
         'r-', linewidth = 2, label = f'GDM (Gamma = {mejor_gdm["Gamma"]:.1f})', alpha = 0.7)
plt.scatter(tray_gdm_mejor[:, 0], tray_gdm_mejor[:, 1], 
            c = 'red', s = 20, zorder = 5)

# Marcar punto inicial
plt.scatter(x_inicial[0], x_inicial[1], 
            c = 'green', s = 200, marker = '*', 
            edgecolors = 'black', linewidths = 2, 
            label = 'Punto inicial', zorder = 10)

# Marcar mínimos encontrados
plt.scatter(mejor_gd['x'], mejor_gd['y'], 
            c = 'blue', s = 150, marker = 'X', 
            edgecolors = 'black', linewidths = 2, zorder = 10)
plt.scatter(mejor_gdm['x'], mejor_gdm['y'], 
            c = 'red', s = 150, marker = 'X', 
            edgecolors = 'black', linewidths = 2, zorder = 10)

plt.xlabel('x', fontsize = 12)
plt.ylabel('y', fontsize = 12)
plt.title('Función de Himmelblau: Trayectorias de Convergencia\n$f(x, y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2$', 
          fontsize = 14)
plt.legend(fontsize = 10, loc = 'upper right')
plt.grid(True, alpha = 0.3)
plt.tight_layout()
plt.show()

# Conclusiones
print("Conclusiones")
print()
print("1. Convergencia:")
print(f"   - GD converge en {int(mejor_gd['Iteraciones'])} iteraciones, con Alpha = {mejor_gd['Alpha']:.3f}")
print(f"   - GDM converge en {int(mejor_gdm['Iteraciones'])} iteraciones, con Gamma = {mejor_gdm['Gamma']:.1f}")
print()

if mejor_gdm['Iteraciones'] < mejor_gd['Iteraciones']:
    mejora = ((mejor_gd['Iteraciones'] - mejor_gdm['Iteraciones'])/mejor_gd['Iteraciones'])*100
    print(f"   GDM es {mejora:.1f}% más rápido que GD.")
    print("""
2. Efecto del momento:
   El momento ayuda significativamente en este caso porque:
   - Acelera el descenso al acumular velocidad en direcciones consistentes.
   - Suaviza oscilaciones en regiones con alta curvatura.
   - La función de Himmelblau tiene valles pronunciados donde el
     momento permite atravesarlos más rápidamente.
     """)
else:
    print("   GD converge más rápido en este caso particular.")
    print("""
2. Efecto del momento:
   El momento NO mejora el rendimiento porque:
   - El valor de Gamma puede ser demasiado bajo o alto para este problema.
   - La tasa de aprendizaje fija Alpha = 0.005 ya es adecuada para GD simple.
   """)

print("3. Hiperparámetros:")
print(f"   - Para GD: valores mayores de Alpha convergen más rápido pero pueden oscilar.")
print(f"   - Para GDM: valores altos de Gamma (aprox. 0.9) suelen funcionar mejor en")
print(f"     funciones con múltiples mínimos locales como Himmelblau.")
print("="*70)
