# Pregunta 1

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("Pregunta 1")

print("Encontrar el mínimo de la función:")
print("f(x, y) = (x^2 + y -11)^2 + (x + y^2 - 7)^2")

print("Método GD")

# Función objetivo
def f_multi(x):
    return (x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2

# Gradiente de la función
def grad_f_multi(x):
    dx = 4*x[0]*(x[0]**2 + x[1] - 11) + 2*(x[0] + x[1]**2 - 7)
    dy = 2*(x[0]**2 + x[1] - 11) + 4*x[1]*(x[0] + x[1]**2 - 7)
    return np.array([dx, dy])

# Algoritmo de descenso de gradiente
def dg_multi(x_actual, alpha, max_iter = 10000, tol = 1e-6):
    x_historial = np.array([x_actual])
    for i in range(max_iter):
        x_nuevo = x_actual- alpha * grad_f_multi(x_actual)
        x_historial = np.vstack((x_historial, x_nuevo))
        criterio_1 = np.linalg.norm(grad_f_multi(x_nuevo))
        criterio_2 = np.linalg.norm(x_nuevo- x_actual)
        if (criterio_1 < tol or criterio_2 < tol):
            break
        x_actual = x_nuevo
    return x_nuevo, x_historial

# Ajuste de parámetros del algoritmo
alpha = 0.01

# Definición del punto inicial
x_actual = np.array([-2.5, 2.5])

# Ejecución del algoritmo y resultados
r_multi = dg_multi(x_actual, alpha)
print("(x, y) =", r_multi[0])
print("f(x, y) =", f_multi(r_multi[0]))
print("Iteraciones =", len(r_multi[1]))

# Graficar la función
resolucion = 250
x = np.linspace(-10, 10, 50)
y = np.linspace(-10, 10, 50)
X, Y = np.meshgrid(x, y)
Z = f_multi([X, Y])
fig = plt.figure(figsize = (3, 3), dpi = resolucion)
ax = fig.add_subplot(111, projection = "3d")
ax.plot_surface(X, Y, Z, cmap = "viridis", alpha = 0.9)
ax.view_init(elev = 30, azim = 45)
ax.set_title("$f(x, y) = (x^2 + y -11)^2 + (x + y^2 - 7)^2$", fontsize = 10)
ax.set_xlabel("$x$", fontsize = 10)
ax.set_ylabel("$y$", fontsize = 10)
ax.tick_params(labelsize = 8)
plt.show()

# Graficar la función
x = np.linspace(-10, 10, 50)
y = np.linspace(-10, 10, 50)
X, Y = np.meshgrid(x, y)
Z = f_multi([X, Y])
plt.figure(figsize=(3, 3), dpi = resolucion)
contour = plt.contour(X, Y, Z, levels = 20, cmap = "viridis")
plt.clabel(contour, inline = 1, fontsize = 8)
plt.title("$f(x, y) = (x^2 + y -11)^2 + (x + y^2 - 7)^2$", fontsize = 10)
plt.xlabel("$x$", fontsize = 10)
plt.ylabel("$y$", fontsize = 10)
# Puntos de trayectoria
plt.plot(r_multi[1][:, 0], r_multi[1][:, 1], color = "green", zorder = 2)
plt.scatter(r_multi[1][:, 0], r_multi[1][:, 1], color = "red", zorder = 3)
plt.tick_params(labelsize = 8)
plt.show()
