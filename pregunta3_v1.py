# Pregunta 3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("Pregunta 3")
print()

frecuencia_reloj = np.array([4.29, 4.34, 2.72, 4.08, 3.60,
                             3.30, 3.84, 2.34, 3.64, 3.76,
                             3.14, 3.80, 4.34, 2.64, 3.16,
                             4.35, 4.45, 2.29, 3.19, 3.40,
                             4.26, 2.35, 4.47, 4.37, 2.21])
consumo_energia = np.array([122, 130, 88, 121, 108,
                            102, 107, 75, 105, 119,
                            102, 112, 125, 79, 98,
                            127, 121, 73, 105, 101,
                            117, 78, 123, 119, 70])

# Añadir outliers según la tarea
frecuencia_reloj = np.append(frecuencia_reloj, [2.5, 4.5])
consumo_energia = np.append(consumo_energia, [130, 70])

print("Datos con outliers:")
print(f"Número total de puntos: {len(frecuencia_reloj)}")
print(f"Outliers añadidos: (2.5, 130) y (4.5, 70)")
print("-"*70)
print()

# Modelo MSE

# Regresión lineal usando mínimos cuadrados
def regre_mse(X, y):
    # Añadir columna de unos para Beta_0 (intercepto)
    X_b = np.c_[np.ones((len(X), 1)), X]
    # Solución de forma cerrada: Beta = (X^T X)^-1 X^T y
    beta = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y
    return beta[0], beta[1]  # Beta_0, Beta_1

# Modelo MAE

# Función objetivo MAE
def mae_objetivo(X, y, beta_0, beta_1):
    prediccion = beta_0 + beta_1 * X
    return np.mean(np.abs(y - prediccion))

# Subgradiente de MAE
def sgrad_mae(X, y, beta_0, beta_1):
    prediccion = beta_0 + beta_1 * X
    residuo = y - prediccion
    
    # Función sign: -1 si z < 0, +1 si z > 0, 0 si z = 0
    signs = np.sign(residuo)
    
    # Subgradiente para beta_0 (x_i0 = 1 para todos)
    grad_beta_0 = -np.mean(signs)
    
    # Subgradiente para beta_1
    grad_beta_1 = -np.mean(X * signs)
    
    return grad_beta_0, grad_beta_1

# Regresión lineal con descenso de subgradiente
def regre_mae(X, y, alpha = 0.01, max_iter = 10000, tol = 1e-6):
    # Inicialización
    beta_0 = 0
    beta_1 = 0
    
    for iteration in range(max_iter):
        # Calcular subgradiente
        grad_0, grad_1 = sgrad_mae(X, y, beta_0, beta_1)
        
        # Guardar valores anteriores
        beta_0_old = beta_0
        beta_1_old = beta_1
        
        # Actualizar parámetros
        beta_0 = beta_0 - alpha*grad_0
        beta_1 = beta_1 - alpha*grad_1
        
        # Criterio de convergencia
        convergencia = np.sqrt((beta_0 - beta_0_old)**2 + (beta_1 - beta_1_old)**2)
        if convergencia < tol:
            print(f"MAE convergió en {iteration + 1} iteraciones")
            break
    
    return beta_0, beta_1

# Ejecución de modelos
print("Resultados de la regresión")
print()

# Modelo MSE
beta_0_mse, beta_1_mse = regre_mse(frecuencia_reloj, consumo_energia)
y_pred_mse = beta_0_mse + beta_1_mse*frecuencia_reloj
mse_error = np.mean((consumo_energia - y_pred_mse)**2)

print("Modelo MSE (Mínimos Cuadrados):")
print(f"   Beta_0 (intercepto) = {beta_0_mse:.4f}")
print(f"   Beta_1 (pendiente)  = {beta_1_mse:.4f}")
print(f"   Ecuación: y = {beta_0_mse:.4f} + {beta_1_mse:.4f}x")
print(f"   MSE = {mse_error:.4f}")
print()

# Modelo MAE
beta_0_mae, beta_1_mae = regre_mae(frecuencia_reloj, consumo_energia, 
                                            alpha=0.1, max_iter = 10000)
y_pred_mae = beta_0_mae + beta_1_mae*frecuencia_reloj
mae_error = np.mean(np.abs(consumo_energia - y_pred_mae))

print("Modelo MAE (Robusto):")
print(f"   Beta_0 (intercepto) = {beta_0_mae:.4f}")
print(f"   Beta_1 (pendiente)  = {beta_1_mae:.4f}")
print(f"   Ecuación: y = {beta_0_mae:.4f} + {beta_1_mae:.4f}x")
print(f"   MAE = {mae_error:.4f}")
print("-"*70)

# Visualización
plt.figure(figsize=(12, 8))

# Separar datos originales y outliers para la visualización
X_original = frecuencia_reloj[:-2]
y_original = consumo_energia[:-2]
X_outliers = frecuencia_reloj[-2:]
y_outliers = consumo_energia[-2:]

# Scatter plot
plt.scatter(X_original, y_original, s = 100, alpha = 0.6, edgecolors = 'black', 
            linewidth = 1.5, label = 'Datos originales', zorder = 3)
plt.scatter(X_outliers, y_outliers, s = 200, c = 'red', marker = 'X', 
            edgecolors = 'darkred', linewidth = 2, label = 'Outliers', zorder = 4)

# Líneas de regresión
x_line = np.linspace(frecuencia_reloj.min() - 0.2, frecuencia_reloj.max() + 0.2, 100)
y_line_mse = beta_0_mse + beta_1_mse*x_line
y_line_mae = beta_0_mae + beta_1_mae*x_line

plt.plot(x_line, y_line_mse, 'b--', linewidth = 2.5, 
         label = f'MSE: y = {beta_0_mse:.2f} + {beta_1_mse:.2f}x', alpha = 0.8)
plt.plot(x_line, y_line_mae, 'g-', linewidth = 2.5, 
         label = f'MAE: y = {beta_0_mae:.2f} + {beta_1_mae:.2f}x', alpha = 0.8)

plt.xlabel('Frecuencia de Reloj (GHz)', fontsize = 12, fontweight = 'bold')
plt.ylabel('Consumo de Energía (W)', fontsize = 12, fontweight = 'bold')
plt.title('Comparación: Regresión MSE vs MAE con Outliers', fontsize = 14, fontweight = 'bold', pad = 20)
plt.legend(fontsize = 10, loc = 'best', framealpha = 0.9)
plt.grid(True, alpha = 0.3, linestyle = '--')
plt.tight_layout()
plt.show()

# Análisis
print("Análisis y conclusiones")

print("""
El modelo basado en MAE es considerado más ROBUSTO ante valores atípicos por
las siguientes razones:

1. Penalización de errores:
   • MSE penaliza los errores con el cuadrado: error^2
     - Un error de 50 unidades → penalización de 2500
   • MAE penaliza los errores linealmente: |error|
     - Un error de 50 unidades → penalización de 50
   
   Los outliers generan errores GRANDES que dominan el MSE, forzando al modelo
   a ajustarse hacia ellos.

2. Impacto en la regresión:
   • MSE: La recta se "tuerce" significativamente para reducir los errores^2
     de los outliers, alejándose de la tendencia general de los datos.
   • MAE: La recta mantiene la tendencia general porque los outliers no
     tienen un impacto desproporcionado.

3. Ajuste a la tendencia general:
   La recta del modelo MAE se ajusta MEJOR a la tendencia de los datos
   originales (sin considerar los outliers), mientras que la recta MSE
   se ve "atraída" hacia los valores atípicos.

4. Robustez estadística:
   MAE es una métrica de tendencia central más robusta. Mientras que el
   promedio (usado en MSE) es sensible a valores extremos, la mediana
   (relacionada con MAE) es resistente a outliers.

Conclusión:
Para datos con posibles errores de medición o valores atípicos, el modelo
basado en MAE proporciona una regresión más confiable y representativa de
la relación real entre las variables.""")
print("="*70)
