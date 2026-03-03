# Task 1 - Regresión
# Predecir el PEI Index a partir de las 11 dimensiones electorales

# 1) Importar librerías
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# 2) Preparar carpeta de salida
os.makedirs('deliverables', exist_ok=True)

# 3) Cargar datos
df = pd.read_csv('pei_data_clean.csv')
df.columns = [c.strip() for c in df.columns]

# 4) Definir variables de entrada (X) y variable objetivo (y)
dims = [
    'Electoral Laws Index',
    'Election Procedures Index',
    'Voting District Boundaries Index',
    'Voter Registration Index',
    'Party/Candidate Registration Index',
    'Media Coverage Index',
    'Campaign Finance Index',
    'Voting Process Index',
    'Vote Count Index',
    'Election Results Index',
    'Electoral Authorities Index'
]
target = 'Perceptions of Electoral Integrity Index'

# 5) Limpieza: eliminar filas con NA en las columnas relevantes
before = df.shape[0]
df = df.dropna(subset=dims + [target])
print(f'Filas antes: {before} | Filas usadas: {df.shape[0]}')

# 6) EDA: matriz de correlación entre las 11 dimensiones y el PEI Index
corr = df[dims + [target]].corr()
plt.figure(figsize=(12, 9))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', annot_kws={'size': 7})
plt.title('Matriz de correlación — 11 dimensiones vs PEI Index')
plt.tight_layout()
plt.savefig('deliverables/correlation_matrix.png', dpi=150)
plt.close()
print('Gráfico guardado: correlation_matrix.png')

# 7) Separar X e y, dividir en entrenamiento (80%) y prueba (20%)
X = df[dims]
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f'Entrenamiento: {X_train.shape[0]} filas | Prueba: {X_test.shape[0]} filas')

# 8) Entrenar modelo Random Forest Regressor
rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
print('Modelo entrenado.')

# 9) Evaluar el modelo en el conjunto de prueba
y_pred = rf.predict(X_test)
mae  = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2   = r2_score(y_test, y_pred)
print(f'MAE:  {round(mae, 3)}')
print(f'RMSE: {round(rmse, 3)}')
print(f'R²:   {round(r2, 3)}')

# 10) Importancia de variables (Gráfico B)
importances = pd.Series(rf.feature_importances_, index=dims).sort_values(ascending=False)
plt.figure(figsize=(8, 5))
sns.barplot(x=importances.values, y=importances.index,
            hue=importances.index, palette='viridis', legend=False)
plt.title('Importancia de variables — Regresión')
plt.xlabel('Importancia')
plt.tight_layout()
plt.savefig('deliverables/regression_feature_importances.png', dpi=150)
plt.close()
print('Gráfico guardado: regression_feature_importances.png')

# 11) Guardar modelo y métricas
joblib.dump(rf, 'deliverables/rf_regressor.pkl')
with open('deliverables/task1_metrics.txt', 'w') as f:
    f.write(f'MAE: {mae}\nRMSE: {rmse}\nR2: {r2}\n')
print('Modelo y métricas guardados.')

# 12) Predicciones para perfiles hipotéticos
profile_perfect = np.array([90] * 11).reshape(1, -1)  # Elección perfecta
profile_fail    = np.array([10] * 11).reshape(1, -1)  # Elección fallida

pei_perfect = rf.predict(profile_perfect)[0]
pei_fail    = rf.predict(profile_fail)[0]
print(f'\nPerfil perfecto  → PEI predicho: {pei_perfect:.2f}')
print(f'Perfil fallido   → PEI predicho: {pei_fail:.2f}')

# 13) Gráficas de barras para cada perfil
def save_profile_plot(values, title, fname, pei_pred, label):
    plt.figure(figsize=(10, 4))
    short_dims = ['Laws', 'Procedures', 'Boundaries', 'Voter Reg.', 'Party Reg.',
                  'Media', 'Finance', 'Voting', 'Vote Count', 'Results', 'Authorities']
    sns.barplot(x=short_dims, y=values, hue=short_dims, palette='coolwarm', legend=False)
    plt.ylim(0, 100)
    plt.xticks(rotation=45, ha='right')
    plt.title(f'{title}  |  PEI predicho: {pei_pred:.2f}  |  Clasificación: {label}')
    plt.tight_layout()
    plt.savefig(f'deliverables/{fname}', dpi=150)
    plt.close()

save_profile_plot(profile_perfect.flatten(), 'Perfil Perfecto',
                  'profile_perfecto_reg.png', pei_perfect,
                  'High' if pei_perfect >= 50 else 'Low')

save_profile_plot(profile_fail.flatten(), 'Perfil Completamente Fallido',
                  'profile_fallido_reg.png', pei_fail,
                  'High' if pei_fail >= 50 else 'Low')

print('\nTask 1 completado.')