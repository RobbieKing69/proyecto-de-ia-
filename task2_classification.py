# Task 2 - Clasificación
# Clasificar si un respondente percibió la elección como High o Low integrity

# 1) Importar librerías
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix)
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
df = df.dropna(subset=dims + [target])
print(f'Filas usadas: {df.shape[0]}')

# 6) Crear etiqueta: High si PEI >= 50, Low si PEI < 50
df['Label'] = np.where(df[target] >= 50, 'High', 'Low')
print('Distribución de etiquetas:')
print(df['Label'].value_counts())

# 7) Separar X e y, dividir en entrenamiento (80%) y prueba (20%)
X = df[dims]
y = df['Label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f'Entrenamiento: {X_train.shape[0]} filas | Prueba: {X_test.shape[0]} filas')

# 8) Entrenar modelo Random Forest Classifier
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)
print('Modelo entrenado.')

# 9) Evaluar el modelo en el conjunto de prueba
y_pred = clf.predict(X_test)
acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, pos_label='High')
rec  = recall_score(y_test, y_pred, pos_label='High')
f1   = f1_score(y_test, y_pred, pos_label='High')
print(f'Accuracy:  {round(acc, 3)}')
print(f'Precision: {round(prec, 3)}')
print(f'Recall:    {round(rec, 3)}')
print(f'F1 Score:  {round(f1, 3)}')

# 10) Matriz de confusión (Gráfico A)
cm = confusion_matrix(y_test, y_pred, labels=['High', 'Low'])
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['High', 'Low'], yticklabels=['High', 'Low'])
plt.xlabel('Predicho')
plt.ylabel('Real')
plt.title('Matriz de confusión — Clasificación')
plt.tight_layout()
plt.savefig('deliverables/confusion_matrix.png', dpi=150)
plt.close()
print('Gráfico guardado: confusion_matrix.png')

# 11) Importancia de variables (Gráfico B)
importances = pd.Series(clf.feature_importances_, index=dims).sort_values(ascending=False)
plt.figure(figsize=(8, 5))
sns.barplot(x=importances.values, y=importances.index,
            hue=importances.index, palette='magma', legend=False)
plt.title('Importancia de variables — Clasificación')
plt.xlabel('Importancia')
plt.tight_layout()
plt.savefig('deliverables/classification_feature_importances.png', dpi=150)
plt.close()
print('Gráfico guardado: classification_feature_importances.png')

# 12) Guardar modelo y métricas
joblib.dump(clf, 'deliverables/rf_classifier.pkl')
with open('deliverables/task2_metrics.txt', 'w') as f:
    f.write(f'Accuracy: {acc}\nPrecision: {prec}\nRecall: {rec}\nF1: {f1}\n')
print('Modelo y métricas guardados.')

# 13) Predicciones para perfiles hipotéticos
profile_perfect = np.array([90] * 11).reshape(1, -1)  # Elección perfecta
profile_fail    = np.array([10] * 11).reshape(1, -1)  # Elección fallida

label_perfect = clf.predict(profile_perfect)[0]
label_fail    = clf.predict(profile_fail)[0]

# Cargar regresor de Task 1 para obtener el PEI numérico
rf = joblib.load('deliverables/rf_regressor.pkl')
pei_perfect = rf.predict(profile_perfect)[0]
pei_fail    = rf.predict(profile_fail)[0]

print(f'\nPerfil perfecto  → PEI: {pei_perfect:.2f} | Clasificación: {label_perfect}')
print(f'Perfil fallido   → PEI: {pei_fail:.2f} | Clasificación: {label_fail}')

# 14) Gráficas de barras para cada perfil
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
                  'profile_perfecto.png', pei_perfect, label_perfect)

save_profile_plot(profile_fail.flatten(), 'Perfil Completamente Fallido',
                  'profile_fallido.png', pei_fail, label_fail)

print('\nTask 2 completado.')