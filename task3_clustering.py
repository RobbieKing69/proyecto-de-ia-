# Task 3 - Clustering por Estado
# Agrupar estados según cómo sus respondentes evaluaron las 11 dimensiones electorales

# 1) Importar librerías
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 2) Preparar carpeta de salida
os.makedirs('deliverables', exist_ok=True)

# 3) Cargar datos
df = pd.read_csv('pei_data_clean.csv')
df.columns = [c.strip() for c in df.columns]

# 4) Definir las 11 dimensiones y verificar columna State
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

if 'State' not in df.columns:
    raise ValueError('No se encontró la columna "State" en el dataset.')

# 5) Agrupar por estado: calcular la media de cada dimensión por estado
state_means = df.groupby('State')[dims].mean().dropna()
print(f'Estados considerados: {state_means.shape[0]}')
state_means.to_csv('deliverables/state_means.csv')

# 6) Estandarizar los datos y aplicar PCA para reducir a 2 dimensiones
scaler = StandardScaler()
state_scaled = scaler.fit_transform(state_means)

pca = PCA(n_components=2, random_state=42)
pc  = pca.fit_transform(state_scaled)
print(f'Varianza explicada por PC1: {pca.explained_variance_ratio_[0]*100:.1f}%')
print(f'Varianza explicada por PC2: {pca.explained_variance_ratio_[1]*100:.1f}%')

# 7) Elegir el mejor número de clusters (k) usando el coeficiente de silhouette
best_k, best_score = None, -1
scores = {}
for k in [3, 4, 5]:
    km     = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(state_scaled)
    s      = silhouette_score(state_scaled, labels)
    scores[k] = round(s, 3)
    print(f'k={k} → silhouette={s:.3f}')
    if s > best_score:
        best_k, best_score = k, s

print(f'\nMejor k: {best_k} (silhouette={best_score:.3f})')

# 8) Ajustar KMeans final con el mejor k y asignar clusters
km = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(state_scaled)
state_means['cluster'] = km.labels_

# 9) Gráfico PCA 2D coloreado por cluster (Gráfico A)
palette = sns.color_palette('tab10', best_k)
plt.figure(figsize=(10, 7))
for i, (x, y_, state) in enumerate(zip(pc[:, 0], pc[:, 1], state_means.index)):
    c = km.labels_[i]
    plt.scatter(x, y_, color=palette[c], s=100, zorder=3)
    plt.text(x + 0.05, y_ + 0.05, state, fontsize=7)
handles = [
    plt.Line2D([0], [0], marker='o', color='w',
               markerfacecolor=palette[i], markersize=10, label=f'Cluster {i}')
    for i in range(best_k)
]
plt.legend(handles=handles, title='Cluster')
plt.title(f'Clusters de estados por integridad electoral (k={best_k})')
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% varianza)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% varianza)')
plt.tight_layout()
plt.savefig('deliverables/state_clusters.png', dpi=150)
plt.close()
print('Gráfico guardado: state_clusters.png')

# 10) Perfil promedio por cluster — heatmap (Gráfico B)
cluster_profiles = state_means.groupby('cluster')[dims].mean()
plt.figure(figsize=(12, 4))
sns.heatmap(cluster_profiles, annot=True, fmt='.1f', cmap='YlGnBu')
plt.title('Perfil promedio por cluster (medias de las 11 dimensiones)')
plt.tight_layout()
plt.savefig('deliverables/cluster_profiles.png', dpi=150)
plt.close()
print('Gráfico guardado: cluster_profiles.png')

# 11) Guardar resultados y métricas
state_means.to_csv('deliverables/state_clusters_with_labels.csv')
with open('deliverables/task3_metrics.txt', 'w') as f:
    f.write(f'Best k: {best_k}\nSilhouette: {best_score}\nScores tested: {scores}\n')

print(f'\nTask 3 completado. Mejor k={best_k}, silhouette={best_score:.3f}')