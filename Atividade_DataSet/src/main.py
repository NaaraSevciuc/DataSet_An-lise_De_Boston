import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

# Configurações gerais
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 5)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'HousingData.csv')
FIGURES_PATH = os.path.join(BASE_DIR, 'figures')

os.makedirs(FIGURES_PATH, exist_ok=True)

print('=== Análise Exploratória — Boston Housing Dataset ===\n')


df = pd.read_csv(DATA_PATH)
print('Dataset carregado com sucesso!')
print('Dimensões:', df.shape)
print('\nColunas:', df.columns.tolist())

# 2. Estatísticas descritivas
desc = df.describe().T[['mean','50%','25%','75%']].rename(columns={'50%':'median','25%':'Q1','75%':'Q3'})
print('\n=== Estatísticas Descritivas ===')
print(desc.round(3))

# 3. Boxplots e histogramas para RM, LSTAT, MEDV
cols_to_plot = ['RM','LSTAT','MEDV']
for col in cols_to_plot:
    if col in df.columns:
        # Boxplot
        plt.figure()
        sns.boxplot(x=df[col].dropna())
        plt.title(f'Boxplot — {col}')
        plt.savefig(os.path.join(FIGURES_PATH, f'boxplot_{col}.png'), bbox_inches='tight')
        plt.close()

        # Histograma
        plt.figure()
        sns.histplot(df[col].dropna(), kde=True)
        plt.title(f'Histograma — {col}')
        plt.savefig(os.path.join(FIGURES_PATH, f'hist_{col}.png'), bbox_inches='tight')
        plt.close()

print('\nBoxplots e histogramas gerados em:', FIGURES_PATH)

# 4. Teste de hipótese CHAS (proximidade ao rio)
if 'CHAS' in df.columns and 'MEDV' in df.columns:
    chas_1 = df[df['CHAS'] == 1]['MEDV'].dropna()
    chas_0 = df[df['CHAS'] == 0]['MEDV'].dropna()
    t_stat, p_val = stats.ttest_ind(chas_1, chas_0, equal_var=False)
    print('\n=== Teste de Hipótese — CHAS x MEDV ===')
    print(f'Média CHAS=1: {chas_1.mean():.2f} | Média CHAS=0: {chas_0.mean():.2f}')
    print(f't={t_stat:.4f}, p={p_val:.4g}')
    if p_val < 0.05:
        print('Resultado: diferença significativa no valor dos imóveis próximos ao rio.')
    else:
        print('Resultado: diferença não significativa.')

# 2.1 Identificação de colunas categóricas
# Verificando tipos de dados
print('\n=== Tipos de Dados das Colunas ===')
print(df.dtypes)

# Converta a coluna 'CHAS' para tipo categórico, pois ela é binária
df['CHAS'] = df['CHAS'].astype('category')

# Identificar outras colunas categóricas automaticamente
cat_cols_auto = df.columns[df.nunique() < 10]  # Menos de 10 valores únicos -> pode ser categórica
df[cat_cols_auto] = df[cat_cols_auto].astype('category')

# Verificar as colunas categóricas identificadas
print(f'\nColunas categóricas identificadas: {cat_cols_auto.tolist()}')

# 2.2 Moda das colunas categóricas
if len(cat_cols_auto) > 0:
    print('\n=== Moda das Colunas Categóricas ===')
    for col in cat_cols_auto:
        moda = df[col].mode()
        print(f'{col}: {moda.values.tolist()}')
else:
    print('\nNão há colunas categóricas para análise da moda.')

# 5. Correlação RM x MEDV
if 'RM' in df.columns and 'MEDV' in df.columns:
    tmp = df[['RM', 'MEDV']].dropna()
    r, p = stats.pearsonr(tmp['RM'], tmp['MEDV'])
    print('\n=== Correlação RM x MEDV ===')
    print(f'Coeficiente de Pearson r={r:.3f}, p={p:.4g}')

    plt.figure()
    sns.regplot(x='RM', y='MEDV', data=tmp, scatter_kws={'alpha': 0.6}, line_kws={'color': 'orange'})
    plt.title('Correlação entre RM e MEDV')
    plt.savefig(os.path.join(FIGURES_PATH, 'rm_medv_regplot.png'), bbox_inches='tight')
    plt.close()

# 6. Matriz de correlação e heatmap
num = df.select_dtypes(include=[np.number])
corr = num.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', square=False, cbar_kws={'shrink': 0.6})
plt.title('Matriz de Correlação — Heatmap')
plt.savefig(os.path.join(FIGURES_PATH, 'correlation_heatmap.png'), bbox_inches='tight')
plt.close()

corr.to_csv(os.path.join(FIGURES_PATH, 'correlation_matrix.csv'))
print('\nHeatmap e matriz de correlação salvos em:', FIGURES_PATH)

print('\n=== Análise concluída com sucesso! ===')
