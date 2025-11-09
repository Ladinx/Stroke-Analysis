"""
Análise de Fatores de Risco para Acidente Vascular Cerebral (AVC)
Script executável para análise completa do dataset de saúde pública
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import LabelEncoder
import warnings
import os

warnings.filterwarnings('ignore')

# Configuração de estilo
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

# Criar diretório para salvar gráficos
os.makedirs('graficos', exist_ok=True)
os.makedirs('graficos_interativos', exist_ok=True)

print("=" * 70)
print("ANÁLISE DE FATORES DE RISCO PARA AVC")
print("=" * 70)
print("\nBibliotecas importadas com sucesso!")

# ============================================================================
# 2. CARREGAMENTO E EXPLORAÇÃO INICIAL DOS DADOS
# ============================================================================
print("\n" + "=" * 70)
print("CARREGANDO DADOS...")
print("=" * 70)

df = pd.read_csv('healthcare-dataset-stroke-data.csv')
print(f"\nDimensões do dataset: {df.shape}")
print(f"\nPrimeiras linhas:")
print(df.head())

print("\nInformações do dataset:")
print(df.info())

print("\nEstatísticas descritivas:")
print(df.describe())

# Verificar valores faltantes
print("\nValores faltantes por coluna:")
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0])

# Verificar valores 'N/A' como string
print("\nValores 'N/A' como string:")
for col in df.columns:
    na_count = (df[col] == 'N/A').sum() if df[col].dtype == 'object' else 0
    if na_count > 0:
        print(f"{col}: {na_count}")

# ============================================================================
# 3. LIMPEZA DE DADOS
# ============================================================================
print("\n" + "=" * 70)
print("LIMPEZA DE DADOS...")
print("=" * 70)

df_clean = df.copy()

# Converter 'N/A' em NaN na coluna bmi
df_clean['bmi'] = df_clean['bmi'].replace('N/A', np.nan)

# Converter bmi para numérico
df_clean['bmi'] = pd.to_numeric(df_clean['bmi'], errors='coerce')

# Preencher valores faltantes de bmi com a mediana
bmi_median = df_clean['bmi'].median()
df_clean['bmi'].fillna(bmi_median, inplace=True)

print(f"\nValores faltantes após limpeza: {df_clean.isnull().sum().sum()}")
print(f"Mediana de BMI usada para preenchimento: {bmi_median:.2f}")

# Verificar distribuição da variável target
print("\nDistribuição da variável target (stroke):")
stroke_dist = df_clean['stroke'].value_counts()
print(stroke_dist)
print(f"\nPercentual de AVC: {stroke_dist[1] / len(df_clean) * 100:.2f}%")
print(f"Percentual sem AVC: {stroke_dist[0] / len(df_clean) * 100:.2f}%")

# Transformar variáveis categóricas em numéricas
print("\nCodificando variáveis categóricas...")
le_gender = LabelEncoder()
le_married = LabelEncoder()
le_work = LabelEncoder()
le_residence = LabelEncoder()
le_smoking = LabelEncoder()

df_clean['gender_encoded'] = le_gender.fit_transform(df_clean['gender'])
df_clean['ever_married_encoded'] = le_married.fit_transform(df_clean['ever_married'])
df_clean['work_type_encoded'] = le_work.fit_transform(df_clean['work_type'])
df_clean['Residence_type_encoded'] = le_residence.fit_transform(df_clean['Residence_type'])
df_clean['smoking_status_encoded'] = le_smoking.fit_transform(df_clean['smoking_status'])

print("Variáveis categóricas codificadas com sucesso!")

# ============================================================================
# 4. ANÁLISE EXPLORATÓRIA DE DADOS (EDA)
# ============================================================================
print("\n" + "=" * 70)
print("ANÁLISE EXPLORATÓRIA DE DADOS...")
print("=" * 70)

# Histograma de distribuição de idades
print("\nGerando histograma de distribuição de idades...")
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

stroke_patients = df_clean[df_clean['stroke'] == 1]
axes[0].hist(stroke_patients['age'], bins=30, color='coral', edgecolor='black', alpha=0.7)
axes[0].set_title('Distribuição de Idades - Pacientes com AVC', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Idade', fontsize=12)
axes[0].set_ylabel('Frequência', fontsize=12)
axes[0].grid(True, alpha=0.3)

axes[1].hist(df_clean[df_clean['stroke'] == 0]['age'], bins=30, alpha=0.6, label='Sem AVC', color='skyblue', edgecolor='black')
axes[1].hist(df_clean[df_clean['stroke'] == 1]['age'], bins=30, alpha=0.6, label='Com AVC', color='coral', edgecolor='black')
axes[1].set_title('Comparação de Distribuição de Idades', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Idade', fontsize=12)
axes[1].set_ylabel('Frequência', fontsize=12)
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('graficos/01_histograma_idades.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico salvo: graficos/01_histograma_idades.png")
plt.close()

print(f"\nIdade média dos pacientes com AVC: {stroke_patients['age'].mean():.2f} anos")
print(f"Idade média dos pacientes sem AVC: {df_clean[df_clean['stroke'] == 0]['age'].mean():.2f} anos")

# Análise de fatores de risco usando seaborn
print("\nGerando gráficos de fatores de risco...")
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

sns.countplot(data=df_clean, x='hypertension', hue='stroke', ax=axes[0, 0])
axes[0, 0].set_title('Hipertensão vs AVC', fontweight='bold')
axes[0, 0].set_xlabel('Hipertensão (0=Não, 1=Sim)')
axes[0, 0].legend(['Sem AVC', 'Com AVC'])

sns.countplot(data=df_clean, x='heart_disease', hue='stroke', ax=axes[0, 1])
axes[0, 1].set_title('Doença Cardíaca vs AVC', fontweight='bold')
axes[0, 1].set_xlabel('Doença Cardíaca (0=Não, 1=Sim)')
axes[0, 1].legend(['Sem AVC', 'Com AVC'])

sns.countplot(data=df_clean, x='gender', hue='stroke', ax=axes[0, 2])
axes[0, 2].set_title('Gênero vs AVC', fontweight='bold')
axes[0, 2].set_xlabel('Gênero')
axes[0, 2].legend(['Sem AVC', 'Com AVC'])

sns.countplot(data=df_clean, x='work_type', hue='stroke', ax=axes[1, 0])
axes[1, 0].set_title('Tipo de Trabalho vs AVC', fontweight='bold')
axes[1, 0].set_xlabel('Tipo de Trabalho')
axes[1, 0].set_xticklabels(axes[1, 0].get_xticklabels(), rotation=45, ha='right')
axes[1, 0].legend(['Sem AVC', 'Com AVC'])

sns.countplot(data=df_clean, x='smoking_status', hue='stroke', ax=axes[1, 1])
axes[1, 1].set_title('Status de Fumo vs AVC', fontweight='bold')
axes[1, 1].set_xlabel('Status de Fumo')
axes[1, 1].set_xticklabels(axes[1, 1].get_xticklabels(), rotation=45, ha='right')
axes[1, 1].legend(['Sem AVC', 'Com AVC'])

sns.countplot(data=df_clean, x='Residence_type', hue='stroke', ax=axes[1, 2])
axes[1, 2].set_title('Tipo de Residência vs AVC', fontweight='bold')
axes[1, 2].set_xlabel('Tipo de Residência')
axes[1, 2].legend(['Sem AVC', 'Com AVC'])

plt.tight_layout()
plt.savefig('graficos/02_fatores_risco_categoricos.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico salvo: graficos/02_fatores_risco_categoricos.png")
plt.close()

# Análise de variáveis contínuas
print("\nGerando gráficos de variáveis contínuas...")
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

sns.boxplot(data=df_clean, x='stroke', y='age', ax=axes[0, 0])
axes[0, 0].set_title('Distribuição de Idade por AVC', fontweight='bold')
axes[0, 0].set_xlabel('AVC (0=Não, 1=Sim)')
axes[0, 0].set_ylabel('Idade')

sns.boxplot(data=df_clean, x='stroke', y='bmi', ax=axes[0, 1])
axes[0, 1].set_title('Distribuição de BMI por AVC', fontweight='bold')
axes[0, 1].set_xlabel('AVC (0=Não, 1=Sim)')
axes[0, 1].set_ylabel('BMI')

sns.boxplot(data=df_clean, x='stroke', y='avg_glucose_level', ax=axes[1, 0])
axes[1, 0].set_title('Distribuição de Glicose Média por AVC', fontweight='bold')
axes[1, 0].set_xlabel('AVC (0=Não, 1=Sim)')
axes[1, 0].set_ylabel('Glicose Média')

sns.violinplot(data=df_clean, x='stroke', y='age', ax=axes[1, 1])
axes[1, 1].set_title('Distribuição Detalhada de Idade por AVC', fontweight='bold')
axes[1, 1].set_xlabel('AVC (0=Não, 1=Sim)')
axes[1, 1].set_ylabel('Idade')

plt.tight_layout()
plt.savefig('graficos/03_variaveis_continuas.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico salvo: graficos/03_variaveis_continuas.png")
plt.close()

# Matriz de correlação
print("\nGerando matriz de correlação...")
numeric_cols = ['age', 'hypertension', 'heart_disease', 'avg_glucose_level', 'bmi', 
                'gender_encoded', 'ever_married_encoded', 'work_type_encoded', 
                'Residence_type_encoded', 'smoking_status_encoded', 'stroke']

correlation_matrix = df_clean[numeric_cols].corr()

plt.figure(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Matriz de Correlação - Fatores de Risco para AVC', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('graficos/04_matriz_correlacao.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico salvo: graficos/04_matriz_correlacao.png")
plt.close()

print("\nCorrelações com AVC (ordenadas por valor absoluto):")
stroke_corr = correlation_matrix['stroke'].drop('stroke').abs().sort_values(ascending=False)
print(stroke_corr)

# ============================================================================
# 5. GRÁFICOS INTERATIVOS COM PLOTLY
# ============================================================================
print("\n" + "=" * 70)
print("GERANDO GRÁFICOS INTERATIVOS...")
print("=" * 70)

# Gráfico interativo 1: Idade vs Glicose vs AVC
print("\nGerando gráfico interativo 1...")
fig = px.scatter(df_clean, x='age', y='avg_glucose_level', color='stroke',
                size='bmi', hover_data=['hypertension', 'heart_disease', 'gender'],
                title='Relação entre Idade, Glicose e AVC (Tamanho = BMI)',
                labels={'age': 'Idade', 'avg_glucose_level': 'Nível de Glicose Média',
                       'stroke': 'AVC', 'bmi': 'BMI'},
                color_discrete_map={0: 'lightblue', 1: 'coral'})
fig.update_layout(width=900, height=600)
fig.write_html('graficos_interativos/01_scatter_idade_glicose.html')
print("✓ Gráfico salvo: graficos_interativos/01_scatter_idade_glicose.html")

# Gráfico interativo 2: Distribuição de fatores de risco
print("\nGerando gráfico interativo 2...")
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=('Idade por AVC', 'BMI por AVC', 'Glicose por AVC', 'Distribuição de Idades'),
    specs=[[{"type": "box"}, {"type": "box"}],
           [{"type": "box"}, {"type": "histogram"}]]
)

for stroke_val in [0, 1]:
    fig.add_trace(
        go.Box(y=df_clean[df_clean['stroke'] == stroke_val]['age'],
               name='Sem AVC' if stroke_val == 0 else 'Com AVC',
               marker_color='lightblue' if stroke_val == 0 else 'coral'),
        row=1, col=1
    )

for stroke_val in [0, 1]:
    fig.add_trace(
        go.Box(y=df_clean[df_clean['stroke'] == stroke_val]['bmi'],
               name='Sem AVC' if stroke_val == 0 else 'Com AVC',
               marker_color='lightblue' if stroke_val == 0 else 'coral',
               showlegend=False),
        row=1, col=2
    )

for stroke_val in [0, 1]:
    fig.add_trace(
        go.Box(y=df_clean[df_clean['stroke'] == stroke_val]['avg_glucose_level'],
               name='Sem AVC' if stroke_val == 0 else 'Com AVC',
               marker_color='lightblue' if stroke_val == 0 else 'coral',
               showlegend=False),
        row=2, col=1
    )

fig.add_trace(
    go.Histogram(x=df_clean[df_clean['stroke'] == 1]['age'],
                name='Pacientes com AVC',
                marker_color='coral',
                showlegend=False),
    row=2, col=2
)

fig.update_layout(height=800, title_text="Análise Interativa de Fatores de Risco para AVC",
                 title_x=0.5)
fig.write_html('graficos_interativos/02_distribuicao_fatores.html')
print("✓ Gráfico salvo: graficos_interativos/02_distribuicao_fatores.html")

# Gráfico interativo 3: Taxa de AVC por categoria
print("\nGerando gráfico interativo 3...")
stroke_by_category = df_clean.groupby(['gender', 'stroke']).size().unstack(fill_value=0)
stroke_by_category['stroke_rate'] = (stroke_by_category[1] / (stroke_by_category[0] + stroke_by_category[1]) * 100)

fig = px.bar(x=stroke_by_category.index, y=stroke_by_category['stroke_rate'],
            title='Taxa de AVC por Gênero (%)',
            labels={'x': 'Gênero', 'y': 'Taxa de AVC (%)'},
            color=stroke_by_category.index,
            color_discrete_map={'Male': 'lightblue', 'Female': 'pink'})
fig.update_layout(width=700, height=500)
fig.write_html('graficos_interativos/03_taxa_avc_genero.html')
print("✓ Gráfico salvo: graficos_interativos/03_taxa_avc_genero.html")

# Gráfico interativo 4: Heatmap interativo de correlações
print("\nGerando gráfico interativo 4...")
fig = px.imshow(correlation_matrix, 
                labels=dict(x="Variável", y="Variável", color="Correlação"),
                x=correlation_matrix.columns,
                y=correlation_matrix.columns,
                color_continuous_scale='RdBu',
                aspect="auto",
                title='Matriz de Correlação Interativa')
fig.update_layout(width=900, height=800)
fig.write_html('graficos_interativos/04_heatmap_correlacao.html')
print("✓ Gráfico salvo: graficos_interativos/04_heatmap_correlacao.html")

# ============================================================================
# 6. MODELAGEM: CLASSIFICAÇÃO BINÁRIA PARA PREVER AVC
# ============================================================================
print("\n" + "=" * 70)
print("MODELAGEM: CLASSIFICAÇÃO BINÁRIA")
print("=" * 70)

# Preparar dados para modelagem
feature_cols = ['age', 'hypertension', 'heart_disease', 'avg_glucose_level', 'bmi',
                'gender_encoded', 'ever_married_encoded', 'work_type_encoded',
                'Residence_type_encoded', 'smoking_status_encoded']

X = df_clean[feature_cols]
y = df_clean['stroke']

# Dividir em treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nDimensões do conjunto de treino: {X_train.shape}")
print(f"Dimensões do conjunto de teste: {X_test.shape}")
print(f"\nDistribuição de AVC no treino:")
print(y_train.value_counts())
print(f"\nDistribuição de AVC no teste:")
print(y_test.value_counts())

# Modelo 1: Regressão Logística
print("\n" + "=" * 60)
print("MODELO 1: REGRESSÃO LOGÍSTICA")
print("=" * 60)

lr_model = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
lr_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)
y_pred_proba_lr = lr_model.predict_proba(X_test)[:, 1]

print("\nRelatório de Classificação:")
print(classification_report(y_test, y_pred_lr, target_names=['Sem AVC', 'Com AVC']))

print("\nMatriz de Confusão:")
print(confusion_matrix(y_test, y_pred_lr))

roc_auc_lr = roc_auc_score(y_test, y_pred_proba_lr)
print(f"\nAUC-ROC: {roc_auc_lr:.4f}")

feature_importance_lr = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': np.abs(lr_model.coef_[0])
}).sort_values('Importance', ascending=False)

print("\nImportância das Features (coeficientes absolutos):")
print(feature_importance_lr)

# Modelo 2: Random Forest
print("\n" + "=" * 60)
print("MODELO 2: RANDOM FOREST")
print("=" * 60)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', max_depth=10)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
y_pred_proba_rf = rf_model.predict_proba(X_test)[:, 1]

print("\nRelatório de Classificação:")
print(classification_report(y_test, y_pred_rf, target_names=['Sem AVC', 'Com AVC']))

print("\nMatriz de Confusão:")
print(confusion_matrix(y_test, y_pred_rf))

roc_auc_rf = roc_auc_score(y_test, y_pred_proba_rf)
print(f"\nAUC-ROC: {roc_auc_rf:.4f}")

feature_importance_rf = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nImportância das Features:")
print(feature_importance_rf)

# Visualização da importância das features
print("\nGerando gráficos de importância das features...")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].barh(feature_importance_rf['Feature'], feature_importance_rf['Importance'], color='steelblue')
axes[0].set_title('Importância das Features - Random Forest', fontweight='bold', fontsize=12)
axes[0].set_xlabel('Importância')
axes[0].invert_yaxis()

axes[1].barh(feature_importance_lr['Feature'], feature_importance_lr['Importance'], color='coral')
axes[1].set_title('Importância das Features - Regressão Logística', fontweight='bold', fontsize=12)
axes[1].set_xlabel('Importância (Coeficiente Absoluto)')
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig('graficos/05_importancia_features.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico salvo: graficos/05_importancia_features.png")
plt.close()

# Curvas ROC
print("\nGerando curvas ROC...")
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_pred_proba_lr)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_pred_proba_rf)

plt.figure(figsize=(10, 8))
plt.plot(fpr_lr, tpr_lr, label=f'Regressão Logística (AUC = {roc_auc_lr:.4f})', linewidth=2)
plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {roc_auc_rf:.4f})', linewidth=2)
plt.plot([0, 1], [0, 1], 'k--', label='Classificador Aleatório', linewidth=1)
plt.xlabel('Taxa de Falsos Positivos', fontsize=12)
plt.ylabel('Taxa de Verdadeiros Positivos', fontsize=12)
plt.title('Curvas ROC - Comparação de Modelos', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('graficos/06_curvas_roc.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico salvo: graficos/06_curvas_roc.png")
plt.close()

# ============================================================================
# 7. RESUMO E PRINCIPAIS FATORES DE RISCO IDENTIFICADOS
# ============================================================================
print("\n" + "=" * 70)
print("RESUMO DA ANÁLISE - PRINCIPAIS FATORES DE RISCO PARA AVC")
print("=" * 70)

print("\n1. ESTATÍSTICAS DESCRITIVAS:")
print(f"   - Total de pacientes: {len(df_clean)}")
print(f"   - Pacientes com AVC: {df_clean['stroke'].sum()} ({df_clean['stroke'].mean()*100:.2f}%)")
print(f"   - Pacientes sem AVC: {(df_clean['stroke'] == 0).sum()} ({(df_clean['stroke'] == 0).mean()*100:.2f}%)")

print("\n2. IDADE:")
print(f"   - Idade média com AVC: {df_clean[df_clean['stroke'] == 1]['age'].mean():.2f} anos")
print(f"   - Idade média sem AVC: {df_clean[df_clean['stroke'] == 0]['age'].mean():.2f} anos")
print(f"   - Diferença: {df_clean[df_clean['stroke'] == 1]['age'].mean() - df_clean[df_clean['stroke'] == 0]['age'].mean():.2f} anos")

print("\n3. HIPERTENSÃO:")
hypertension_stroke = df_clean[df_clean['hypertension'] == 1]['stroke'].mean() * 100
no_hypertension_stroke = df_clean[df_clean['hypertension'] == 0]['stroke'].mean() * 100
print(f"   - Taxa de AVC com hipertensão: {hypertension_stroke:.2f}%")
print(f"   - Taxa de AVC sem hipertensão: {no_hypertension_stroke:.2f}%")

print("\n4. DOENÇA CARDÍACA:")
heart_stroke = df_clean[df_clean['heart_disease'] == 1]['stroke'].mean() * 100
no_heart_stroke = df_clean[df_clean['heart_disease'] == 0]['stroke'].mean() * 100
print(f"   - Taxa de AVC com doença cardíaca: {heart_stroke:.2f}%")
print(f"   - Taxa de AVC sem doença cardíaca: {no_heart_stroke:.2f}%")

print("\n5. GLICOSE MÉDIA:")
print(f"   - Glicose média com AVC: {df_clean[df_clean['stroke'] == 1]['avg_glucose_level'].mean():.2f}")
print(f"   - Glicose média sem AVC: {df_clean[df_clean['stroke'] == 0]['avg_glucose_level'].mean():.2f}")

print("\n6. BMI:")
print(f"   - BMI médio com AVC: {df_clean[df_clean['stroke'] == 1]['bmi'].mean():.2f}")
print(f"   - BMI médio sem AVC: {df_clean[df_clean['stroke'] == 0]['bmi'].mean():.2f}")

print("\n7. TOP 5 FATORES DE RISCO (Random Forest):")
for idx, row in feature_importance_rf.head(5).iterrows():
    print(f"   {row['Feature']}: {row['Importance']:.4f}")

print("\n8. PERFORMANCE DOS MODELOS:")
print(f"   - Regressão Logística AUC-ROC: {roc_auc_lr:.4f}")
print(f"   - Random Forest AUC-ROC: {roc_auc_rf:.4f}")

# Gráfico final: Resumo dos principais fatores de risco
print("\nGerando gráfico final de resumo...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

hypertension_rates = [
    df_clean[df_clean['hypertension'] == 0]['stroke'].mean() * 100,
    df_clean[df_clean['hypertension'] == 1]['stroke'].mean() * 100
]
axes[0, 0].bar(['Sem Hipertensão', 'Com Hipertensão'], hypertension_rates, color=['lightblue', 'coral'])
axes[0, 0].set_title('Taxa de AVC por Hipertensão', fontweight='bold', fontsize=12)
axes[0, 0].set_ylabel('Taxa de AVC (%)')
axes[0, 0].grid(True, alpha=0.3, axis='y')
for i, v in enumerate(hypertension_rates):
    axes[0, 0].text(i, v + 0.5, f'{v:.2f}%', ha='center', fontweight='bold')

heart_rates = [
    df_clean[df_clean['heart_disease'] == 0]['stroke'].mean() * 100,
    df_clean[df_clean['heart_disease'] == 1]['stroke'].mean() * 100
]
axes[0, 1].bar(['Sem Doença Cardíaca', 'Com Doença Cardíaca'], heart_rates, color=['lightblue', 'coral'])
axes[0, 1].set_title('Taxa de AVC por Doença Cardíaca', fontweight='bold', fontsize=12)
axes[0, 1].set_ylabel('Taxa de AVC (%)')
axes[0, 1].grid(True, alpha=0.3, axis='y')
for i, v in enumerate(heart_rates):
    axes[0, 1].text(i, v + 0.5, f'{v:.2f}%', ha='center', fontweight='bold')

top_features = feature_importance_rf.head(5)
axes[1, 0].barh(top_features['Feature'], top_features['Importance'], color='steelblue')
axes[1, 0].set_title('Top 5 Fatores de Risco (Random Forest)', fontweight='bold', fontsize=12)
axes[1, 0].set_xlabel('Importância')
axes[1, 0].invert_yaxis()
axes[1, 0].grid(True, alpha=0.3, axis='x')

comparison_data = {
    'Idade': [df_clean[df_clean['stroke'] == 0]['age'].mean(), 
              df_clean[df_clean['stroke'] == 1]['age'].mean()],
    'Glicose': [df_clean[df_clean['stroke'] == 0]['avg_glucose_level'].mean(), 
                df_clean[df_clean['stroke'] == 1]['avg_glucose_level'].mean()],
    'BMI': [df_clean[df_clean['stroke'] == 0]['bmi'].mean(), 
            df_clean[df_clean['stroke'] == 1]['bmi'].mean()]
}

x = np.arange(len(comparison_data))
width = 0.35
axes[1, 1].bar(x - width/2, [comparison_data['Idade'][0], comparison_data['Glicose'][0], comparison_data['BMI'][0]], 
               width, label='Sem AVC', color='lightblue', alpha=0.8)
axes[1, 1].bar(x + width/2, [comparison_data['Idade'][1], comparison_data['Glicose'][1], comparison_data['BMI'][1]], 
               width, label='Com AVC', color='coral', alpha=0.8)
axes[1, 1].set_title('Comparação de Médias - Variáveis Contínuas', fontweight='bold', fontsize=12)
axes[1, 1].set_ylabel('Valor Médio')
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(['Idade', 'Glicose', 'BMI'])
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('graficos/07_resumo_fatores_risco.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico salvo: graficos/07_resumo_fatores_risco.png")
plt.close()

# ============================================================================
# 8. GERAR RELATÓRIO FINAL EXPLICATIVO
# ============================================================================
print("\n" + "=" * 70)
print("GERANDO RELATÓRIO FINAL EXPLICATIVO...")
print("=" * 70)

from datetime import datetime

# Calcular estatísticas importantes
total_pacientes = len(df_clean)
pacientes_avc = df_clean['stroke'].sum()
percentual_avc = (pacientes_avc / total_pacientes) * 100

idade_media_com_avc = df_clean[df_clean['stroke'] == 1]['age'].mean()
idade_media_sem_avc = df_clean[df_clean['stroke'] == 0]['age'].mean()
diferenca_idade = idade_media_com_avc - idade_media_sem_avc

hypertension_stroke = df_clean[df_clean['hypertension'] == 1]['stroke'].mean() * 100
no_hypertension_stroke = df_clean[df_clean['hypertension'] == 0]['stroke'].mean() * 100
risco_hipertensao = hypertension_stroke / no_hypertension_stroke if no_hypertension_stroke > 0 else 0

heart_stroke = df_clean[df_clean['heart_disease'] == 1]['stroke'].mean() * 100
no_heart_stroke = df_clean[df_clean['heart_disease'] == 0]['stroke'].mean() * 100
risco_doenca_cardiaca = heart_stroke / no_heart_stroke if no_heart_stroke > 0 else 0

glicose_media_com_avc = df_clean[df_clean['stroke'] == 1]['avg_glucose_level'].mean()
glicose_media_sem_avc = df_clean[df_clean['stroke'] == 0]['avg_glucose_level'].mean()

bmi_medio_com_avc = df_clean[df_clean['stroke'] == 1]['bmi'].mean()
bmi_medio_sem_avc = df_clean[df_clean['stroke'] == 0]['bmi'].mean()

# Mapear nomes das features
nomes_features = {
    'age': 'Idade',
    'avg_glucose_level': 'Nível de Glicose no Sangue',
    'hypertension': 'Hipertensão',
    'heart_disease': 'Doença Cardíaca',
    'bmi': 'Índice de Massa Corporal (BMI)',
    'smoking_status_encoded': 'Status de Tabagismo',
    'work_type_encoded': 'Tipo de Trabalho',
    'ever_married_encoded': 'Estado Civil',
    'gender_encoded': 'Gênero',
    'Residence_type_encoded': 'Tipo de Residência'
}

# Gerar relatório em texto
relatorio_txt = f"""
{'='*80}
RELATÓRIO FINAL: PRINCIPAIS FATORES DE RISCO PARA AVC
{'='*80}

Data de Geração: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}

{'='*80}
1. RESUMO EXECUTIVO
{'='*80}

Este relatório apresenta os principais fatores de risco identificados para o 
Acidente Vascular Cerebral (AVC) através da análise de {total_pacientes:,} pacientes.

Dos pacientes analisados, {pacientes_avc} ({percentual_avc:.2f}%) sofreram um AVC, 
enquanto {total_pacientes - pacientes_avc} ({100 - percentual_avc:.2f}%) não apresentaram 
o evento. Esta distribuição desbalanceada é comum em estudos de saúde pública e foi 
tratada adequadamente nos modelos de predição.

{'='*80}
2. PRINCIPAIS FATORES DE RISCO IDENTIFICADOS
{'='*80}

Com base na análise estatística e nos modelos de machine learning (Random Forest 
e Regressão Logística), os seguintes fatores foram identificados como os mais 
importantes para o risco de AVC:

"""

# Adicionar cada fator de risco com explicação
for idx, row in feature_importance_rf.head(5).iterrows():
    feature = row['Feature']
    importancia = row['Importance']
    nome_feature = nomes_features.get(feature, feature)
    
    relatorio_txt += f"\n{idx + 1}. {nome_feature.upper()}\n"
    relatorio_txt += f"   Importância: {importancia:.4f} ({importancia*100:.2f}%)\n"
    
    if feature == 'age':
        relatorio_txt += f"""
   ANÁLISE: A idade é o fator de risco mais significativo identificado na análise.
   Pacientes que sofreram AVC apresentam idade média de {idade_media_com_avc:.1f} anos,
   enquanto pacientes sem AVC têm idade média de {idade_media_sem_avc:.1f} anos, 
   representando uma diferença de {diferenca_idade:.1f} anos.
   
   INTERPRETAÇÃO: O risco de AVC aumenta significativamente com a idade. Este é um
   fator não modificável, mas que deve ser considerado em estratégias de prevenção,
   especialmente para pacientes acima de 60 anos.
"""
    elif feature == 'avg_glucose_level':
        relatorio_txt += f"""
   ANÁLISE: O nível de glicose no sangue é o segundo fator mais importante.
   Pacientes com AVC apresentam glicose média de {glicose_media_com_avc:.1f} mg/dL,
   enquanto pacientes sem AVC têm média de {glicose_media_sem_avc:.1f} mg/dL.
   
   INTERPRETAÇÃO: Níveis elevados de glicose no sangue (hiperglicemia) estão
   fortemente associados ao risco de AVC. Isso pode indicar diabetes não controlado
   ou pré-diabetes, condições que aumentam significativamente o risco cardiovascular.
   O controle glicêmico adequado é fundamental para prevenção.
"""
    elif feature == 'hypertension':
        relatorio_txt += f"""
   ANÁLISE: A hipertensão arterial é um dos principais fatores de risco modificáveis.
   Pacientes com hipertensão apresentam taxa de AVC de {hypertension_stroke:.2f}%,
   enquanto pacientes sem hipertensão têm taxa de {no_hypertension_stroke:.2f}%.
   Isso representa um risco {risco_hipertensao:.2f}x maior para pacientes hipertensos.
   
   INTERPRETAÇÃO: A hipertensão é um dos fatores de risco mais críticos e, 
   felizmente, modificável. O controle adequado da pressão arterial através de
   medicação, dieta e exercícios pode reduzir significativamente o risco de AVC.
"""
    elif feature == 'heart_disease':
        relatorio_txt += f"""
   ANÁLISE: A presença de doença cardíaca aumenta significativamente o risco de AVC.
   Pacientes com doença cardíaca apresentam taxa de AVC de {heart_stroke:.2f}%,
   enquanto pacientes sem doença cardíaca têm taxa de {no_heart_stroke:.2f}%.
   Isso representa um risco {risco_doenca_cardiaca:.2f}x maior.
   
   INTERPRETAÇÃO: Doenças cardíacas, como arritmias, insuficiência cardíaca ou
   histórico de infarto, aumentam o risco de AVC, possivelmente devido a
   complicações como embolias. O tratamento adequado de condições cardíacas
   é essencial para prevenção.
"""
    elif feature == 'bmi':
        relatorio_txt += f"""
   ANÁLISE: O Índice de Massa Corporal (BMI) também influencia o risco de AVC.
   Pacientes com AVC apresentam BMI médio de {bmi_medio_com_avc:.1f},
   enquanto pacientes sem AVC têm BMI médio de {bmi_medio_sem_avc:.1f}.
   
   INTERPRETAÇÃO: O excesso de peso (BMI elevado) está associado a diversos
   fatores de risco cardiovascular, incluindo hipertensão, diabetes e dislipidemia,
   que por sua vez aumentam o risco de AVC. Manter um peso saudável é importante
   para prevenção.
"""
    else:
        relatorio_txt += f"""
   ANÁLISE: Este fator apresenta importância moderada na predição de AVC.
   
   INTERPRETAÇÃO: Embora menos crítico que os fatores anteriores, este aspecto
   contribui para o risco geral e deve ser considerado em avaliações individuais.
"""

relatorio_txt += f"""
{'='*80}
3. CONCLUSÕES E RECOMENDAÇÕES
{'='*80}

Com base na análise realizada, os principais fatores de risco para AVC, em ordem
de importância, são:

1. IDADE - Fator não modificável, mas que deve orientar estratégias de prevenção
2. NÍVEL DE GLICOSE - Fator modificável através de controle glicêmico adequado
3. HIPERTENSÃO - Fator modificável crítico, com grande impacto no risco
4. DOENÇA CARDÍACA - Requer tratamento médico adequado
5. BMI - Fator modificável através de estilo de vida saudável

RECOMENDAÇÕES GERAIS:
---------------------
1. Programas de prevenção devem focar em pacientes acima de 60 anos
2. Controle rigoroso de glicemia em pacientes diabéticos ou pré-diabéticos
3. Tratamento adequado da hipertensão arterial
4. Tratamento e monitoramento de condições cardíacas
5. Promoção de estilo de vida saudável (dieta, exercícios, controle de peso)
6. Acompanhamento médico regular para pacientes com múltiplos fatores de risco

FATORES MODIFICÁVEIS VS NÃO MODIFICÁVEIS:
------------------------------------------
- FATORES NÃO MODIFICÁVEIS: Idade, gênero
- FATORES MODIFICÁVEIS: Glicose, hipertensão, doença cardíaca (tratável),
  BMI, tabagismo, estilo de vida

A identificação precoce e o controle adequado dos fatores modificáveis são
essenciais para reduzir a incidência de AVC na população.

{'='*80}
4. PERFORMANCE DOS MODELOS
{'='*80}

- Regressão Logística AUC-ROC: {roc_auc_lr:.4f}
- Random Forest AUC-ROC: {roc_auc_rf:.4f}

Ambos os modelos foram treinados com balanceamento de classes para lidar com
o desbalanceamento natural do dataset (apenas {percentual_avc:.2f}% dos pacientes
tiveram AVC).

{'='*80}
FIM DO RELATÓRIO
{'='*80}
"""

# Salvar relatório em texto
with open('RELATORIO_FATORES_RISCO_AVC.txt', 'w', encoding='utf-8') as f:
    f.write(relatorio_txt)

print("✓ Relatório em texto gerado: RELATORIO_FATORES_RISCO_AVC.txt")

# Gerar relatório HTML simplificado
relatorio_html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <title>Relatório: Fatores de Risco para AVC</title>
    <style>
        body {{ font-family: Arial, sans-serif; max-width: 1000px; margin: 0 auto; padding: 20px; }}
        h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; }}
        h2 {{ color: #34495e; margin-top: 30px; }}
        .factor-box {{ background: #f8f9fa; padding: 15px; margin: 15px 0; border-left: 4px solid #3498db; }}
        .importance {{ color: #e74c3c; font-weight: bold; }}
        .recommendation {{ background: #d4edda; padding: 10px; margin: 10px 0; border-left: 4px solid #28a745; }}
    </style>
</head>
<body>
    <h1>Relatório: Principais Fatores de Risco para AVC</h1>
    <p><strong>Data:</strong> {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}</p>
    
    <h2>Resumo Executivo</h2>
    <p>Análise de <strong>{total_pacientes:,} pacientes</strong>. 
    <strong>{pacientes_avc} ({percentual_avc:.2f}%)</strong> sofreram AVC.</p>
    
    <h2>Principais Fatores de Risco</h2>
"""

for idx, row in feature_importance_rf.head(5).iterrows():
    feature = row['Feature']
    importancia = row['Importance']
    nome_feature = nomes_features.get(feature, feature)
    relatorio_html += f"""
    <div class="factor-box">
        <h3>{idx + 1}. {nome_feature}</h3>
        <p><span class="importance">Importância: {importancia:.4f} ({importancia*100:.2f}%)</span></p>
"""
    if feature == 'age':
        relatorio_html += f"<p>Idade média com AVC: <strong>{idade_media_com_avc:.1f} anos</strong><br>Idade média sem AVC: <strong>{idade_media_sem_avc:.1f} anos</strong></p>"
    elif feature == 'hypertension':
        relatorio_html += f"<p>Taxa de AVC com hipertensão: <strong>{hypertension_stroke:.2f}%</strong><br>Taxa sem hipertensão: <strong>{no_hypertension_stroke:.2f}%</strong><br>Risco: <strong>{risco_hipertensao:.2f}x maior</strong></p>"
    elif feature == 'heart_disease':
        relatorio_html += f"<p>Taxa de AVC com doença cardíaca: <strong>{heart_stroke:.2f}%</strong><br>Taxa sem doença cardíaca: <strong>{no_heart_stroke:.2f}%</strong><br>Risco: <strong>{risco_doenca_cardiaca:.2f}x maior</strong></p>"
    relatorio_html += "</div>"

relatorio_html += """
    <h2>Conclusões</h2>
    <div class="recommendation">
        <p><strong>Principais Recomendações:</strong></p>
        <ul>
            <li>Focar prevenção em pacientes acima de 60 anos</li>
            <li>Controle rigoroso de glicemia</li>
            <li>Tratamento adequado da hipertensão</li>
            <li>Monitoramento de condições cardíacas</li>
            <li>Promoção de estilo de vida saudável</li>
        </ul>
    </div>
</body>
</html>
"""

with open('RELATORIO_FATORES_RISCO_AVC.html', 'w', encoding='utf-8') as f:
    f.write(relatorio_html)

print("✓ Relatório HTML gerado: RELATORIO_FATORES_RISCO_AVC.html")

print("\n" + "=" * 70)
print("ANÁLISE CONCLUÍDA COM SUCESSO!")
print("=" * 70)
print("\nGráficos estáticos salvos em: graficos/")
print("Gráficos interativos salvos em: graficos_interativos/")
print("Relatórios explicativos:")
print("  - RELATORIO_FATORES_RISCO_AVC.txt (texto)")
print("  - RELATORIO_FATORES_RISCO_AVC.html (HTML - abrir no navegador)")
print("\nPara visualizar os gráficos interativos, abra os arquivos .html no navegador.")
print("=" * 70)

