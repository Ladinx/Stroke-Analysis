# Análise de Fatores de Risco para Acidente Vascular Cerebral (AVC)

Este projeto academico, criado por Arthur Soares, Becca Beccari e João Bender realiza uma análise completa de um dataset de saúde pública para identificar os principais fatores de risco associados ao Acidente Vascular Cerebral (AVC).

## Como Usar

**Windows:**
1. Duplo clique em `INSTALAR.bat` (apenas na primeira vez)
2. Duplo clique em `executar_analise.bat` para rodar a análise

**Linux/Mac:**
```bash
# Instalação (apenas primeira vez)
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Executar análise
python stroke_analysis.py
```

## 📊 Conteúdo da Análise

O script `stroke_analysis.py` contém:

1. **Importação de Bibliotecas**: Configuração do ambiente de análise
2. **Carregamento e Exploração Inicial**: Primeira visualização dos dados
3. **Limpeza de Dados**: 
   - Tratamento de valores faltantes (N/A)
   - Transformação de variáveis categóricas em numéricas
4. **Análise Exploratória de Dados (EDA)**:
   - Histograma de distribuição de idades (pacientes com AVC)
   - Análise de fatores de risco usando seaborn
   - Análise de variáveis contínuas
   - Matriz de correlação
5. **Gráficos Interativos com Plotly**:
   - Scatter plot interativo (Idade vs Glicose vs AVC)
   - Box plots e histogramas interativos
   - Taxa de AVC por categoria
   - Heatmap interativo de correlações
6. **Modelagem de Classificação Binária**:
   - Regressão Logística
   - Random Forest
   - Comparação de modelos (curvas ROC)
   - Importância das features
7. **Resumo e Principais Fatores de Risco**: Análise consolidada dos resultados

## 📁 Estrutura do Projeto

```
Stroke-Analysis/
│
├── healthcare-dataset-stroke-data.csv  # Dataset original
├── stroke_analysis.py                   # Script Python executável
├── executar_analise.bat                 # Executar análise (Windows)
├── INSTALAR.bat                         # Instalar dependências (Windows)
├── requirements.txt                     # Dependências do projeto
├── README.md                            # Este arquivo
├── graficos/                            # Gráficos estáticos (gerados)
├── graficos_interativos/                # Gráficos HTML interativos (gerados)
└── venv/                                # Ambiente virtual (criado após setup)
```

## Principais Fatores de Risco Analisados

- **Idade**: Distribuição etária dos pacientes
- **Hipertensão**: Presença de hipertensão arterial
- **Doença Cardíaca**: Histórico de doenças cardíacas
- **Nível de Glicose**: Glicose média no sangue
- **BMI (Índice de Massa Corporal)**: Medida de obesidade
- **Gênero**: Diferenças entre gêneros
- **Status de Fumo**: Hábitos de tabagismo
- **Tipo de Trabalho**: Ocupação profissional
- **Tipo de Residência**: Urbana vs Rural

## Modelos de Machine Learning

O script implementa dois modelos de classificação binária:

1. **Regressão Logística**: Modelo linear interpretável
2. **Random Forest**: Modelo baseado em árvores de decisão

Ambos os modelos são avaliados usando:
- Matriz de Confusão
- Relatório de Classificação
- Curva ROC e AUC-ROC
- Importância das Features

## Notas Importantes

- O dataset está desbalanceado (poucos casos de AVC), então os modelos usam `class_weight='balanced'` para lidar com isso
- Valores faltantes de BMI são preenchidos com a mediana
- Variáveis categóricas são codificadas usando LabelEncoder
- **Gráficos são salvos automaticamente** em `graficos/` (PNG) e `graficos_interativos/` (HTML)
- **Relatórios explicativos** são gerados automaticamente:
  - `RELATORIO_FATORES_RISCO_AVC.txt` - Relatório em texto com interpretação completa
  - `RELATORIO_FATORES_RISCO_AVC.html` - Relatório formatado para apresentação
- Para visualizar gráficos interativos, abra os arquivos `.html` no navegador

## Arquivos Gerados Após Execução

Após executar `executar_analise.bat`, os seguintes arquivos serão criados automaticamente:

### Gráficos Estáticos (PNG - 300 DPI)
- `graficos/01_histograma_idades.png` - Distribuição de idades
- `graficos/02_fatores_risco_categoricos.png` - Análise de fatores categóricos
- `graficos/03_variaveis_continuas.png` - Análise de variáveis contínuas
- `graficos/04_matriz_correlacao.png` - Matriz de correlação
- `graficos/05_importancia_features.png` - Importância das features
- `graficos/06_curvas_roc.png` - Curvas ROC dos modelos
- `graficos/07_resumo_fatores_risco.png` - Resumo visual dos fatores

### Gráficos Interativos (HTML)
- `graficos_interativos/01_scatter_idade_glicose.html` - Relação idade, glicose e AVC
- `graficos_interativos/02_distribuicao_fatores.html` - Distribuição de fatores
- `graficos_interativos/03_taxa_avc_genero.html` - Taxa de AVC por gênero
- `graficos_interativos/04_heatmap_correlacao.html` - Matriz de correlação interativa

### Relatórios Explicativos
- `RELATORIO_FATORES_RISCO_AVC.txt` - Relatório em texto com interpretação completa
- `RELATORIO_FATORES_RISCO_AVC.html` - Relatório formatado para apresentação

## Solução de Problemas

Se encontrar algum erro:

1. **Execute `INSTALAR.bat` novamente** para reinstalar as dependências
2. **Certifique-se de que o ambiente virtual foi criado** (pasta `venv/` deve existir após instalação)

