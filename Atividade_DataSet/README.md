
# 📊 Atividade DataSet — Boston Housing

Este projeto realiza uma **análise exploratória de dados** do conjunto *Boston Housing*, com base no seu relatório técnico.

## 📁 Estrutura do Projeto

```
Atividade_DataSet/
│
├── data/
│   └── HousingData.csv
│
├── figures/
│
├── src/
│   └── main.py
│
├── requirements.txt
└── README.md
```

## 🚀 Como executar

1. Instale as dependências:
```bash
pip install -r requirements.txt
```

2. Execute o script principal:
```bash
python src/main.py
```

Os gráficos e tabelas serão gerados automaticamente na pasta **`figures/`**.

## 📌 Análises incluídas
- Estatísticas descritivas
- Boxplots e histogramas
- Teste de hipóteses CHAS x MEDV
- Correlação RM x MEDV (regressão linear simples)
- Matriz de correlação + heatmap
