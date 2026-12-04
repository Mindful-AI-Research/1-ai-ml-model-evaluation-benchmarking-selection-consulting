# Pipeline Modular de Machine Learning: Seleção de Atributos, Validação Cruzada e Documentação Dupla

> **Repositório Didático e Prático** para construção de pipelines preditivos reprodutíveis, livres de vazamento de dados (*data leakage*), com seleção consciente de atributos e documentação auditável (**README** + **Model Card**).

---

## 📋 Sumário
1. [Visão Geral e Problema Preditivo](#1-visão-geral-e-problema-preditivo)
2. [Ciclo Crisp-DM em 7 Passos](#2-ciclo-crisp-dm-em-7-passos)
3. [Guia de Seleção de Atributos (Filter, Wrapper RFE, Embedded L1)](#3-guia-de-seleção-de-atributos-filter-wrapper-rfe-embedded-l1)
4. [Vazamento de Dados & A Analogia do Atirador de Celeiro](#4-vazamento-de-dados--a-analogia-do-atirador-de-celeiro)
5. [Tree Importance vs. Permutation Importance](#5-tree-importance-vs-permutation-importance)
6. [Diferença Fundamental: README vs. Model Card](#6-diferença-fundamental-readme-vs-model-card)
7. [Estrutura do Repositório](#7-estrutura-do-repositório)
8. [Instalação e Execução no Google Colab / Local](#8-instalação-e-execução-no-google-colab--local)
9. [Código do Pipeline sem Vazamento](#9-código-do-pipeline-sem-vazamento)
10. [Geração Automatizada do Model Card via Python](#10-geração-automatizada-do-model-card-via-python)

---

## 1. Visão Geral e Problema Preditivo

Projetos de ciência de dados frequentemente sofrem com métricas infladas durante a validação que colapsam em ambiente de produção. Este repositório aborda as três principais causas desse problema:
- **Vazamento de Dados na Pré-seleção:** Aplicar filtros ou transformações antes de separar as dobras da validação cruzada.
- **Inflação por Ruído:** Manter atributos irrelevantes que se correlacionam com a resposta por mero acaso.
- **Falta de Governança Dupla:** Misturar instruções de compilação técnica para engenheiros com diretrizes éticas e limites de uso para usuários finais.

O pipeline prevê o resultado de partidas competitivas utilizando apenas estatísticas coletadas estritamente no tempo $t = 10\text{ minutos}$.

---

## 2. Ciclo Crisp-DM em 7 Passos

```text
[ Passo 0/1: Auditoria Temporal t=10min ] ──► Somente variáveis honestas
                  │
                  ▼
[ Passo 2: Trancamento do Teste no Cofre ] 🔒 20% guardados com amostragem estratificada
                  │
                  ▼
[ Passo 3: Construção do Pipeline ] (Scaler + Feature Selector + Estimador)
                  │
                  ▼
[ Passo 4: Validação Cruzada (10-Fold) ] Avaliação do Piso (Média - Desvio Padrão)
                  │
                  ▼
[ Passo 5: Calibração & Matriz de Custo ] Ajuste de probabilidades e cut-off
                  │
                  ▼
[ Passo 6: Avaliação Única no Teste ] 🔑 Verificação de coerência com a validação
                  │
                  ▼
[ Passo 7: Documentação & Exportação ] README.md + MODEL_CARD.md + Artifacts
```

1. **Passo 0/1 (Auditoria):** Das 17 variáveis brutas, 3 colunas pós-jogo (duração, ouro total final, abates totais) foram removidas por serem "deshonestas" no tempo $t=10	ext{min}$.
2. **Passo 2 (Trancamento no Cofre):** Separação imediata de 20% das amostras (220 partidas) sob amostragem estratificada. Este conjunto não sofre qualquer transformação antes do Passo 6.
3. **Passo 3 (Construção do Pipeline):** Agrupamento do escalonador, seletor de atributos e modelo preditivo em uma única estrutura `Pipeline` do Scikit-Learn.
4. **Passo 4 (Validação Cruzada & Piso):** Teste em 10 dobras estratificadas. O modelo é escolhido avaliando o piso da faixa ($	ext{Média} - 	ext{Desvio Padrão}$).
5. **Passo 5 (Calibração & Limiar):** Obtenção de probabilidades honestas fora de amostra com `cross_val_predict` e ajuste do limiar de corte ($cut-off = 0.50$).
6. **Passo 6 (Teste no Cofre):** Avaliação executada **uma única vez** no conjunto de teste. O resultado deve estar dentro do intervalo $(	ext{Média} \pm 	ext{Desvio})$.
7. **Passo 7 (Documentação):** Exportação do modelo (`.joblib`) e geração automatizada do `MODEL_CARD.md`.

---

## 3. Guia de Seleção de Atributos (Filter, Wrapper RFE, Embedded L1)

A seleção de atributos reduz dimensionalidade, diminui o tempo de processamento e elimina colunas ruidosas.

### A Analogia da Mala de Viagem
Selecionar variáveis é como arrumar uma mala: queremos levá-la **leve, útil e contendo apenas o essencial** para o destino. Levar itens desnecessários gera peso e custo sem agregar valor.

### As 3 Famílias de Seletores

| Família | Classe Scikit-Learn | Lógica de Seleção | Custo Computacional | Prós e Contras |
| :--- | :--- | :--- | :--- | :--- |
| **Filter** | `SelectKBest` | Avalia nota estatística (ANOVA F) coluna a coluna isoladamente. | **0 Treinos de Modelo** | ⚡ Ultrarrápido; ❌ Ignora combinações e seleciona colunas redundantes. |
| **Wrapper** | `RFE` | Treina o modelo, ranqueia atributos e remove a coluna mais fraca iterativamente. | **Muitos Treinos** | 🎯 Avalia o grupo completo e elimina redundância; 🐢 Alto custo computacional. |
| **Embedded** | `SelectFromModel` (L1/Lasso) | Penalização L1 (Lasso) durante o treino que zera coeficientes fracos. | **1 Treino de Modelo** | ⚖️ Avaliação conjunta em passagem única; ⚠️ Número $K$ é controlled indirectly. |

---

## 4. Vazamento de Dados & A Analogia do Atirador de Celeiro

### "Quem escolhe não mede"
Executar a seleção de atributos no dataset completo antes da validação cruzada faz com que o seletor "espie" os rótulos de teste.

* **A Analogia do Atirador de Celeiro:** Fazer a seleção fora do Pipeline é equivalente a um atirador disparar aleatoriamente contra a parede de um celeiro e depois pintar a estrutura do alvo exatamente ao redor do aglomerado de buracos de bala.

### Prova Empírica em Puro Ruído
Em experimentos com 100 colunas de **puro ruído aleatório** ($AUC	ext{ real} = 0.50$):
* **Seleção FORA da CV:** Produz ROC AUC falsa de **`0.714`** (Ilusão de aprendizado).
* **Seleção DENTRO do Pipeline (CV):** Produz ROC AUC honesta de **`0.520`** (Reconhece o ruído).

---

## 5. Tree Importance vs. Permutation Importance

* **Gini Impurity (Tree Importance):** Tende a supervalorizar variáveis ruidosas com alta cardinalidade. Em testes empíricos, o Random Forest posicionou uma coluna de puro ruído em **3º lugar**.
* **Permutation Importance:** Embaralha os valores de cada coluna no conjunto de validação e mede a queda no ROC AUC. O teste demoveu a coluna de ruído para o **12º lugar** ($\Delta AUC pprox 0.000$).

---

## 6. Diferença Fundamental: README vs. Model Card

| Dimensão | `README.md` (Manual de Montagem) | `MODEL_CARD.md` (Bula do Modelo) |
| :--- | :--- | :--- |
| **Público-Alvo** | **Engenheiros e Desenvolvedores** | **Usuários, Decisores e Auditores** |
| **Analogia** | **Manual do Proprietário:** Como ligar o motor, instalar dependências e rodar o código. | **Bula do Remédio / Ficha Técnica:** Para que serve, contraindicações e efeitos colaterais. |
| **Conteúdo** | Comandos CLI, requisitos, estrutura de código e sementes. | Casos fora de escopo, métricas auditadas, incertezas e governança. |

---

## 7. Estrutura do Repositório

```text
pipeline-ml-selecao-atributos/
├── data/
│   ├── raw/                  # Dados brutos (17 colunas)
│   └── processed/            # Dados auditados no tempo t=10min (14 colunas)
├── src/
│   ├── pipeline_completo.py  # Script de treino e validação sem vazamento
│   └── gerar_model_card.py   # Gerador automático do MODEL_CARD.md via Python
├── models/
│   └── model.joblib          # Pipeline exportado
├── figures/
│   ├── roc_curve.png         # Curva ROC (Dark Mode Turquesa)
│   └── calibration_curve.png # Curva de Calibração (Dark Mode Turquesa)
├── pipeline_ml_selecao_atributos.ipynb # Notebook pronto para Google Colab
├── README.md                 # Manual de montagem (PT-BR)
├── MODEL_CARD.md             # Bula do modelo em Markdown
└── requirements.txt          # Requisitos do ambiente
```

---

## 8. Instalação e Execução no Google Colab / Local

### No Google Colab
Abra o arquivo `pipeline_ml_selecao_atributos.ipynb` diretamente no Colab e execute todas as células sequencialmente.

### Execução Local
```bash
git clone <repository_url>
cd pipeline-ml-selecao-atributos
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/pipeline_completo.py
python src/gerar_model_card.py
```

---

## 9. Código do Pipeline sem Vazamento

Consulte o arquivo `src/pipeline_completo.py` ou abra o notebook `.ipynb` para visualizar a implementação completa do pipeline Scikit-Learn com `SelectKBest`, `StratifiedKFold` e calibração de probabilidades.

---

## 10. Geração Automatizada do Model Card via Python

Consulte o arquivo `src/gerar_model_card.py` para verificar como extrair métricas do modelo e gerar a documentação em Markdown programmaticamente.
