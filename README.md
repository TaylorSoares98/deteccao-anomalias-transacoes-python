# Detecção de Anomalias em Transações de Cartão de Crédito em Python

Projeto desenvolvido para o Desafio de Projeto da DIO sobre detecção de fraudes em transações reais de cartão de crédito utilizando **Python**, **pandas**, **NumPy**, **scikit-learn**, **XGBoost** e **SHAP**.

## 1. O Problema e o Desbalanceamento dos Dados

O dataset utilizado (`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`) contém **284.807 transações** e **31 colunas** (`Time`, componentes anonimizadas por PCA de `V1` a `V28`, `Amount` e `Class`), sem valores nulos.

Apenas **0,17%** das transações pertencem à classe `1` (fraude), enquanto cerca de **99,83%** são transações normais (classe `0`). Nesse cenário altamente desbalanceado, a **acurácia engana**: um modelo que previsse sempre "não é fraude" acertaria quase 99,83% das vezes sem detectar nenhuma fraude real. Por isso, a avaliação foca na classe de fraude (`1`) através de:
- **Recall:** proporção de fraudes reais corretamente identificadas pelo modelo.
- **Precisão:** proporção das transações marcadas como fraude que realmente são fraudes.
- **F1-Score:** média harmónica entre precisão e recall.

## 2. Preparação dos Dados

No notebook `deteccao_anomalias_transacoes.ipynb`, os dados foram preparados da seguinte forma:
- Aplicação de `np.log1p` na coluna `Amount` para reduzir a assimetria de valores elevados.
- Padronização com `StandardScaler` nas variáveis de tempo e valor transformado.
- Divisão em treino e teste (`80%` / `20%`) com `stratify=y` para preservar a proporção original de fraudes em ambos os conjuntos.

## 3. Comparação dos Modelos

Foram treinados e comparados três modelos na classe de fraude (`1`):

| Modelo | Recall (Fraude) | Precisão (Fraude) | F1-Score (Fraude) |
| :--- | :---: | :---: | :---: |
| Regressão Logística (Baseline) | 0.6327 | 0.8267 | 0.7168 |
| Random Forest (Balanced) | 0.7347 | 0.9600 | 0.8324 |
| XGBoost | 0.8265 | 0.8901 | 0.8571 |

O **XGBoost** apresentou o melhor equilíbrio geral (**F1-Score de 0,8571**) e o maior **Recall (0,8265)** entre os modelos avaliados.

## 4. Limiar de Decisão, Ajuste e Explicabilidade com SHAP

- **Avaliação e Limiar:** Além do relatório de classificação e das curvas ROC e Precision-Recall, o notebook avalia a redução do limiar de decisão de `0,5` para `0,3` para ampliar a captura de fraudes, integrada a um `Pipeline` com `StandardScaler` e busca de hiperparâmetros com `GridSearchCV` focada em `recall`.
- **Explicabilidade (SHAP):** A análise com `shap.TreeExplainer` destacou variáveis como **V14**, **V4**, **V12**, **V10** e **V11** entre as que mais impactam as decisões do modelo.

## 5. Adaptações em Relação à Aula

- O dataset é carregado diretamente via URL no notebook e não é versionado no repositório por ultrapassar o limite de 100 MB do GitHub.
- O cálculo do SHAP foi executado sobre uma amostra do conjunto de teste para agilizar o tempo de execução no ambiente.
-
