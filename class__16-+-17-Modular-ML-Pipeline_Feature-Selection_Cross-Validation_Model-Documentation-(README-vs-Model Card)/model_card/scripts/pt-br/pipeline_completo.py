"""
Pipeline Completo de Machine Learning: Seleção de Atributos e Validação Cruzada
Garante zero vazamento de dados (data leakage) e reprodutibilidade total.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix

def main():
    # PASSO 0 & 1: Configuração da Semente e Auditoria de Dados (t=10min)
    SEED = 42
    np.random.seed(SEED)

    X_raw, y_raw = make_classification(
        n_samples=1100,
        n_features=14,
        n_informative=8,
        n_redundant=2,
        n_repeated=0,
        random_state=SEED
    )
    colunas_honestas = [f"feature_{i+1}" for i in range(14)]
    df = pd.DataFrame(X_raw, columns=colunas_honestas)

    print(f"[Passo 1 Auditoria] Dados carregados: {df.shape[0]} linhas e {df.shape[1]} colunas honestas.")

    # PASSO 2: Separação do Conjunto de Teste no Cofre (20%)
    X_train, X_test, y_train, y_test = train_test_split(
        df, y_raw,
        test_size=0.20,
        stratify=y_raw,
        random_state=SEED
    )
    print(f"[Passo 2 Cofre] Treino/Validação: {X_train.shape[0]} amostras | Teste no Cofre: {X_test.shape[0]} amostras.")

    # PASSO 3: Construção do Pipeline (Pré-processamento + Seleção + Modelo)
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('selector', SelectKBest(score_func=f_classif, k=6)),
        ('model', LogisticRegression(C=1.0, random_state=SEED))
    ])

    # PASSO 4: Validação Cruzada (10 Dobras) e Avaliação do Piso
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    scores_auc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='roc_auc')

    media_auc = scores_auc.mean()
    desvio_auc = scores_auc.std()
    piso_auc = media_auc - desvio_auc

    print("\n[Passo 4 Validação Cruzada (10 Dobras)]:")
    print(f" -> ROC AUC Média: {media_auc:.4f}")
    print(f" -> Desvio Padrão: {desvio_auc:.4f}")
    print(f" -> Piso da Faixa (Média - Desvio): {piso_auc:.4f}")

    # PASSO 5: Calibração de Probabilidades e Escolha do Limiar (Cut-off)
    y_probs_cv = cross_val_predict(pipeline, X_train, y_train, cv=cv, method='predict_proba')[:, 1]
    limiar_escolhido = 0.50
    y_pred_cv = (y_probs_cv >= limiar_escolhido).astype(int)
    print(f"\n[Passo 5 Limiar] Cut-off definido em: {limiar_escolhido:.2f}")

    # PASSO 6: Avaliação Única no Teste do Cofre
    pipeline.fit(X_train, y_train)
    y_probs_test = pipeline.predict_proba(X_test)[:, 1]
    y_pred_test = (y_probs_test >= limiar_escolhido).astype(int)

    test_auc = roc_auc_score(y_test, y_probs_test)
    print(f"\n[Passo 6 Teste no Cofre] Avaliação Final:")
    print(f" -> ROC AUC no Teste: {test_auc:.4f}")

    if test_auc >= piso_auc:
        print(" ✅ RESULTADO COERENTE: O desempenho no teste está dentro da faixa esperada da validação!")
    else:
        print(" ⚠️ ALERTA DE VAZAMENTO: O resultado no teste caiu abaixo do piso da validação!")

    print("\nMatriz de Confusão no Teste:")
    print(confusion_matrix(y_test, y_pred_test))

if __name__ == '__main__':
    main()
