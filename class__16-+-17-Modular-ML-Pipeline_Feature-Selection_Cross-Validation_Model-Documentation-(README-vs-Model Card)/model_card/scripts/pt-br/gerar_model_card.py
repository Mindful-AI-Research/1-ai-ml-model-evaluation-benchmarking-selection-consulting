"""
Gerador Automatizado de Model Card em Python
Extrai métricas do modelo treinado e gera a documentação MODEL_CARD.md em Markdown.
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix

def gerar_model_card(output_path="MODEL_CARD.md"):
    SEED = 42
    np.random.seed(SEED)

    X_raw, y_raw = make_classification(n_samples=1100, n_features=14, n_informative=8, random_state=SEED)
    X_train, X_test, y_train, y_test = train_test_split(X_raw, y_raw, test_size=0.20, stratify=y_raw, random_state=SEED)

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('selector', SelectKBest(score_func=f_classif, k=6)),
        ('model', LogisticRegression(C=1.0, random_state=SEED))
    ])

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    scores_auc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='roc_auc')
    
    pipeline.fit(X_train, y_train)
    y_probs_test = pipeline.predict_proba(X_test)[:, 1]
    y_pred_test = (y_probs_test >= 0.50).astype(int)
    
    test_auc = roc_auc_score(y_test, y_probs_test)
    cm = confusion_matrix(y_test, y_pred_test)

    card_template = f"""# 📇 Model Card: Predictor de Vitória aos 10 Minutos (Logistic-SelectK6)

*Documentação gerada automaticamente via script Python em {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}.*

---

## 1. Detalhes do Modelo
- **Nome do Modelo:** Predictor de Vitória aos 10 Minutos
- **Versão:** v1.0.0
- **Algoritmo:** Regressão Logística com Seleção de Atributos `SelectKBest` (ANOVA F-test, K=6)
- **Semente Aleatória:** {SEED}
- **Framework:** Scikit-Learn

---

## 2. Uso Pretendido (Intended Use)
- **Caso de Uso Principal:** Estimativa de probabilidade de vitória em partidas competitivas utilizando métricas de 10 minutos.
- **Público-Alvo:** Transmissões ao vivo, analistas táticos e comissão técnica.

---

## 3. Usos Fora de Escopo (Out of Scope) 🚫
❌ **Apostas Esportivas:** Não auditado para suporte a decisões financeiras.
❌ **Sanções a Jogadores:** Proibida a aplicação para punição por má atuação ou alegações de griefing.
❌ **Previsões Fora do Tempo t=10min:** Requer dados exatos acumulados nos primeiros 10 minutos.

---

## 4. Métricas de Desempenho Auditadas
- **Amostras de Treino (10-Fold CV):** {len(X_train)}
- **Amostras de Teste no Cofre:** {len(X_test)}
- **ROC AUC Média (CV):** `{scores_auc.mean():.4f} ± {scores_auc.std():.4f}`
- **Piso da Faixa de Validação:** `{scores_auc.mean() - scores_auc.std():.4f}`
- **ROC AUC no Teste no Cofre:** `{test_auc:.4f}`

---

## 5. Matriz de Confusão no Teste
```text
TN: {cm[0][0]:<4} FP: {cm[0][1]:<4}
FN: {cm[1][0]:<4} TP: {cm[1][1]:<4}
```

---

## 6. Advertências e Incerteza ⚠️
⚠️ Este modelo fornece uma estimativa probabilística. Probabilidades na faixa `0.48` a `0.52` indicam partidas equilibradas e requerem interpretação cautelosa.
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(card_template)
    
    print(f"✅ Model Card gerado com sucesso em: {output_path}")

if __name__ == '__main__':
    gerar_model_card()
