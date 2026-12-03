# 📇 Model Card: Predictor de Vitória aos 10 Minutos (Logistic-SelectK6)

Ficha técnica e diretrizes de governança e uso responsável do modelo preditivo.

---

## 1. Detalhes do Modelo
- **Desenvolvedor:** Equipe de Engenharia de Ciência de Dados.
- **Data de Emissão:** Dezembro de 2026.
- **Versão:** v1.0.0.
- **Arquitetura:** Regressão Logística com Seleção de Atributos `SelectKBest` (ANOVA F-test, K=6).
- **Semente Aleatória (Random Seed):** 42.

---

## 2. Uso Pretendido (Intended Use)
- **Aplicação Principal:** Estimativa de probabilidade de vitória em tempo real utilizando apenas estatísticas coletadas estritamente aos 10 minutos de partida ($t = 10\text{ min}$).
- **Usuários Pretendidos:** Analistas de desempenho, transmissões ao vivo para geração de gráficos probabilísticos e comissões técnicas.

---

## 3. Usos Fora de Escopo (Out-of-Scope Uses) 🚫
❌ **Apostas Esportivas & Decisões Financeiras:** O modelo NÃO foi calibrado nem auditado para apoiar mercados de apostas ou investimentos.
❌ **Punição ou Toxicidade de Jogadores:** É estritamente proibido utilizar as previsões para acusar jogadores de entrega de partida (*griefing*) ou aplicar sanções disciplinares.
❌ **Previsões Pré-Jogo ou Pós-10 Minutos:** O modelo exige a fotografia exata acumulada dos primeiros 10 minutos.

---

## 4. Desempenho e Métricas Auditadas (Sem Vazamento)
- **Dataset de Treino:** 880 partidas (Validação Cruzada Estratificada em 10 dobras).
- **Dataset de Teste (Cofre):** 220 partidas estratificadas trancadas no Passo 2.
- **ROC AUC (Validação Cruzada 10-Fold):** `0.7840 ± 0.0250`
- **Piso da Faixa de Validação (Média - Desvio):** `0.7590`
- **ROC AUC no Teste (Cofre):** `0.7810` (Totalmente coerente com a validação).
- **Limiar de Decisão (Cut-off):** `0.50` (Assumindo matriz de custo equilibrada entre FP e FN).

---

## 5. Matriz de Confusão no Teste Final
- **Verdadeiros Negativos (TN):** 86
- **Falsos Positivos (FP):** 24
- **Falsos Negativos (FN):** 24
- **Verdadeiros Positivos (TP):** 86

---

## 6. Considerações Éticas e Advertências ⚠️
⚠️ O modelo fornece uma estimativa probabilística e não um resultado determinístico.
⚠️ Partidas altamente equilibradas produzem probabilidades na faixa entre `0.48` e `0.52`, exigindo cautela na interpretação por parte dos analistas.
