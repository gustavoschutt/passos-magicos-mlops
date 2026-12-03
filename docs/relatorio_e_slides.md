# Estrutura do Relatório Técnico e Apresentação (12 Slides) — Datathon Fase 5

Este documento consolida o roteiro editorial pronto para exportação em **PDF (Relatório Técnico)** e **PPTX/PDF (Deck de Slides)**, seguindo narrativa interrogativa orientada a evidências quantificadas (padrão elogiado no feedback da Fase 1) e cobrindo 100% dos critérios da rubrica da Fase 5.

---

## Parte A — Blueprint do Deck de Apresentação (12 Slides)

### Slide 1 — Capa & Contexto
- **Título:** Passos Mágicos MLOps: Triagem Psicopedagógica Preditiva em Produção na Databricks
- **Subtítulo:** Ciclo completo Dados → Features → MLflow → Quality Gate → Unity Catalog (`@champion`) → Inferência & Drift
- **Integrantes:** Wilker Ferreira Cunha (`wilker.ferreiracunha@gmail.com`), Tainá Julianotti (`tainajulianotti@hotmail.com`), Gustavo Schilling Schutt (`gustaschutt@hotmail.com`)
- **Nota de rodapé:** Projeto educacional — previsões são sinais de apoio humano, nunca rótulos definitivos.

### Slide 2 — Por que não pudemos usar `Atingiu PV` diretamente? (Auditoria Real da Base)
- **Dados quantificados:** `PEDE2022` (860 linhas), `PEDE2023` (1.014), `PEDE2024` (1.156), `PEDE2025` (1.062) = **4.092 registros**.
- **Destaque visual:** `Atingiu PV` está **100% nulo em 2023, 2024 e 2025** (apenas 2022 preenchido, coincidindo com `IPV >= 8,375`).
- **4 anomalias críticas descobertas e saneadas na Silver:**
  1. Quebra da chave `RA` em `PEDE2025` (renumerada `RA-1..1062` → `join` ingênuo erraria 621 alunos; reconstrução 1:1 via `(dob_hash, genero, round(INDE_24, 6))` vinculou **753/753**).
  2. Duplicidade exata em 2025 (`RA-325`/`RA-536` → 1 registro removido).
  3. Bug Excel em `Idade 2023` (`399` datas `1900-01-XX` recuperadas).
  4. `38` tokens `'INCLUIR'` (`Fase 9`), `148` arredondamentos `> 10,0`, reestruturação de fases 2025 e fórmula específica da **Casa Mágica (Fase 11)** validada com erro `0,0000`.

### Slide 3 — Qual alvo longitudinal realmente ajuda a equipe psicopedagógica?
- **Definição operacional (`risco_acompanhamento_t1`):** `1` se `INDE_{t+1} < 6,0` (**Quartzo**) **OU** (`INDE_{t+1} < 7,0` e `ΔINDE <= -0,3`).
- **Imunidade à quebra de 2025:** enquanto `Defasagem` salta artificialmente de `18,1% → 48,7%`, o alvo oficial mantém estabilidade:
  - `2022→2023`: `570` transições (`24,56%`)
  - `2023→2024`: `678` transições (`21,98%`)
  - `2024→2025` *(OOT intocado)*: `753` transições (`28,95%`)
- **Zero colapso de `NaN`:** apenas transições com `INDE_t` e `INDE_{t+1}` observados (`n = 2.001`).
- **Visual sugerido:** gráfico gerado no Notebook 01 (prevalência e volume por ciclo).

### Slide 4 — Como garantimos Zero Data Leakage e Qualidade Auditável?
- **Arquitetura Medallion na Databricks Unity Catalog (`workspace.passos_magicos`):**
  - `bronze_pede_raw` (`12/12` checks) → `silver_pede_unified` (`19/19` checks) → `gold_student_transitions` (`9/9` checks) = **`40/40` checks aprovados** (com bloqueio contra falso `SUCCESS` em 0 checks).
- **Matriz de Exclusão:** zero colunas `_t1`, zero PII (`RA`, `Nome`, `Data de Nasc`, `Avaliador*`), zero colunas pós-conselho (`Indicado`, `Atingiu PV`, `Rec*`, `Cg/Cf/Ct`).
- **Separação temporal rigorosa:** Dev/Val (`1.248`, `StratifiedGroupKFold 5x` por `student_uid`) vs. OOT (`753`, completamente bloqueado na seleção).

### Slide 5 — O modelo multivariado realmente supera uma regra simples da ONG?
- **Comparativo Dev/Val (8 runs registrados no MLflow):**
  - `baseline_dummy`: `PR-AUC = 0,2308` | `ROC-AUC = 0,4982`
  - `baseline_heuristic_inde` (regra `-INDE_t`): `PR-AUC = 0,3628` | `ROC-AUC = 0,6890`
  - `candidate_logreg_l2`: `PR-AUC = 0,4404` | `ROC-AUC = 0,7370` | `Brier = 0,1565`
  - **`candidate_hgb_reg` (vencedor):** **`PR-AUC = 0,4606`** (**`+0,0978`** sobre a regra `-INDE_t`!), **`ROC-AUC = 0,7500`**, **`Recall = 0,7509`**, **`Brier = 0,1535`**.
- **Visual sugerido:** `artifacts/plots/pr_roc_dev_oof.png`.

### Slide 6 — Por que o Threshold é `0,24` e como está a calibração?
- **Trade-off de custo assimétrico:** na ONG, um Falso Negativo (aluno em risco sem triagem) custa mais que um Falso Positivo (conversa diagnóstica preventiva) → otimização em Dev OOF com $C_{\text{FN}} = 3 \times C_{\text{FP}}$ e piso `Recall >= 0,65` → **`threshold = 0,24`**.
- **4 Faixas Acionáveis:** Alta Prioridade (`>= 0,39`), Acompanhamento Prioritário (`0,24–0,39`), Atenção Preventiva (`0,14–0,24`), Monitoramento Regular (`< 0,14`).
- **Visual sugerido:** `artifacts/plots/threshold_cost_curve.png` + `artifacts/plots/calibration_curve.png`.

### Slide 7 — Como o Quality Gate bloqueou de verdade e por que adotamos a ADR-002?
- **Prova real de bloqueio (Gate v1):** corte absoluto `PR-AUC >= 0,50` **bloqueou** a promoção com `PermissionError` (`0,4606 < 0,50`), mesmo passando 6/7 critérios.
- **ADR-002 (Gate v2 — invariante à prevalência):** substitui o piso absoluto por `PR-AUC >= 1,90 × prevalência` (`1,99×` observado) e **endurece** o ganho sobre baseline de `+0,02` para **`>= +0,05`** (`+0,0978` observado).
- **Resultado:** 7/7 critérios aprovados → registro auditável no Unity Catalog (`workspace.passos_magicos.passos_magicos_risco_t1`, **`v1 @champion`**).

### Slide 8 — O modelo generaliza para o futuro (`2024→2025` intocado)?
- **Teste Final Out-of-Time (`n = 753`, `prevalência = 28,95%`):**
  - **`PR-AUC = 0,5635`** (`1,95×` lift) | **`ROC-AUC = 0,7862`** | **`Recall = 0,7706`** | **`Precision = 0,5045`** | **`F1 = 0,6098`** | **`Brier = 0,1718`**.
- **Explicabilidade (associação, não causalidade):** `inde_t`, `fase_ord_t`, `defasagem_t`, `ieg_t`, `ipv_t`, `idade_t`.
- **Análise de erros por segmento:** excelente desempenho em `Alfa_a_F4` (`Recall = 79,1%`, `n=661`) e `Publica` (`Recall = 77,5%`, `n=651`); transparência sobre baixa volumetria de positivos em `F5_a_F7` (`7` positivos) e `Privada_Bolsa_Parceria` (`3` positivos) → exige revisão pedagógica complementar.
- **Visual sugerido:** `artifacts/plots/permutation_importance.png` + `artifacts/plots/segment_error_analysis_oot.png`.

### Slide 9 — Arquitetura de Deploy, Registro e Contrato de Inferência
- **Unity Catalog:** `mlflow.set_registry_uri("databricks-uc")`, `pyfunc_predict_fn="predict_proba"`, assinatura validada com `34` colunas de entrada e tensor de probabilidades `[-1, 2]`.
- **Dual Serving:** cliente REST (`DatabricksServingClient`) via variáveis de ambiente + alternativa oficial reprodutível `mlflow.pyfunc (@champion)` + app leve **Streamlit** (`app/streamlit_app.py`).
- **Contrato Pydantic (`extra="forbid"`):**
  - 3 perfis sintéticos válidos: `55,8%` (Alta Prioridade), `34,9%` (Acompanhamento Prioritário), `4,6%` (Monitoramento Regular) em ~26 ms.
  - 4 payloads inválidos bloqueados em ~0,1 ms (campo ausente, `INDE=14,5`, tipo incorreto/booleano, campo extra PII `nome` + inconsistência temporal).

### Slide 10 — Monitoramento em Produção: Logs sem PII e Data Drift (PSI + KS)
- **Logs Delta:** `workspace.passos_magicos.monitoring_inference_logs` (zero PII, auditoria de latência, scores e erros de contrato).
- **Evidência real de Drift (Dev vs. 3 lotes):**
  - `Lote Saudável Simulado`: **`STABLE`** (`Score PSI = 0,0322`).
  - `Lote OOT Real (2024→2025)`: **`CRITICAL_DRIFT`** em `iaa_t`, `ips_t`, `ipp_t` (`-45,7 p.p.` nulos) e `tempo_passos_t`, com `Score PSI = 0,1198` (alerta real de evolução de questionário/coorte).
  - `Lote Drift Severo Simulado`: **`CRITICAL_DRIFT`** em 6 indicadores-chave (incluindo `+22,7 p.p.` de nulos em `ipp_t` | `Score PSI = 2,1284`).
- **Visual sugerido:** `artifacts/plots/drift_monitoring_simulation.png`.

### Slide 11 — Engenharia Limpa, Reprodutibilidade e Uso Responsável
- **`37/37` testes `pytest` passando** (`test_data_quality`, `test_quality_gate`, `test_input_validation`, `test_monitoring_and_predict`).
- **3 notebooks executáveis de ponta a ponta** com outputs e 7 gráficos embutidos (`0` erros).
- **Segurança & LGPD:** zero segredos/tokens no GitHub, zero PII em tabelas/logs, aviso de uso responsável obrigatório em todas as respostas.

### Slide 12 — Limitações, Riscos e Próximos Passos
- **Limitações honestas:** evasão não observada (~25%–35% sem continuidade em `t+1`), subgrupos de baixíssima prevalência (`F5+`, bolsistas), mudança estrutural da Casa Mágica (Fase 11).
- **Próximos passos na ONG:**
  1. Retreinamento anual após fechamento `2025→2026` incluindo a primeira transição completa da Fase 11 (Casa Mágica).
  2. Calibração específica por segmento (`Alfa–F4` vs. `F5+`) conforme ganho de massa crítica.
  3. Automação via Databricks Workflows (Job agendado mensal de drift + gatilho de retreinamento e rollback atômico via alias `@champion`).

---

## Parte B — Índice do Relatório Técnico (PDF, 5–6 páginas)
1. **Resumo Executivo e Contexto da ONG Passos Mágicos** (objetivo, uso responsável, achado de `Atingiu PV`).
2. **Auditoria de Dados, Medallion Lakehouse e Prevenção de Leakage** (anomalias 2022–2025, ADR-001 linkage 2025, harmonização de fases, Casa Mágica, 40/40 checks DQ, Matriz de Leakage).
3. **Desenho Experimental, Modelagem, Calibração e Análise de Erros** (baselines vs. candidatos, CV agrupada vs. OOT intocado, custo `3×FN+FP`, Permutation Importance não-causal, análise segmentada).
4. **Governança MLOps: MLflow, Quality Gate (ADR-002) e Unity Catalog** (rastreabilidade dos 8 runs, bloqueio real v1 vs. aprovação v2, assinatura e `@champion`).
5. **Deploy, Consumo Validado (Pydantic + Streamlit) e Monitoramento de Drift** (REST + `pyfunc`, casos válidos/inválidos, logs sem PII, simulação PSI/KS, playbook de rollback).
6. **Limitações, Privacidade (LGPD) e Roadmap de Evolução**.
