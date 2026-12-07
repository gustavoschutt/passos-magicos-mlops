# Estrutura do Relatório Técnico e Apresentação (12 Slides) — Datathon Fase 5

Este documento consolida o roteiro editorial sincronizado 100% com a execução oficial na Databricks Free Edition (`v2 @champion`, `job_id = 1017086047001310`, `run_id = 714755576748005`) pronto para exportação em **PDF (Relatório Técnico)** e **PPTX (Deck de 12 Slides)**, cobrindo 100% dos critérios da rubrica oficial da Fase 5.

---

## Parte A — Blueprint do Deck de Apresentação (12 Slides em Ordem Rigorosa 01→12)

### Slide 1 — Capa & Contexto
- **Título:** Passos Mágicos MLOps: Triagem Psicopedagógica Preditiva em Produção na Databricks
- **Subtítulo:** Ciclo completo Medallion → MLflow → Quality Gate Fail-Closed → Unity Catalog (`v2 @champion`) → Model Serving REST & Drift
- **Integrantes:** Wilker Ferreira Cunha (`wilker.ferreiracunha@gmail.com`), Tainá Julianotti (`tainajulianotti@hotmail.com`), Gustavo Schilling Schutt (`gustaschutt@hotmail.com`)
- **Nota de rodapé:** Projeto educacional — previsões são sinais probabilísticos de apoio humano, nunca rótulos definitivos.

### Slide 2 — Auditoria da Base PEDE 2022–2025 e Saneamento na Camada Silver
- **Dados quantificados:** `PEDE2022` (860), `PEDE2023` (1.014), `PEDE2024` (1.156), `PEDE2025` (1.062) = **4.092 registros**.
- **Achado central:** `Atingiu PV` está **100% nulo em 2023, 2024 e 2025**.
- **5 anomalias críticas tratadas no Lakehouse Medallion:**
  1. **Bronze 100% reprocessável sem PII bruto** (`payload_json` + hashes SHA-256; Silver lê diretamente da Bronze).
  2. **Quebra de `RA` em 2025 (ADR-001):** deduplicação `RA-325`/`RA-536` + linkage 1:1 `(dob_hash, genero, round(INDE_24, 6))` → **753/753** vinculados.
  3. **Truncamento de `Ano ingresso >= 2021` em 2024/2025:** reconciliação causal `cummin(ano_ingresso)` corrigiu **314 registros**, zerando regressões de `tempo_passos` e restaurando a faixa `4_ou_mais_anos` no OOT (`n=123`).
  4. **399 datas `1900-01-XX` em `Idade 2023`**, `38` `'INCLUIR'`, `148` arredondamentos `> 10,0` e extração homogênea de `pedra_anterior_t` nos 4 anos.
  5. **Harmonização de Fases 2025 e Casa Mágica (Fase 11):** análise de sensibilidade dedicada no OOT (`n=30`).

### Slide 3 — Alvo Longitudinal (`risco_acompanhamento_t1`) Alinhado às Fronteiras PEDE 2025
- **Definição operacional:** `1` se `INDE_{t+1} <= 6,0` (**Quartzo**) **OU** (`INDE_{t+1} <= 7,0` [**Ágata**] e `ΔINDE <= -0,3`).
- **Estabilidade temporal (`n = 2.001` transições 100% observáveis, zero `NaN` colapsado):**
  - `2022→2023` *(Dev)*: `570` transições (`24,56%`)
  - `2023→2024` *(Dev)*: `678` transições (`21,98%`)
  - `2024→2025` *(OOT intocado)*: `753` transições (`29,22%`)

### Slide 4 — Arquitetura Medallion, Lakeflow Job (DABs) e Zero Leakage
- **Unity Catalog (`workspace.passos_magicos`) com `COMMENT`s em todas as 4 tabelas Delta:**
  - `bronze_pede_raw` (`16/16`) → `silver_pede_unified` (`25/25`) → `gold_student_transitions` (`10/10`) = **`51/51` checks aprovados**.
- **Orquestração declarativa (`databricks.yml`):** Lakeflow Job persistente `passos_magicos_mlops_pipeline` (`job_id=1017086047001310`, `run_id=714755576748005` — 3/3 tasks `SUCCESS`).
- **Zero Data Leakage & LGPD:** bloqueio programático de `_t1`, PII (`Nome`, `Data de Nasc`, `Avaliador*`, `RA`), pós-conselho (`Atingiu PV`, `Indicado`, `Rec*`), duplicatas colineares (`r=1,0`) e feature morta em Dev (`eh_casa_magica_t`).

### Slide 5 — Comparativo de Modelos (Grouped CV + Calibração Group-Aware + Backtest Temporal)
- **8 runs registrados no MLflow (`/Shared/passos-magicos-risco-acompanhamento-t1`)** com `GroupCalibratedClassifier` (0% leakage de aluno na calibração) e **avaliação de threshold OOF aninhada (nested)**:
  - `baseline_dummy`: `PR-AUC = 0,2308` | `ROC-AUC = 0,4982`
  - `baseline_heuristic_inde` (`-INDE_t`): `PR-AUC = 0,3628` | `ROC-AUC = 0,6890` | `Temp 23→24 = 0,3869`
  - `candidate_logreg_l2`: `PR-AUC = 0,4457` | `ROC-AUC = 0,7423` | `Brier = 0,1553`
  - `candidate_hgb_reg`: `PR-AUC = 0,4648` | `ROC-AUC = 0,7555` | `Brier = 0,1528`
  - **`candidate_gb_reg` (`v2 @champion`):** **`PR-AUC = 0,4661`** (**`+0,1033`** sobre `-INDE_t`!), **`ROC-AUC = 0,7573`**, **`Recall Nested = 0,7924`**, **`Brier = 0,1519`**, **`Backtest Temporal 23→24 PR-AUC = 0,4035`** (`1,84×` lift).
- **Visual:** `artifacts/plots/pr_roc_dev_oof.png`.

### Slide 6 — Threshold Orientado a Custo (`0,21`) e Calibração
- **Otimização estritamente em Dev OOF (`3 × FN + 1 × FP`, piso `Recall >= 0,65`)** → **`threshold = 0,21`** (média nos folds aninhados: `0,2040 ± 0,0049`).
- **4 Faixas Acionáveis:** Alta Prioridade (`>= 0,36`), Acompanhamento Prioritário (`0,21–0,36`), Atenção Preventiva (`0,11–0,21`), Monitoramento Regular (`< 0,11`).
- **Visual:** `artifacts/plots/threshold_cost_curve.png` + `artifacts/plots/calibration_curve.png`.

### Slide 7 — Quality Gate *a priori* e Fail-Closed (Gate v1 vs. ADR-002 Gate v2)
- **Fail-Closed real:** se reprovado, o pipeline **não avalia o OOT**, **não sobrescreve `champion_model.joblib`** e lança `PermissionError` no registro.
- **Prova de bloqueio (Gate v1):** corte absoluto `PR-AUC >= 0,50` bloqueou `candidate_gb_reg` (`0,4661 < 0,50`).
- **ADR-002 (Gate v2 — formulado estritamente em Dev):** substitui o piso absoluto por `PR-AUC >= 1,90 × prevalência_dev` (`2,01×` observado) e endurece ganho sobre baseline para **`>= +0,05`** (`+0,1033` observado) → 7/7 critérios aprovados → promoção auditada para **`v2 @champion`**.

### Slide 8 — Generalização no OOT Intocado (`2024→2025`), Casa Mágica e Análise de Erros (`753/753`)
- **Teste Final OOT (`n = 753`, prevalência `29,22%`):** **`PR-AUC = 0,5679`** (`1,94×` lift) | **`ROC-AUC = 0,7911`** | **`Recall = 0,7818`** | **`Precision = 0,4986`** | **`F1 = 0,6088`** | **`Brier = 0,1734`**.
- **Sensibilidade Casa Mágica (`n=30`):** sem Fase 11 (`n=723`), `PR-AUC = 0,5712`, `ROC-AUC = 0,7853`, `Recall = 0,7854`.
- **Explicabilidade (19 features brutas sem colinearidade):** `inde_t`, `ipv_t`, `defasagem_t`, `fase_ord_t`, `idade_t`, `por_t`, `pedra_anterior_t`.
- **Análise segmentada completa (`753/753`):** `Alfa_a_F4` (`Recall = 79,7%`), `Publica` (`78,1%`), `4_ou_mais_anos` restaurado (`n=123`, `Recall = 100%`, `ROC-AUC = 0,9101`); transparência total em `F5_a_F7` (`n=62`, `7` positivos, `ROC-AUC = 0,6416`, `Recall = 42,9%`).
- **Visual:** `artifacts/plots/permutation_importance.png` + `artifacts/plots/segment_error_analysis_oot.png`.

### Slide 9 — Deploy Zero Skew (`v2 @champion`), Model Serving REST Live e Streamlit
- **Unity Catalog (`databricks-uc`):** `PassosMagicosServingModel` (`mlflow.pyfunc`, **`v2 @champion`**) recebe as **19 colunas brutas** com **Pydantic + `FeatureEngineeringTransformer` embutidos** (zero training-serving skew).
- **Endpoint REST Live (`passos-magicos-risco-t1`, `config_version=2`, `READY`):**
  - 3 perfis sintéticos HTTP 200: `55,6%` (Alta Prioridade), `27,6%` (Acompanhamento Prioritário), `4,9%` (Monitoramento Regular).
  - Payloads inválidos (`INDE=14,5`, `tempo_passos > idade-3`, campo faltante) rejeitados **diretamente no servidor REST**; PII extra bloqueado por Pydantic no cliente e descartado pela assinatura MLflow no servidor.
- **Explicabilidade local fiel ao modelo (`delta_pp`)** + **App Streamlit (`app/streamlit_app.py`)** com 100% dos 19 controles explícitos + **Dockerfile**.

### Slide 10 — Evidências Reais no Ambiente Databricks Free Edition
- **Painel consolidado de evidências verificadas (`docs/evidencias/databricks_live_evidence_summary.png`):**
  - Catalog Explorer (`4` tabelas Delta com `COMMENT`s + `v2 @champion`);
  - Lakeflow Job persistente `1017086047001310` (`run_id=714755576748005` — 3/3 `SUCCESS`, exports HTML em `docs/evidencias/`);
  - MLflow Experiment `3331542350448114` (`run_id=37ab747b5d774d8b92f88867b55dcdd6`);
  - Model Serving Endpoint `passos-magicos-risco-t1` (`v2`, HTTP 200 + telemetria REST em `monitoring_inference_logs`).

### Slide 11 — Monitoramento em Produção: Telemetria 12+4 (Zero PII) e Drift (PSI + KS + TVD)
- **Logs Delta (`monitoring_inference_logs`):** `19` registros (`pyfunc` + `databricks_model_serving_rest`), cobrindo **12/12 features numéricas + 4 categóricas** (zero PII).
- **Simulação de Drift corrigida (features derivadas recalculadas + Score PSI sobre Dev OOF):**
  - `Lote Saudável Simulado`: **`STABLE`** (`Score PSI = 0,0175`).
  - `Lote OOT Real (2024→2025)`: **`CRITICAL_DRIFT`** em `iaa_t`/`ips_t`/`ipp_t` + drift categórico moderado em `pedra_anterior_t`, mas **`Score PSI = 0,0867` (ESTÁVEL)** após correção de `ano_ingresso`!
  - `Lote Drift Severo Simulado`: **`CRITICAL_DRIFT`** em 6 indicadores-chave (`Score PSI = 2,9969`).
- **Visual:** `artifacts/plots/drift_monitoring_simulation.png`.

### Slide 12 — Engenharia Limpa, Rollback em 2 Etapas, Limitações e Próximos Passos
- **Qualidade de Engenharia:** **`45/45` testes `pytest` passando** (incluindo `Streamlit AppTest`, PyFunc e Gate fail-closed), CI GitHub Actions (`.github/workflows/ci.yml`), `Dockerfile` e `databricks.yml` (DABs).
- **Playbook de Rollback em 2 Etapas:** (1) reapontar `@champion` no Unity Catalog **E** (2) `databricks serving-endpoints update-config` validando `READY` + `NOT_UPDATING` + smoke test HTTP 200.
- **Limitações honestas & Roadmap:** evasão não observada, baixa volumetria em `F5_a_F7` (`ROC-AUC=0,6416`) / Casa Mágica (`n=30`), retreinamento anual pós-safra `2025→2026` e governança LGPD do Volume `raw_files`.
