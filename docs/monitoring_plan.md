# Plano de Monitoramento, Drift e Governança em Produção

## 1. Métricas Operacionais e de Qualidade Monitoradas

| Dimensão | Indicador | Fonte | Limiar de Atenção | Limiar Crítico (Ação Imediata) |
|---|---|---|---|---|
| **Saúde do Serviço** | Taxa de erro de validação (`validation_error`) | `monitoring_inference_logs` | `> 2%` das chamadas | `> 5%` (investigar contrato do cliente) |
| **Latência** | Latência P95 por inferência individual | `monitoring_inference_logs` | `> 200 ms` (local) / `> 1.500 ms` (cold-start REST) | `> 500 ms` (local) / `> 3.000 ms` (warm REST) |
| **Integridade de Schema** | Colunas monitoradas ausentes (`missing_monitored_features`) | `evaluate_batch_drift()` | Qualquer coluna ausente (`WARNING_DRIFT` + warning) | Modo `strict_schema=True` levanta `ValueError` |
| **Qualidade de Dados** | Aumento na taxa de nulos (`null_rate_shift`) | `src/monitoring.py` | `>= +5 p.p.` | `>= +15 p.p.` |
| **Data Drift Numérico (PSI + KS)** | PSI e KS 2-amostras nas **12 features monitoradas** | `compute_psi()`, `ks_2samp()` | `0,10 <= PSI < 0,25` ou (`p < 0,01` e `KS >= 0,12`) | `PSI >= 0,25` |
| **Drift Categórico (PSI + TVD)** | PSI, Total Variation Distance e categorias inéditas nas **4 categóricas** | `compute_categorical_drift()` | `0,10 <= PSI < 0,25` ou `TVD >= 0,10` | `PSI >= 0,25` ou `TVD >= 0,20` ou `unseen >= 10%` |
| **Score Drift** | PSI sobre probabilidades previstas vs. **Dev OOF** (sem viés *in-sample*) | `score_drift.score_psi` | `0,10 <= PSI < 0,25` | `PSI >= 0,25` |
| **Performance Real (anual)** | `PR-AUC`, `ROC-AUC`, `Recall`, `Brier` pós-fechamento `t+1` | Novo ciclo PEDE `t+1` | Queda `> 0,04` em `ROC-AUC` ou `Recall < 0,65` | Violação do Quality Gate v2 (ADR-002) |

---

## 2. Telemetria de Inferência (Zero PII — 100% de Paridade com Drift)

Todas as chamadas a `PassosMagicosPredictor.predict_single(...)` (tanto via `mlflow_registry_pyfunc` quanto via `databricks_model_serving_rest`, válidas ou rejeitadas) gravam registros estruturados via `persist_inference_logs(...)`:
- **Na Databricks:** tabela Delta `workspace.passos_magicos.monitoring_inference_logs` (modo `append`, `mergeSchema=true`, `COMMENT`s Unity Catalog aplicados, contendo registros reais de `mlflow_registry_pyfunc` e `databricks_model_serving_rest`).
- **Localmente:** `artifacts/inference_logs/inference_logs.jsonl`.
- **Limitação da Free Edition auditada empiricamente:** a habilitação de AI Gateway Inference Tables no endpoint `passos-magicos-risco-t1` retornou `"Inference table is not currently supported for this endpoint type in this workspace"` (documentado em `artifacts/serving_endpoint_evidence.json`). Por isso, a camada de aplicação/serving cliente persiste a telemetria completa diretamente na tabela Delta `monitoring_inference_logs`.
- **Campos persistidos (Zero PII — 28 colunas):** metadados de execução (`request_id`, `timestamp_utc`, `model_name`, `model_version`, `model_alias`, `inference_backend`, `status`, `latency_ms`, `risk_probability`, `flagged_for_triage`, `priority_tier`, `error_summary`), **100% das 12 features numéricas monitoradas** (`inde_t`, `ida_t`, `ieg_t`, `iaa_t`, `ips_t`, `ipp_t`, `ipv_t`, `ian_t`, `defasagem_t`, `idade_t`, `tempo_passos_t`, `fase_ord_t`) e **100% das 4 categóricas monitoradas** (`fase_grupo_t`, `tipo_instituicao_t`, `genero_t`, `pedra_anterior_t`).
- **Campos proibidos:** `nome`, `ra`, `data_de_nasc`, `escola`, `avaliador*`. Na camada cliente/app, `StudentCycleInput` (`extra="forbid"`) bloqueia ativamente com `validation_error`; no endpoint REST, a assinatura MLflow de 19 colunas também descarta qualquer coluna não declarada antes da execução do modelo.

---

## 3. Evidências Reais da Simulação de Drift (PSI + KS + TVD Categórico + Dev OOF Score PSI)

Executado no `Notebook 03` (`src/monitoring.py::run_drift_simulation`, recomputando integralmente `add_engineered_features` após perturbações e usando `oof_risk_score` de Dev como referência de scores sem viés *in-sample*), comparando **Dev (`2022–2024`, `n=1.248`)** contra três lotes:

| Lote Avaliado | `n` | Status Geral | Features em Drift Severo | Features em Drift Moderado | Score PSI *(vs. Dev OOF)* | Interpretação Operacional |
|---|---:|---|---|---|---:|---|
| **`lote_saudavel_simulado`** | 300 | **`STABLE`** | nenhuma (`0`) | nenhuma (`0`) | **0,0175** | Operação normal com features derivadas 100% consistentes. |
| **`lote_real_oot_2024_2025`** *(real)* | 753 | **`CRITICAL_DRIFT`** | `iaa_t`, `ips_t`, `ipp_t` (`null_shift = -45,7 p.p.`) | `inde_t`, `ipv_t`, `ian_t`, `defasagem_t`, `tempo_passos_t`, `fase_ord_t`, `pedra_anterior_t` *(categórico)* | **0,0867** *(Estável)* | **Achado real de produção:** após reconciliar causalmente `ano_ingresso`, o falso drift severo em `tempo_passos_t` (`PSI=2,49`) desapareceu; persistem mudanças genuínas de questionário em `IAA`/`IPS`/`IPP` e composição categórica de `pedra_anterior_t`, enquanto a distribuição dos scores se manteve estável (`0,0867 < 0,10`) e o OOT alcançou `ROC-AUC = 0,7911`. |
| **`lote_drift_severo_simulado`** | 300 | **`CRITICAL_DRIFT`** | `inde_t`, `ida_t`, `ieg_t`, `ips_t`, `ipp_t` (`+20 p.p.` nulos), `ipv_t` | nenhuma (`0`) | **2,9969** *(Severo)* | Choque estrutural (quedas de `-0,9` a `-1,8` pts + injeção de nulos em `ipp_t`, com recálculo das derivadas): detector dispara alerta crítico imediato (`6` features severas + `Score PSI = 2,9969`). |

Gráfico versionado em `artifacts/plots/drift_monitoring_simulation.png`.

---

## 4. Cadência de Operação, Retreinamento e Playbook de Rollback (2 Etapas Obrigatórias)

1. **Orquestração na Databricks (DABs / Lakeflow Job `passos_magicos_mlops_pipeline`):**
   - **Mensal / por lote de entrada**: executar `evaluate_batch_drift(..., strict_schema=True)` sobre `workspace.passos_magicos.monitoring_inference_logs` vs. `reference_dev_features.parquet`.
   - **Anual (fechamento PEDE `t+1`)**: reexecutar o Job `01 → 02 → 03` incorporando a nova safra (`2025→2026`), revalidando o Quality Gate v2 (fail-closed) e monitorando separadamente a Fase 11 (Casa Mágica).
2. **Gatilhos de Retreinamento:**
   - `Score PSI >= 0,25` **OU** `>= 3` features críticas (`inde_t`, `ida_t`, `ieg_t`, `ipv_t`, `fase_ord_t`) com `PSI >= 0,25`;
   - **OU** drift categórico severo (`TVD >= 0,20` ou `unseen_share >= 10%`);
   - **OU** mudança metodológica da ONG ou violação do Quality Gate pós-ciclo.
3. **Playbook de Rollback Seguro (Unity Catalog + Databricks Model Serving):**
   - **Importante:** no Databricks Model Serving, `served_entities[].entity_version` fixa uma versão numérica específica (ex.: `"2"`). Portanto, reapontar apenas o alias `@champion` no Unity Catalog **atualiza consumidores `mlflow.pyfunc`, mas NÃO altera automaticamente o endpoint REST em produção**. Um rollback completo exige **duas etapas obrigatórias**:

   **Etapa 1 — Reapontar alias `@champion` no Unity Catalog (consumidores `pyfunc` / batch):**
   ```python
   from mlflow.tracking import MlflowClient
   client = MlflowClient()
   client.set_registered_model_alias(
       name="workspace.passos_magicos.passos_magicos_risco_t1",
       alias="champion",
       version="1",  # versão estável anterior
   )
   ```

   **Etapa 2 — Atualizar explicitamente o Endpoint REST e aguardar convergência (`READY` + `NOT_UPDATING`):**
   ```bash
   databricks serving-endpoints update-config passos-magicos-risco-t1 --json '{
     "served_entities": [{
       "name": "champion",
       "entity_name": "workspace.passos_magicos.passos_magicos_risco_t1",
       "entity_version": "1",
       "workload_size": "Small",
       "scale_to_zero_enabled": true
     }],
     "traffic_config": {"routes": [{"served_model_name": "champion", "traffic_percentage": 100}]}
   }' --profile passos-magicos-free

   # Confirmar AMBOS os estados antes de liberar tráfego:
   databricks serving-endpoints get passos-magicos-risco-t1 --profile passos-magicos-free
   # Verificar: state.ready == "READY" E state.config_update == "NOT_UPDATING"
   ```

   **Etapa 3 — Smoke Test pós-rollback:** executar uma requisição sintética válida (`HTTP 200`) e verificar o registro da nova `model_version` em `workspace.passos_magicos.monitoring_inference_logs`.

---

## 5. Governança, Privacidade (LGPD) e Segurança
- **Minimização de dados (LGPD)**: zero PII em tabelas Bronze/Silver/Gold/Logs, modelos, notebooks ou repositório GitHub; planilha bruta restrita ao UC Volume `raw_files` com acesso governado.
- **Gestão de segredos**: credenciais Databricks jamais entram em código-fonte — apenas via Databricks Secrets ou variáveis de ambiente (`DATABRICKS_HOST`, `DATABRICKS_TOKEN`).
- **Supervisão humana obrigatória**: toda resposta da API e do app Streamlit exibe `RESPONSIBLE_USE_DISCLAIMER`.
