# Plano de Monitoramento, Drift e Governança em Produção

## 1. Métricas Operacionais e de Qualidade Monitoradas

| Dimensão | Indicador | Fonte | Limiar de Atenção | Limiar Crítico (Ação Imediata) |
|---|---|---|---|---|
| **Saúde do Serviço** | Taxa de erro de validação (`validation_error`) | `monitoring_inference_logs` | `> 2%` das chamadas | `> 5%` (investigar contrato do cliente) |
| **Latência** | Latência P95 por inferência individual | `monitoring_inference_logs` | `> 200 ms` | `> 500 ms` |
| **Qualidade de Dados** | Aumento na taxa de nulos (`null_rate_shift`) | `src/monitoring.py` | `>= +5 p.p.` | `>= +15 p.p.` |
| **Data Drift (PSI)** | Population Stability Index por feature | `compute_psi()` | `0,10 <= PSI < 0,25` | `PSI >= 0,25` |
| **Data Drift (KS)** | Teste Kolmogorov-Smirnov 2 amostras | `ks_2samp()` | `p < 0,01` e `KS >= 0,12` | `p < 0,001` e `KS >= 0,25` |
| **Score Drift** | PSI sobre as probabilidades previstas | `score_drift.score_psi` | `0,10 <= PSI < 0,25` | `PSI >= 0,25` |
| **Performance Real (anual)** | `PR-AUC`, `ROC-AUC`, `Recall`, `Brier` pós-fechamento `t+1` | Novo ciclo PEDE `t+1` | Queda `> 0,04` em `ROC-AUC` ou `Recall < 0,65` | Violação do Quality Gate v2 (ADR-002) |

---

## 2. Telemetria de Inferência (Zero PII)

Todas as chamadas a `PassosMagicosPredictor.predict_single(...)` — sejam válidas (`status="ok"`) ou rejeitadas (`status="validation_error"`) — gravam registros estruturados via `persist_inference_logs(...)`:
- **Na Databricks:** tabela Delta `workspace.passos_magicos.monitoring_inference_logs` (modo `append`, `mergeSchema=true`).
- **Localmente:** `artifacts/inference_logs/inference_logs.jsonl`.
- **Campos persistidos (Zero PII):** `request_id` (UUID), `timestamp_utc`, `model_name`, `model_version`, `model_alias`, `inference_backend`, `status`, `latency_ms`, `risk_probability`, `flagged_for_triage`, `priority_tier`, indicadores agregáveis (`inde_t`, `ida_t`, `ieg_t`, `ipv_t`, `fase_grupo_t`, `tipo_instituicao_t`) e `error_summary`.
- **Campos proibidos:** `nome`, `ra`, `data_de_nasc`, `escola`, `avaliador*`. O próprio contrato Pydantic (`ConfigDict(extra="forbid")`) impede que PII atravesse a fronteira da API.

---

## 3. Evidências Reais da Simulação de Data Drift (PSI + Teste KS)

Executado no `Notebook 03` (`src/monitoring.py::run_drift_simulation`) comparando a base de referência **Dev (`2022–2024`, `n=1.248`)** contra três lotes:

| Lote Avaliado | `n` | Status Geral | Features em Drift Severo | Score PSI | Interpretação Operacional |
|---|---:|---|---|---:|---|
| **`lote_saudavel_simulado`** | 300 | **`STABLE`** | nenhuma (`0`) | **0,0322** | Comportamento esperado em operação normal (`KS p-value = 0,92` nos scores). |
| **`lote_real_oot_2024_2025`** *(real)* | 753 | **`CRITICAL_DRIFT`** | `iaa_t` (`1,18`), `ips_t` (`1,23`), `ipp_t` (`null_shift = -45,7 p.p.`), `tempo_passos_t` (`2,49`) | **0,1198** *(Moderado)* | **Achado real de produção:** reflete a introdução do `IPP` em 2023 (ausente em 2022), mudança nas escalas de `IAA`/`IPS` em 2024 e renovação de coorte (`Ano ingresso >= 2021`). Apesar do drift de entrada, o Score PSI ficou em `0,1198` e o desempenho OOT manteve `ROC-AUC = 0,7862` — justificando retreinamento periódico ao fim do ciclo 2025! |
| **`lote_drift_severo_simulado`** | 300 | **`CRITICAL_DRIFT`** | `inde_t` (`3,96`), `ida_t` (`2,23`), `ieg_t` (`6,95`), `ips_t` (`5,40`), `ipp_t` (`null_shift = +22,7 p.p.`), `ipv_t` (`1,42`) | **2,1284** *(Severo)* | Simulação de choque estrutural (quedas de `-1,2` a `-1,8` pts nos indicadores + injeção de nulidade sobre `ipp_t` não-nulo elevando a taxa de ausentes em `+22,7 p.p.`): detector disparou alerta crítico imediatamente (`6` features em drift severo e `Score PSI = 2,1284`). |

Gráfico gerado e salvo no MLflow/Notebook 03: `artifacts/plots/drift_monitoring_simulation.png`.

---

## 4. Cadência de Operação, Retreinamento e Playbook de Rollback

1. **Cadência na Databricks (Workflows / Jobs quando disponível na conta, ou execução agendada de fim de ciclo)**:
   - **Mensal / por lote de entrada**: executar `evaluate_batch_drift(...)` sobre `monitoring_inference_logs` vs. `reference_dev_features.parquet`.
   - **Anual (fechamento PEDE `t+1`)**: reexecutar `Notebook 01 → Notebook 02 → Notebook 03` incorporando a nova transição observada (`2025→2026`), recalibrar probabilidades e revalidar o **Quality Gate v2 (ADR-002)**.
2. **Gatilhos de Retreinamento**:
   - `Score PSI >= 0,25` **OU** `>= 3` features críticas (`inde_t`, `ida_t`, `ieg_t`, `ipv_t`, `fase_ord_t`) com `PSI >= 0,25`;
   - **OU** mudança metodológica da ONG (como a reestruturação de fases de 2025 ou expansão da Casa Mágica);
   - **OU** degradação real pós-ciclo (`Recall < 0,65` ou `Brier > 0,22` ou `PR-AUC < 1,90 × prevalência`).
3. **Playbook de Rollback Seguro no Unity Catalog**:
   - Como o consumo aponta para o alias **`models:/workspace.passos_magicos.passos_magicos_risco_t1@champion`** (nunca versão fixa no código cliente), um rollback imediato para a versão anterior estável (`vN-1`) exige apenas uma operação atômica no Unity Catalog:
     ```python
     from mlflow.tracking import MlflowClient
     client = MlflowClient()
     client.set_registered_model_alias(
         name="workspace.passos_magicos.passos_magicos_risco_t1",
         alias="champion",
         version="<versao_anterior_estavel>",
     )
     ```
   - Nenhum código de aplicação precisa ser alterado; toda troca de alias fica auditada no histórico do Unity Catalog.

---

## 5. Governança, Privacidade (LGPD) e Segurança
- **Minimização de dados (LGPD)**: apenas indicadores educacionais anonimizados trafegam pelo modelo; menores de idade nunca são identificáveis em logs, notebooks ou artefatos do GitHub.
- **Gestão de segredos**: credenciais Databricks jamais entram em código-fonte — apenas via Databricks Secrets ou variáveis de ambiente (`DATABRICKS_HOST`, `DATABRICKS_TOKEN`).
- **Supervisão humana obrigatória**: toda resposta da API e da interface Streamlit exibe o aviso de uso responsável (`RESPONSIBLE_USE_DISCLAIMER`).
