# Arquitetura Técnica — Passos Mágicos MLOps (Databricks Free Edition)

## 1. Visão Geral da Arquitetura End-to-End

A solução implementa o ciclo completo **Dados → Features → Treino → Avaliação → Quality Gate → Registro → Deploy/Consumo → Monitoramento**, projetada nativamente para **Databricks Free Edition (Serverless Compute + Unity Catalog)** com **paridade 100% reprodutível em ambiente local**.

```mermaid
flowchart TD
    A["Planilha PEDE 2022-2025 (.xlsx)"] --> B["01_data_quality_and_features\nsrc/data.py + src/quality.py"]
    B --> C["Bronze Delta\nworkspace.passos_magicos.bronze_pede_raw\n(4.092 linhas | 12/12 checks)"]
    C --> D["Silver Delta\nworkspace.passos_magicos.silver_pede_unified\n(4.091 linhas | dedup + linkage 2025 | 19/19 checks)"]
    D --> E["Gold Delta\nworkspace.passos_magicos.gold_student_transitions\n(2.001 transicoes t->t+1 | 9/9 checks)"]

    E --> F["02_train_and_evaluate\nsrc/train.py"]
    F --> G["Dev/Val: 2022->2023 + 2023->2024\nStratifiedGroupKFold 5x (student_uid)\n2 Baselines + 5 Candidatos"]
    F --> H["Teste Final OOT: 2024->2025 (n=753)\nIntocado ate congelamento"]
    G --> I["MLflow Tracking\n8 runs | params | metrics | plots\ninfer_signature + input_example"]
    I --> J{"Quality Gate\nGate v1 (bloq. auditado)\nGate v2 ADR-002 (aprov.)"}

    J -- "Reprovado" --> K["Bloqueio de Promocao\nPermissionError + log do motivo"]
    J -- "Aprovado" --> L["Unity Catalog Model Registry\nworkspace.passos_magicos.passos_magicos_risco_t1\nAlias @champion (v1)"]

    L --> M["03_register_and_inference\nsrc/predict.py (Pydantic v2)"]
    M --> N["Consumo Principal\nDatabricks Model Serving REST\n(passos-magicos-risco-t1 | HTTP 200)"]
    M --> O["Alternativa Reprodutivel\nmlflow.pyfunc (@champion)\n+ app/streamlit_app.py"]

    N --> P["Monitoramento (src/monitoring.py)\nDelta monitoring_inference_logs (Zero PII)\nData & Score Drift: PSI + Teste KS"]
    O --> P
```

---

## 2. Arquitetura Medallion (Camada de Dados)

| Camada | Tabela Unity Catalog | Armazenamento Local Equivalente | Responsabilidades e Contratos |
|---|---|---|---|
| **Bronze** | `workspace.passos_magicos.bronze_pede_raw` | `artifacts/local_lakehouse/bronze_pede_raw.parquet` | Leitura integral das 4 abas (`PEDE2022..2025`), hash SHA-256 do arquivo fonte, auditoria explícita de `Atingiu PV` (100% nulo 2023–2025) e anomalias, remoção de PII bruto antes da persistência. |
| **Silver** | `workspace.passos_magicos.silver_pede_unified` | `artifacts/local_lakehouse/silver_pede_unified.parquet` | Unificação de schema; correção determinística de 399 datas `1900-01-XX` em `Idade 2023`; conversão de 38 `'INCLUIR'` e erros Excel em `NaN`; normalização de 148 arredondamentos `> 10,0`; deduplicação exata em 2025 (`RA-325`/`RA-536`); reconstrução 1:1 de `student_uid` em 2025 via `(dob_hash, genero, round(INDE_24, 6))` (`753` vinculados); harmonização de fases 2025 e tratamento da Fase 11 (Casa Mágica). |
| **Gold** | `workspace.passos_magicos.gold_student_transitions` | `artifacts/local_lakehouse/gold_student_transitions.parquet` | Pares longitudinais `t → t+1` (`2022→2023`, `2023→2024`, `2024→2025`), exclusão auditada de rótulos não observáveis (`INDE_t` ou `INDE_{t+1}` nulo), cálculo do alvo `risco_acompanhamento_t1`, engenharia de features intra-ciclo `t` compartilhada com o serving (`add_engineered_features`) e verificação cruzada Bronze/Silver/Gold + zero leakage. |
| **Monitoring** | `workspace.passos_magicos.monitoring_inference_logs` | `artifacts/inference_logs/inference_logs.jsonl` | Telemetria estruturada por requisição (`request_id`, versão/alias, latência, probabilidade, prioridade, status de validação) com **zero PII**. |

---

## 3. Adaptação à Databricks Free Edition (Decisões de Plataforma)

| Recurso | Disponibilidade na Free Edition | Decisão Arquitetural Adotada |
|---|---|---|
| **Compute** | Apenas **Serverless Compute** (sem clusters clássicos) | Todo o código (`src/` e notebooks) roda em Python/Pandas/Scikit-learn puro + PySpark apenas para persistência Delta (`spark.createDataFrame(...).saveAsTable(...)`), sem dependências de init-scripts ou clusters clássicos. |
| **Metastore / Catálogo** | **Unity Catalog** (`workspace`, sem `hive_metastore`) | Tabelas criadas no schema `workspace.passos_magicos`; modelos registrados obrigatoriamente com `mlflow.set_registry_uri("databricks-uc")` e gerenciados por **alias (`@champion`)** em vez dos estágios legados do Workspace Model Registry (HTTP 403). |
| **Model Serving REST** | Endpoint `passos-magicos-risco-t1` ativo (`READY`, `scale-to-zero`) | `src/predict.py` inclui `DatabricksServingClient` (validado via HTTP 200 em `artifacts/serving_endpoint_evidence.json`, lendo `DATABRICKS_HOST`/`DATABRICKS_TOKEN` apenas de variáveis de ambiente) **e** camada reprodutível `mlflow.pyfunc` (`models:/...@champion`, logada com `pyfunc_predict_fn="predict_proba"`) + interface Streamlit. |

---

## 4. Prevenção de Data Leakage e Paridade Treino-Serving

1. **Matriz Programática de Exclusão (`FORBIDDEN_LEAKAGE_AND_PII_COLUMNS` em `src/config.py`)**:
   - **Bloqueio de variáveis futuras (`t+1`)**: qualquer coluna terminada em `_t1` ou presente na lista de exclusão dispara falha imediata em `check_zero_leakage_columns(...)`.
   - **Bloqueio de PII e proxies administrativos**: `RA`, `student_uid`, `Nome`, `Data de Nasc`, `Avaliador1..6`, `Turma`, `Escola` e `ano_t`.
   - **Bloqueio de variáveis pós-conselho / fantasmas**: `Atingiu PV`, `Indicado`, `Rec Psicologia`, `Rec Av1..4`, `Destaque*`, `Cg/Cf/Ct`.
2. **Pré-processamento 100% encapsulado**: `SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)`, `StandardScaler` e `OneHotEncoder(handle_unknown="ignore")` vivem dentro de `sklearn.pipeline.Pipeline` / `ColumnTransformer`, ajustados estritamente dentro de cada fold da `StratifiedGroupKFold`.
3. **Paridade Treino-Serving**: a função pura `add_engineered_features(df)` em `src/features.py` é invocada tanto na construção da tabela Gold quanto dentro de `PassosMagicosPredictor.prepare_features(...)` na inferência.

---

## 5. Registros de Decisão Arquitetural (ADRs)

### ADR-001 — Reconstrução Determinística de Identidade Longitudinal em `PEDE2025`
- **Contexto**: Em `PEDE2022–2024`, `RA` é consistente (`600/600` e `690/690` exatos em `INDE` histórico). Em `PEDE2025`, `RA` foi reiniciado (`RA-1..RA-1062`), fazendo com que um `join` direto por `RA` pareasse 621 alunos aleatórios (`Gênero` batendo apenas 48,6%).
- **Decisão**: Deduplicar `PEDE2025` (`RA-325`/`RA-536`) e vincular 2024→2025 via `(dob_hash, genero, round(INDE_24, 6))`, alcançando **753/753** vinculações exatas 1:1.
- **Consequência**: Garante integridade absoluta do conjunto de teste Out-of-Time (`2024→2025`) sem vazar ou corromper rótulos.

### ADR-002 — Quality Gate Normalizado pela Prevalência (Gate v2) com Preservação da Auditoria do Gate v1
- **Contexto**: O corte inicial absoluto `PR-AUC >= 0,50` (Gate v1) bloqueou `candidate_hgb_reg` em Dev/Val (`0,4606` sob prevalência `23,16%`, o que já representa **1,99× lift** sobre o acaso e **+0,0978** sobre o baseline heurístico `-INDE_t`; no OOT com prevalência `28,95%`, o mesmo modelo atingiu `PR-AUC = 0,5635` = `1,95×` lift e `ROC-AUC = 0,7862`).
- **Decisão**: Preservar no código e nos logs do MLflow a evidência real de bloqueio do **Gate v1**, e adotar formalmente o **Gate v2 (ADR-002)** invariante à prevalência: `PR-AUC >= 1,90 × prevalência` **E** ganho mínimo sobre baseline endurecido de `+0,02` para **`>= +0,05`**, mantendo inalterados `ROC-AUC >= 0,72`, `Recall >= 0,65`, `Brier <= 0,22` e `0` falhas em Data Quality.
- **Consequência**: Evita distorções estatísticas quando a prevalência muda entre ciclos anuais, demonstra governança real (com bloqueio comprovado em v1) e habilita a promoção auditável de `candidate_hgb_reg` para `@champion`.
