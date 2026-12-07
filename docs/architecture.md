# Arquitetura Técnica — Passos Mágicos MLOps (Databricks Free Edition)

## 1. Visão Geral da Arquitetura End-to-End

A solução implementa o ciclo completo **Dados → Features → Treino → Avaliação → Quality Gate → Registro → Deploy/Consumo → Monitoramento**, orquestrada declarativamente via **Databricks Asset Bundle (`databricks.yml` / Lakeflow Job persistente)** na **Databricks Free Edition (Serverless Compute + Unity Catalog + Model Serving)**, com **paridade 100% reprodutível em ambiente local e Docker**.

```mermaid
flowchart TD
    A["Planilha PEDE 2022-2025 (.xlsx em UC Volume raw_files)"] --> B["Task 01: 01_data_quality_and_features\nsrc/data.py + src/features.py + src/quality.py"]
    B --> C["Bronze Delta (Reprocessavel, Zero PII bruto)\nworkspace.passos_magicos.bronze_pede_raw\n(4.092 linhas | payload_json + hashes | 16/16 checks)"]
    C --> D["Silver Delta (Lida diretamente da Bronze)\nworkspace.passos_magicos.silver_pede_unified\n(4.091 linhas | cummin ano_ingresso | 25/25 checks)"]
    D --> E["Gold Delta\nworkspace.passos_magicos.gold_student_transitions\n(2.001 transicoes t->t+1 | 10/10 checks)"]

    E --> F["Task 02: 02_train_and_evaluate\nsrc/train.py"]
    F --> G["Dev/Val: 2022->2023 + 2023->2024\nStratifiedGroupKFold 5x + GroupCalibratedClassifier\nNested OOF Threshold + Backtest Temporal 22->23 -> 23->24"]
    F --> H["Teste Final OOT: 2024->2025 (n=753)\nIntocado ate aprovacao Fail-Closed"]
    G --> I["MLflow Tracking (Databricks)\n8 runs | params | metrics | plots\nPyFunc 19 raw cols + FeatureEngineeringTransformer"]
    I --> J{"Quality Gate A Priori (Fail-Closed)\nGate v1 (bloq. auditado)\nGate v2 ADR-002 (aprovado em Dev)"}

    J -- "Reprovado" --> K["Bloqueio Fail-Closed\nOOT intocado | joblib nao sobrescrito\nPermissionError no registro"]
    J -- "Aprovado" --> L["Unity Catalog Model Registry\nworkspace.passos_magicos.passos_magicos_risco_t1\nAlias @champion (v2) + COMMENTs"]

    L --> M["Task 03: 03_register_and_inference\nsrc/predict.py + src/serving_model.py"]
    M --> N["Consumo Principal (Zero Skew)\nDatabricks Model Serving REST\n(passos-magicos-risco-t1 v2 | HTTP 200)"]
    M --> O["Alternativa Reprodutivel\nmlflow.pyfunc (@champion)\n+ app/streamlit_app.py (Docker)"]

    N --> P["Monitoramento (src/monitoring.py)\nDelta monitoring_inference_logs (12 num + 4 cat, Zero PII)\nData/Categorical/Score Drift: PSI + KS + TVD"]
    O --> P
```

---

## 2. Arquitetura Medallion (Camada de Dados — 51/51 Checks Aprovados)

| Camada | Tabela Unity Catalog | Armazenamento Local Equivalente | Responsabilidades, Contratos e Governança |
|---|---|---|---|
| **Bronze** | `workspace.passos_magicos.bronze_pede_raw` | `artifacts/local_lakehouse/bronze_pede_raw.parquet` | Ingestão das 4 abas (`PEDE2022..2025`), hash SHA-256 do arquivo fonte, auditoria de `Atingiu PV` (100% nulo 2023–2025), detecção de duplicidade de conteúdo (`RA-325`/`RA-536`), remoção de PII bruto e persistência de `payload_json` completo + hashes (`ra_hash_global`, `ra_hash`, `dob_hash`), tornando a camada **100% reprocessável**. `16/16` checks + `COMMENT`s UC. |
| **Silver** | `workspace.passos_magicos.silver_pede_unified` | `artifacts/local_lakehouse/silver_pede_unified.parquet` | **Reconstruída diretamente da Bronze (`bronze_source=None`)**; corrige 399 datas `1900-01-XX` em `Idade 2023`; converte 38 `'INCLUIR'` e erros Excel em `NaN`; normaliza 148 arredondamentos `> 10,0`; deduplica `RA-325`/`RA-536`; vincula 753/753 alunos `2024→2025` (ADR-001); extrai `pedra_anterior` nos 4 anos; reconcilia `ano_ingresso` causalmente via `cummin()` (`314` linhas corrigidas, `0` regressões de `tempo_passos`); audita divergências de gênero (`12`), DOB (`287`) e veteranos 2025 sem `INDE 24` (`13`). `25/25` checks + `COMMENT`s UC. |
| **Gold** | `workspace.passos_magicos.gold_student_transitions` | `artifacts/local_lakehouse/gold_student_transitions.parquet` | Pares longitudinais `t → t+1` ordenados deterministicamente (`ano_t`, `student_uid`); exclui rótulos não observáveis; calcula `risco_acompanhamento_t1` nas fronteiras oficiais PEDE 2025 (`<= 6,0` / `<= 7,0`); verifica zero leakage (`RAW_INPUT_FEATURES` e `ALL_MODEL_FEATURES`) e reconciliação cruzada Bronze/Silver/Gold. `10/10` checks + `COMMENT`s UC. |
| **Monitoring** | `workspace.passos_magicos.monitoring_inference_logs` | `artifacts/inference_logs/inference_logs.jsonl` | Telemetria estruturada por requisição (`mlflow_registry_pyfunc` e `databricks_model_serving_rest`) com **todas as 12 features numéricas monitoradas + 4 categóricas**, latência, score, faixa e erros de contrato — **zero PII** + `COMMENT`s UC. |

---

## 3. Adaptação à Databricks Free Edition e Orquestração (DABs)

| Recurso | Configuração na Free Edition | Decisão Arquitetural Adotada |
|---|---|---|
| **Orquestração** | **Lakeflow Jobs** via `databricks.yml` (DABs) | Job persistente `passos_magicos_mlops_pipeline` (`job_id = 1017086047001310`) encadeando `01_data_quality_and_features → 02_train_and_evaluate → 03_register_and_inference` em Serverless Environment v4. |
| **Compute** | **Serverless Compute** (`PERFORMANCE_OPTIMIZED` para validação sob demanda; `STANDARD` para batch agendado) | Código modular em Python/Pandas/Scikit-learn + PySpark para Delta (`saveAsTable`), com sanitização de `df.attrs` do Spark Connect (`PlanMetrics`) e ordenação canônica determinística em `load_dataframe`. |
| **Unity Catalog** | Catálogo `workspace`, schema `passos_magicos` | Tabelas Delta, colunas principais, modelo registrado (`workspace.passos_magicos.passos_magicos_risco_t1`) e versão `v2 @champion` documentados com `COMMENT`s e tags de governança. |
| **Model Serving REST** | Endpoint `passos-magicos-risco-t1` (`config_version=2`, `READY`, `scale-to-zero`) | Serve `PassosMagicosServingModel` (`v2`, PyFunc bruto de 19 colunas com Pydantic + `FeatureEngineeringTransformer` embutidos). Inference Tables nativas do AI Gateway retornaram limitação de workspace na Free Edition; compensado por telemetria completa em `workspace.passos_magicos.monitoring_inference_logs`. |

---

## 4. Prevenção de Data Leakage, Zero Skew e Governança LGPD do Volume Bruto

1. **Matriz Programática de Exclusão (`FORBIDDEN_LEAKAGE_AND_PII_COLUMNS` em `src/config.py`)**:
   - Bloqueia todas as variáveis futuras (`_t1`), identificadores/PII (`ra`, `student_uid`, `nome`, `data_de_nasc`, `avaliador1..6`), variáveis pós-conselho/fantasmas (`atingiu_pv`, `indicado`, `rec_*`, `cg/cf/ct`) e proxies (`turma`, `escola`, `ano_t`).
   - Exclusão adicional de redundâncias colineares exatas (`dist_quartzo_t`, `dist_ametista_t`, `media_notas_t`) e feature morta em Dev (`eh_casa_magica_t`).
2. **Zero Training-Serving Skew (`src/serving_model.py` + `src/features.py`)**:
   - `FeatureEngineeringTransformer` e `ColumnTransformer` vivem dentro do `sklearn.pipeline.Pipeline`, encapsulado em `PassosMagicosServingModel(mlflow.pyfunc.PythonModel)` com validação `StudentCycleInput` embutida. Tanto o REST endpoint quanto o `pyfunc` local consomem exatamente as **19 colunas brutas** (`RAW_INPUT_FEATURES`).
3. **Política LGPD para o Volume Bruto (`raw_files`)**:
   - A planilha original `BASE DE DADOS PEDE - DATATHON.xlsx` (contendo `Data de Nasc` e nomes de avaliadores) reside exclusivamente em `/Volumes/workspace/passos_magicos/raw_files` (acesso restrito ao owner do catálogo; jamais versionada no GitHub).
   - **Retenção e minimização**: após ingestão auditada na Bronze reprocessável (que descarta PII bruto e persiste apenas hashes SHA-256 truncados + indicadores educacionais), o acesso operacional de cientistas/analistas e do serviço de inferência restringe-se às tabelas `bronze_pede_raw`, `silver_pede_unified`, `gold_student_transitions` e `monitoring_inference_logs`, permitindo expurgo/arquivamento controlado do arquivo bruto conforme janela de auditoria da ONG.

---

## 5. Registros de Decisão Arquitetural (ADRs)

### ADR-001 — Reconstrução Determinística de Identidade Longitudinal em `PEDE2025`
- **Contexto**: Em `PEDE2022–2024`, `RA` é consistente (`600/600` e `690/690` exatos em `INDE` histórico). Em `PEDE2025`, `RA` foi reiniciado (`RA-1..1062`), fazendo com que um `join` direto por `RA` pareasse 621 alunos incorretamente (`Gênero` batendo apenas 48,6%).
- **Decisão**: Deduplicar `PEDE2025` (`RA-325`/`RA-536`) e vincular `2024→2025` via `(dob_hash, genero, round(INDE_24, 6))`, alcançando **753/753** vinculações exatas 1:1 (com auditoria explícita de 13 veteranos 2025 sem `INDE 24` que permanecem isolados por falta de chave segura).
- **Consequência**: Garante integridade absoluta do conjunto de teste Out-of-Time (`2024→2025`) sem corromper rótulos.

### ADR-002 — Quality Gate *a priori* Normalizado pela Prevalência de Dev (Gate v2) e Fail-Closed
- **Contexto**: Em classificação desbalanceada, o valor esperado de `PR-AUC` de um classificador aleatório é igual à prevalência $p$ da classe positiva. Um piso absoluto rígido como `PR-AUC >= 0,50` (Gate v1) torna o critério dependente da taxa base de cada safra: sob prevalência de Dev $p = 23{,}16\%$, exigir `0,50` equivale a um lift de $2{,}16\times$, enquanto sob $p = 35\%$ equivaleria a apenas $1{,}43\times$.
- **Decisão**: Formular o **Gate v2 (ADR-002)** estritamente sobre propriedades **de Dev/Val** (sem qualquer inspeção do conjunto OOT), combinando:
  1. **Lift invariante à prevalência de Dev**: `PR-AUC >= 1,90 × prevalência_dev` (`>= 0,4400` para $p = 23{,}16\%$);
  2. **Ganho endurecido sobre baseline de negócio (`-INDE_t`)**: `PR-AUC_candidato - PR-AUC_baseline >= +0,05` (endurecido em relação ao `+0,02` do Gate v1);
  3. **Pisos de discriminação, cobertura, calibração e qualidade**: `ROC-AUC >= 0,72`, `Recall (Nested OOF) >= 0,65`, `Brier <= 0,22` e `0` falhas em Data Quality (`>= 1` check executado).
  4. **Execução estritamente Fail-Closed**: se o Gate reprovar, o pipeline interrompe antes de ajustar em Dev completo, **não avalia o OOT** e **não sobrescreve `champion_model.joblib`**.
- **Consequência**: O Gate v1 permanece documentado e testado como prova real de bloqueio (`PermissionError`), enquanto o Gate v2 governa a promoção auditável de `candidate_gb_reg` (`PR-AUC = 0,4661`, `2,01×` lift, `+0,1033` sobre `-INDE_t`, `ROC-AUC = 0,7573`, `Recall Nested = 0,7924`, `Brier = 0,1519`) para `v2 @champion` antes de qualquer leitura do OOT.
