# Passos Mágicos MLOps — Datathon Fase 5 (Databricks + MLflow + Unity Catalog)

Pipeline completo, auditado e reprodutível de **Machine Learning em Produção (MLOps)** desenvolvido para o **Datathon da Fase 5 — Pós-Tech IA Scientist (FIAP)**, utilizando a base longitudinal **PEDE (2022–2025)** da **Associação Passos Mágicos** na plataforma **Databricks Free Edition** (`Serverless Compute` + `Unity Catalog` + `Lakeflow Jobs / DABs` + `Model Serving`).

> **Uso Responsável:** As previsões produzidas por este modelo são **sinais probabilísticos de apoio à triagem psicopedagógica**, nunca rótulos definitivos sobre um estudante nem substitutos da avaliação humana.

---

## Integrantes do Grupo
- **Wilker Ferreira Cunha** — `wilker.ferreiracunha@gmail.com`
- **Tainá Julianotti** — `tainajulianotti@hotmail.com`
- **Gustavo Schilling Schutt** — `gustaschutt@hotmail.com`

---

## Visão Geral do Problema e Alvo Prospectivo (`t → t+1`)

1. **Auditoria do alvo original (`Atingiu PV`)**: na planilha real `BASE DE DADOS PEDE - DATATHON.xlsx`, `Atingiu PV` está **100% nulo em 2023 (1.014/1.014), 2024 (1.156/1.156) e 2025 (1.062/1.062)** — só existindo em 2022 (onde coincide com `IPV >= 8,375`).
2. **Alvo oficial adotado (`risco_acompanhamento_t1`)**: classificação binária prospectiva longitudinal (`t → t+1`), alinhada às fronteiras oficiais de Pedra do `PEDE 2025` (`Quartzo <= 6,0`; `Ágata <= 7,0`), 100% observável em `2022→2023`, `2023→2024` e `2024→2025`:
   - **`1` (priorizar triagem em `t+1`)** se `INDE_{t+1} <= 6,0` (faixa crítica **Quartzo**) **OU** (`INDE_{t+1} <= 7,0` **e** `INDE_{t+1} - INDE_t <= -0,3`, queda relevante na faixa **Ágata**);
   - **`0`** caso contrário.
   - Transições com `INDE_t` ou `INDE_{t+1}` ausentes são auditadas e excluídas (jamais colapsadas em `0` ou `1`).
3. **Achados críticos tratados no Lakehouse Medallion**:
   - **Bronze 100% reprocessável sem PII bruto**: `bronze_pede_raw` persiste `payload_json` completo sem PII (`Nome`, `Data de Nasc`, `Avaliador*`, `RA` em claro) + hashes SHA-256 deterministas, permitindo que a Silver reconstrua todas as safras diretamente da Bronze (`reprocessed_from_bronze = True`).
   - **Quebra da chave `RA` em `PEDE2025` (ADR-001)**: `RA` foi renumerado sequencialmente (`RA-1..1062`), inviabilizando `join` direto com 2024. A reconstrução determinística 1:1 via `(dob_hash, genero, round(INDE_24, 6))` vincula **753/753** estudantes únicos após deduplicar 1 registro exato (`RA-325`/`RA-536`).
   - **Reconciliação causal de `ano_ingresso` / `tempo_passos`**: `PEDE2024` e `PEDE2025` truncaram `Ano ingresso >= 2021` para veteranos. A reconciliação estritamente causal `cummin(ano_ingresso)` até o ano `t` corrigiu **314 registros** com `0` regressões longitudinais, eliminando drift artificial e restaurando a faixa `4_ou_mais_anos` no OOT (`n = 123`).
   - **Histórico `t-1` consistente (`pedra_anterior_t`)**: extraído de `Pedra 21/22/23/24` com cobertura homogênea nos 4 anos (`2022..2025`), sem proxy temporal de nulidade.
   - **Saneamento adicional**: 399 datas `1900-01-XX` recuperadas em `Idade 2023`, 38 `'INCLUIR'` (`Fase 9` / 2024) → `NaN`, 148 arredondamentos `> 10,0` normalizados, harmonização de fases 2025 e análise de sensibilidade específica para a **Casa Mágica (Fase 11)**.

---

## Principais Resultados Verificados (Databricks Free Edition — `v2 @champion`)

### Pipeline de Dados e Qualidade (51/51 checks aprovados + `COMMENT`s Unity Catalog)
| Camada | Tabela Unity Catalog (Databricks) | Registros | Checks Aprovados | Governança UC |
|---|---|---:|---:|---|
| **Bronze** | `workspace.passos_magicos.bronze_pede_raw` | 4.092 | 16 / 16 | Reprocessável, zero PII bruto, `COMMENT` aplicado |
| **Silver** | `workspace.passos_magicos.silver_pede_unified` | 4.091 | 25 / 25 | Reconciliação causal `tempo_passos`, `COMMENT` aplicado |
| **Gold** | `workspace.passos_magicos.gold_student_transitions` | 2.001 (`1.248` Dev + `753` OOT) | 10 / 10 | Zero leakage + consistência cruzada, `COMMENT` aplicado |
| **Monitoring** | `workspace.passos_magicos.monitoring_inference_logs` | Append-only (pyfunc + REST) | Schema 12 num + 4 cat | Zero PII, 100% paridade com drift, `COMMENT` aplicado |

### Modelagem, Calibração Group-Aware, Quality Gate (ADR-002) e OOT Intocado (`2024→2025`)
- **Validação rigorosa**: `StratifiedGroupKFold(n_splits=5)` agrupado por `student_uid` em Dev (`2022→2023` + `2023→2024`, prevalência `23,16%`), **calibração group-aware** (`GroupCalibratedClassifier`, zero vazamento de aluno entre treino e calibração), **avaliação de threshold OOF aninhada (nested)** e **backtest temporal estrito** (`2022→2023 → 2023→2024`).
- **Teste Out-of-Time (`2024→2025`, `n=753`, prevalência `29,22%`)**: mantido **intocado** até aprovação fail-closed no Quality Gate e congelamento do threshold (`0,21`, custo `3×FN + 1×FP` com `Recall >= 0,65`).

| Modelo | Papel | Dev CV `PR-AUC` | Dev CV `ROC-AUC` | Dev CV `Recall` *(Nested)* | Dev CV `Brier` | Backtest Temporal `23→24 PR-AUC` |
|---|---|---:|---:|---:|---:|---:|
| `baseline_dummy` | Baseline (prior) | 0,2308 | 0,4982 | 1,0000 | 0,1779 | 0,2198 |
| `baseline_heuristic_inde` | Baseline (regra `-INDE_t`) | 0,3628 | 0,6890 | 0,7509 | 0,1672 | 0,3869 |
| `candidate_et_calibrated` | Candidato (Group Cal.) | 0,4119 | 0,7404 | 0,6955 | 0,1566 | 0,4111 |
| `candidate_rf_calibrated` | Candidato (Group Cal.) | 0,4289 | 0,7454 | 0,7336 | 0,1554 | 0,4046 |
| `candidate_logreg_l2` | Candidato | 0,4457 | 0,7423 | 0,7197 | 0,1553 | 0,4053 |
| `candidate_hgb_reg` | Candidato | 0,4648 | 0,7555 | 0,7266 | 0,1528 | 0,3996 |
| **`candidate_gb_reg`** | **Campeão (`v2 @champion`)** | **0,4661** | **0,7573** | **0,7924** | **0,1519** | **0,4035** (`1,84×` lift) |

- **Avaliação Final Out-of-Time (`2024→2025`, `n=753`)**: **`PR-AUC = 0,5679`** (`1,94×` lift), **`ROC-AUC = 0,7911`**, **`Recall = 0,7818`**, **`Precision = 0,4986`**, **`F1 = 0,6088`**, **`Brier = 0,1734`**.
- **Sensibilidade Casa Mágica (`t+1`, `n=30`)**: excluindo os 30 estudantes da Fase 11 (`n=723`, `219` positivos), o modelo mantém `PR-AUC = 0,5712`, `ROC-AUC = 0,7853` e `Recall = 0,7854`.
- **Quality Gate automatizado e Fail-Closed**:
  - **Gate v1 (`PR-AUC >= 0,50` absoluto)**: **BLOQUEOU** a promoção (`0,4661 < 0,50 → PermissionError`), sem tocar no OOT nem sobrescrever `champion_model.joblib`.
  - **Gate v2 (ADR-002 — formulado *a priori* em Dev)**: `PR-AUC >= 1,90 × prevalência` (`2,01×` observado) **E** ganho `>= +0,05` sobre `baseline_heuristic_inde` (`+0,1033` observado) + `ROC-AUC >= 0,72` + `Recall >= 0,65` + `Brier <= 0,22` + `0` falhas DQ (`10/10` Gold) → **APROVADO** e promovido para **`v2 @champion`**.

### Zero Training-Serving Skew & Live Model Serving REST
- O modelo registrado no Unity Catalog (`PassosMagicosServingModel`, `mlflow.pyfunc`, **`v2 @champion`**) recebe diretamente as **19 colunas brutas** do ciclo `t` (`RAW_INPUT_FEATURES`) e executa internamente a **validação Pydantic (`StudentCycleInput`)** + **`FeatureEngineeringTransformer`**.
- **Endpoint REST ativo (`READY`, `config_version=2`)**: `passos-magicos-risco-t1` validado ao vivo via HTTP 200 (`valid_high_risk = 0,5557`, `valid_watch = 0,2764`, `valid_stable = 0,0489`) e rejeitando entradas inválidas (`inde_t = 14,5`, `tempo_passos > idade - 3`, campo faltante) diretamente no servidor. Evidências em `artifacts/serving_endpoint_evidence.json` e `docs/evidencias/`.

---

## Estrutura do Repositório

```text
passos-magicos-mlops/
├── README.md
├── requirements.txt                           # Dependências fixadas (incl. cloudpickle e psutil)
├── pytest.ini
├── Dockerfile                                 # Container reprodutível para o app Streamlit + src/
├── databricks.yml                             # Databricks Asset Bundle (Lakeflow Job 01->02->03)
├── .github/workflows/ci.yml                   # CI GitHub Actions (compileall, PII guard, pytest)
├── entregaveis_datathon_fase5.txt             # Checklist oficial dos 10 entregáveis + links válidos
├── notebooks/
│   ├── 01_data_quality_and_features.ipynb     # Bronze -> Silver -> Gold + 51/51 DQ + UC comments
│   ├── 02_train_and_evaluate.ipynb            # MLflow, Group Cal., Nested OOF, Backtest, Gate, OOT
│   └── 03_register_and_inference.ipynb        # Registro UC v2 @champion, REST/pyfunc, logs e drift
├── src/
│   ├── config.py                              # Contratos (19 raw cols), Matriz Leakage, QualityGateConfig
│   ├── data.py                                # Bronze reprocessável + Silver causal + sort determinístico
│   ├── features.py                            # FeatureEngineeringTransformer + Gold + alvo PEDE 2025
│   ├── governance.py                          # COMMENTs Unity Catalog em tabelas e colunas Delta
│   ├── quality.py                             # Assertions DQ (anti-falso SUCCESS, monotonicidade) + Gate
│   ├── serving_model.py                       # StudentCycleInput, GroupCalibratedClassifier, PyFunc wrapper
│   ├── train.py                               # Treino, MLflow, Nested OOF, Fail-Closed Gate e OOT
│   ├── predict.py                             # Registro UC, explicabilidade contrafactual, REST + pyfunc
│   └── monitoring.py                          # Telemetria 12 num + 4 cat (zero PII) + Drift PSI/KS/TVD
├── app/
│   └── streamlit_app.py                       # Interface interativa com 100% dos 19 campos explícitos
├── tests/                                     # 45/45 testes passando (incl. Streamlit AppTest e PyFunc)
└── docs/
    ├── architecture.md                        # Arquitetura Medallion, DABs, LGPD Volume e ADRs
    ├── model_card.md                          # Model Card v2, erros (753/753), sensibilidade Casa Mágica
    ├── monitoring_plan.md                     # Telemetria completa, Drift PSI/KS/TVD e Rollback em 2 etapas
    ├── relatorio_e_slides.md                  # Base editorial sincronizada do PDF e dos 12 slides
    ├── relatorio_tecnico_passos_magicos_mlops.pdf
    ├── apresentacao_passos_magicos_mlops.pptx
    ├── roteiro_video_4min45s.md               # Roteiro atualizado para gravação humana (<= 5 min)
    └── evidencias/                            # Exports HTML oficiais das 3 tasks Databricks + painel visual
```

---

## Como Reproduzir Localmente e via Docker

> **Segurança (LGPD):** A planilha Excel original (`BASE DE DADOS PEDE - DATATHON.xlsx`) não é versionada no Git (`.gitignore`) por conter nomes de avaliadores e datas de nascimento. Informe o caminho via `PEDE_XLSX_PATH` (ou posicione o arquivo na pasta pai do repositório).

```bash
# 1. Ambiente virtual e dependências fixadas
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Executar a suíte completa de testes automatizados (45 testes, incl. Streamlit AppTest)
.venv/bin/pytest -v

# 3. Executar pipeline completo localmente (opcional, requer PEDE_XLSX_PATH)
export PEDE_XLSX_PATH="/caminho/para/BASE DE DADOS PEDE - DATATHON.xlsx"
PYTHONPATH=. .venv/bin/python -m src.train

# 4. Iniciar interface Streamlit (funciona em clone limpo via fallback champion_model.joblib)
.venv/bin/streamlit run app/streamlit_app.py

# 5. Ou executar via Docker
docker build -t passos-magicos-mlops .
docker run -p 8501:8501 passos-magicos-mlops
```

---

## Como Executar na Databricks Free Edition (DABs + Lakeflow Job Serverless)

```bash
# Validar, implantar e executar o Lakeflow Job persistente (01 -> 02 -> 03) em Serverless Compute
databricks bundle validate -t prod --profile passos-magicos-free
databricks bundle deploy -t prod --profile passos-magicos-free
databricks bundle run passos_magicos_mlops_pipeline -t prod --profile passos-magicos-free
```

- **Lakeflow Job persistente implantado:** `job_id = 1017086047001310` | Última execução `SUCCESS`: `run_id = 714755576748005` (`01_data_quality_and_features`, `02_train_and_evaluate`, `03_register_and_inference` — exports oficiais em `docs/evidencias/`).
- **Unity Catalog Model:** `workspace.passos_magicos.passos_magicos_risco_t1` (`v2 @champion`, `status = READY`).
- **Model Serving REST:** `passos-magicos-risco-t1` (`config_version = 2`, `READY`, `scale-to-zero`, servindo `v2`).
