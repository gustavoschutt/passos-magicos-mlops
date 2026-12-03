# Passos Mágicos MLOps — Datathon Fase 5 (Databricks + MLflow + Unity Catalog)

Pipeline completo e reprodutível de **Machine Learning em Produção (MLOps)** desenvolvido para o **Datathon da Fase 5 — Pós-Tech IA Scientist (FIAP)**, utilizando a base longitudinal **PEDE (2022–2025)** da **Associação Passos Mágicos** na plataforma **Databricks Free Edition** (`Serverless Compute` + `Unity Catalog`).

> **Uso Responsável:** As previsões produzidas por este modelo são **sinais probabilísticos de apoio à triagem psicopedagógica**, nunca rótulos definitivos sobre um estudante nem substitutos da avaliação humana.

---

## Integrantes do Grupo
- **Wilker Ferreira Cunha** — `wilker.ferreiracunha@gmail.com`
- **Tainá Julianotti** — `tainajulianotti@hotmail.com`
- **Gustavo Schilling Schutt** — `gustaschutt@hotmail.com`

---

## Visão Geral do Problema e Alvo Prospectivo (`t → t+1`)

1. **Auditoria do alvo original (`Atingiu PV`)**: na planilha real `BASE DE DADOS PEDE - DATATHON.xlsx`, `Atingiu PV` está **100% nulo em 2023 (1.014/1.014), 2024 (1.156/1.156) e 2025 (1.062/1.062)** — só existindo em 2022 (onde coincide com `IPV >= 8,375`).
2. **Alvo oficial adotado (`risco_acompanhamento_t1`)**: classificação binária prospectiva longitudinal (`t → t+1`), 100% observável em `2022→2023`, `2023→2024` e `2024→2025`:
   - **`1` (priorizar triagem em `t+1`)** se `INDE_{t+1} < 6,0` (faixa crítica **Quartzo**) **OU** (`INDE_{t+1} < 7,0` **e** `INDE_{t+1} - INDE_t <= -0,3`, queda relevante para abaixo de **Ametista**);
   - **`0`** caso contrário.
   - Transições com `INDE_t` ou `INDE_{t+1}` ausentes são auditadas e excluídas (jamais colapsadas em `0` ou `1`).
3. **Achados críticos tratados na camada Silver**:
   - **Quebra da chave `RA` em `PEDE2025`**: os `RA`s foram renumerados sequencialmente (`RA-1..RA-1062`), inviabilizando `join` direto por `RA` com 2024. A reconstrução determinística via `(dob_hash, genero, round(INDE_24, 6))` vincula **753/753** estudantes únicos (100%) de 2024→2025 após deduplicar 1 registro duplicado exato (`RA-325`/`RA-536`).
   - **Bug de serialização de `Idade` em `PEDE2023`**: 399 registros salvos como `1900-01-XX` recuperados deterministicamente (`dia = idade`).
   - **Tokens inválidos e arredondamentos**: 38 `'INCLUIR'` (`Fase 9` / Formados 2024) → `NaN`; 26 `IPV=10,01` (2023) e 122 `IAA=10,002` (2024) normalizados em `[0, 10]`.
   - **Reestruturação de Fases 2025 e Casa Mágica (Fase 11)**: harmonização ordinal para a escala 2025 (`0=Alfa .. 11=Casa Mágica .. 13=Formados`) e documentação da fórmula específica de `INDE` na Fase 11 (`0,5·IDA + 0,1·IEG + 0,1·IAA + 0,1·IPS + 0,1·ITP + 0,1·OE`, erro `0,0000`).

---

## Principais Resultados Verificados

### Pipeline de Dados e Qualidade (40/40 checks aprovados)
| Camada | Tabela Unity Catalog (Databricks) | Registros | Checks Aprovados |
|---|---|---:|---:|
| **Bronze** | `workspace.passos_magicos.bronze_pede_raw` | 4.092 | 12 / 12 |
| **Silver** | `workspace.passos_magicos.silver_pede_unified` | 4.091 | 19 / 19 |
| **Gold** | `workspace.passos_magicos.gold_student_transitions` | 2.001 (`1.248` Dev + `753` OOT) | 9 / 9 |

### Modelagem, Quality Gate (ADR-002) e Teste Out-of-Time Intocado (`2024→2025`)
- **Validação**: `StratifiedGroupKFold(n_splits=5)` agrupado por `student_uid` em Dev (`2022→2023` + `2023→2024`, prevalência `23,16%`). O conjunto **Out-of-Time (`2024→2025`, `n=753`, prevalência `28,95%`)** permaneceu **intocado** até o congelamento do algoritmo e do threshold (`0,24`, otimizado por custo `3×FN + 1×FP` com piso `Recall >= 0,65`).

| Modelo | Papel | Dev CV `PR-AUC` | Dev CV `ROC-AUC` | Dev CV `Recall` | Dev CV `Brier` |
|---|---|---:|---:|---:|---:|
| `baseline_dummy` | Baseline (prior) | 0,2308 | 0,4982 | 1,0000 | 0,1779 |
| `baseline_heuristic_inde` | Baseline (regra `-INDE_t`) | 0,3628 | 0,6890 | 0,8478 | 0,1672 |
| `candidate_logreg_l2` | Candidato | 0,4404 | 0,7370 | 0,6644 | 0,1565 |
| `candidate_rf_calibrated` | Candidato | 0,4208 | 0,7398 | 0,7682 | 0,1567 |
| `candidate_et_calibrated` | Candidato | 0,4071 | 0,7339 | 0,6747 | 0,1583 |
| `candidate_gb_reg` | Candidato | 0,4595 | 0,7536 | 0,6955 | 0,1527 |
| **`candidate_hgb_reg`** | **Campeão (`@champion`)** | **0,4606** | **0,7500** | **0,7509** | **0,1535** |

- **Avaliação Final Out-of-Time (`2024→2025`, `n=753`)**: `PR-AUC = 0,5635` (`1,95×` lift), `ROC-AUC = 0,7862`, `Recall = 0,7706`, `Precision = 0,5045`, `F1 = 0,6098`, `Brier = 0,1718`.
- **Quality Gate automatizado**:
  - **Gate v1 (`PR-AUC >= 0,50` absoluto)**: **BLOQUEOU** a promoção (`0,4606 < 0,50`), comprovando na prática que o gate impede promoções fora do critério.
  - **Gate v2 (ADR-002 — invariante à prevalência)**: `PR-AUC >= 1,90 × prevalência` (`1,99×` observado) **E** ganho `>= +0,05` sobre `baseline_heuristic_inde` (`+0,0978` observado) + `ROC-AUC >= 0,72` + `Recall >= 0,65` + `Brier <= 0,22` + `0` falhas DQ → **APROVADO** e promovido para `@champion` (`v1`).

---

## Estrutura do Repositório

```text
passos-magicos-mlops/
├── README.md
├── requirements.txt
├── pytest.ini
├── .gitignore
├── entregaveis_datathon_fase5.txt          # Template final dos 10 entregáveis
├── notebooks/
│   ├── 01_data_quality_and_features.ipynb  # Bronze -> Silver -> Gold + DQ (outputs salvos)
│   ├── 02_train_and_evaluate.ipynb         # MLflow, CV, calibração, erros, Quality Gate
│   └── 03_register_and_inference.ipynb     # Registro @champion, inferência válida/inválida, drift
├── src/
│   ├── config.py                           # Constantes, Matriz de Data Leakage e QualityGateConfig
│   ├── data.py                             # Ingestão Bronze + limpeza/linkage Silver (Delta/Parquet)
│   ├── features.py                         # Engenharia de features Gold + paridade treino/serving
│   ├── quality.py                          # Assertions DQ (anti-falso SUCCESS) + Quality Gate
│   ├── train.py                            # Treino, MLflow, calibração, explicabilidade e OOT
│   ├── predict.py                          # Registro UC/MLflow, Pydantic v2, pyfunc + REST client
│   └── monitoring.py                       # Logs sem PII (Delta/JSONL) + Drift PSI e teste KS
├── app/
│   └── streamlit_app.py                    # Interface leve (Triagem, Validação, Monitoramento)
├── tests/
│   ├── test_data_quality.py                # Testes de limpeza, alvo, leakage e consistência
│   ├── test_quality_gate.py                # Testes de aprovação/bloqueio Gate v1 e v2
│   ├── test_input_validation.py            # Testes Pydantic (entradas válidas, inválidas e PII)
│   └── test_monitoring_and_predict.py      # Testes de PSI/KS, logs sem PII e bloqueio de registro
└── docs/
    ├── architecture.md                     # Arquitetura completa, Lakehouse e ADRs
    ├── model_card.md                       # Model Card, erros por segmento e uso responsável
    ├── monitoring_plan.md                  # Plano de monitoramento, drift e rollback
    ├── relatorio_e_slides.md               # Base estrutural do Relatório Técnico e Deck (12 slides)
    ├── relatorio_tecnico_passos_magicos_mlops.pdf  # Relatório Técnico Executivo (PDF)
    ├── apresentacao_passos_magicos_mlops.pptx      # Apresentação Executiva (12 slides)
    ├── apresentacao_passos_magicos_mlops.mp3       # Narração completa da apresentação (04:21)
    └── roteiro_video_4min45s.md            # Roteiro cronometrado do vídeo demonstrativo (<= 5 min)
```

---

## Como Reproduzir Localmente

> **Segurança:** O arquivo Excel original (`BASE DE DADOS PEDE - DATATHON.xlsx`) não é versionado no Git (`.gitignore`) para evitar exposição de nomes de avaliadores ou datas de nascimento. Informe o caminho via variável de ambiente `PEDE_XLSX_PATH` (ou posicione o arquivo na pasta pai do repositório).

```bash
# 1. Criar ambiente virtual isolado e instalar dependências fixadas
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Definir caminho da planilha PEDE (opcional se estiver em ../BASE DE DADOS PEDE - DATATHON.xlsx)
export PEDE_XLSX_PATH="/caminho/para/BASE DE DADOS PEDE - DATATHON.xlsx"

# 3. Executar a suíte completa de testes unitários (37 testes — pytest.ini configura pythonpath)
.venv/bin/pytest -v

# 4. Executar o pipeline completo via notebooks (gera Bronze/Silver/Gold, MLflow, @champion e Drift)
PYTHONPATH=. .venv/bin/python -m nbconvert --to notebook --execute --inplace notebooks/01_data_quality_and_features.ipynb
PYTHONPATH=. .venv/bin/python -m nbconvert --to notebook --execute --inplace notebooks/02_train_and_evaluate.ipynb
PYTHONPATH=. .venv/bin/python -m nbconvert --to notebook --execute --inplace notebooks/03_register_and_inference.ipynb

# 5. Iniciar a interface leve de consumo (Streamlit — funciona também em clone limpo via fallback champion_model.joblib)
.venv/bin/streamlit run app/streamlit_app.py
```

---

## Como Executar na Databricks Free Edition (Serverless + Unity Catalog)

1. **Importar repositório**: no workspace Databricks (`https://dbc-909da1bb-20a4.cloud.databricks.com/`), importe este repositório via **Workspace → Git Folders** (ou faça upload dos diretórios `src/` e `notebooks/`).
2. **Carregar a planilha original**: envie `BASE DE DADOS PEDE - DATATHON.xlsx` para um **Unity Catalog Volume** (ex.: `/Volumes/workspace/passos_magicos/raw_files/BASE DE DADOS PEDE - DATATHON.xlsx`) ou Workspace Files e defina `os.environ["PEDE_XLSX_PATH"] = "<caminho>"` na célula inicial do Notebook 01.
3. **Instalar dependências no Serverless Compute** (se alguma biblioteca não estiver pré-instalada no runtime):
   ```python
   %pip install openpyxl pydantic scikit-learn scipy mlflow
   ```
4. **Executar em ordem**:
   - `notebooks/01_data_quality_and_features.ipynb` → cria schema `workspace.passos_magicos` e tabelas Delta `bronze_pede_raw`, `silver_pede_unified` e `gold_student_transitions`.
   - `notebooks/02_train_and_evaluate.ipynb` → registra os 8 runs no MLflow Experiment `/Shared/passos-magicos-risco-acompanhamento-t1` com assinatura, `input_example` e gráficos.
   - `notebooks/03_register_and_inference.ipynb` → usa `mlflow.set_registry_uri("databricks-uc")`, registra `workspace.passos_magicos.passos_magicos_risco_t1` com alias `@champion`, executa inferências válidas/inválidas, grava logs Delta em `workspace.passos_magicos.monitoring_inference_logs` e gera relatório de drift PSI/KS.
5. **Model Serving REST (validado ao vivo na Databricks Free Edition)**:
   - O endpoint **`passos-magicos-risco-t1`** está ativo (`READY`, `scale-to-zero`) servindo `workspace.passos_magicos.passos_magicos_risco_t1` `v1` (`@champion`), com evidência real de chamadas HTTP 200 (zero PII, zero tokens) versionada em `artifacts/serving_endpoint_evidence.json`.
   - Para consumir via REST, defina `DATABRICKS_HOST`, `DATABRICKS_TOKEN` (via Databricks Secrets / variável de ambiente — nunca no código!) e `DATABRICKS_SERVING_ENDPOINT` ao executar o `Notebook 03` ou o `app/streamlit_app.py`. Em contas/ambientes sem endpoint provisionado, o projeto opera integralmente via alternativa reprodutível `mlflow.pyfunc` (`models:/...@champion`) + fallback local `champion_model.joblib` + Streamlit.

---

## Segurança, Privacidade e Conformidade
- **Zero segredos no repositório**: nenhuma chave, token, senha ou credencial hardcoded.
- **Zero PII persistido**: `Nome`, `Data de Nasc`, `RA` bruto e `Avaliador1..6` são excluídos das tabelas Silver/Gold, do modelo e dos logs de inferência; o contrato Pydantic (`extra="forbid"`) bloqueia ativamente payloads contendo campos extras como `nome` ou `ra`.
- **Zero falso `SUCCESS`**: o framework `QualityReport` levanta exceção caso `0` checks sejam executados ou qualquer validação falhe.
