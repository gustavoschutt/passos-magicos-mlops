# Model Card — `passos_magicos_risco_t1` (`@champion`, v2)

## 1. Identificação do Modelo
- **Nome no Unity Catalog (Databricks):** `workspace.passos_magicos.passos_magicos_risco_t1`
- **Nome no Registry Local (MLflow):** `passos_magicos_risco_t1`
- **Versão / Alias Promovido:** `v2` (`@champion`)
- **MLflow Source Run ID (Databricks Unity Catalog):** `37ab747b5d774d8b92f88867b55dcdd6` (`Experiment ID: 3331542350448114`)
- **Lakeflow Job Run ID (Serverless):** `job_id = 1017086047001310` | `run_id = 714755576748005` (`SUCCESS`)
- **Algoritmo:** `GradientBoostingClassifier` regularizado (`n_estimators=100`, `max_depth=3`, `learning_rate=0.03`, `subsample=0.8`, `min_samples_leaf=25`) encapsulado em `sklearn.pipeline.Pipeline` com `FeatureEngineeringTransformer` + `ColumnTransformer` (imputação por mediana com indicador de ausência + `StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`) e servido via `PassosMagicosServingModel` (`mlflow.pyfunc.PythonModel`) com validação Pydantic v2 embutida.
- **Threshold Congelado (Dev/Val OOF):** `0,21` (otimizado sob custo assimétrico `3 × FN + 1 × FP` com restrição `Recall >= 0,65`; média nos folds aninhados: `0,2040 ± 0,0049`).
- **Responsáveis:** Wilker Ferreira Cunha, Tainá Julianotti, Gustavo Schilling Schutt (Pós-Tech IA Scientist — FIAP).

---

## 2. Uso Pretendido e Usos Fora de Escopo

### Uso Pretendido
- **Apoio à triagem psicopedagógica preventiva** ao final de um ciclo letivo `t`, estimando a probabilidade de um estudante necessitar de acompanhamento adicional no ciclo `t+1` (`risco_acompanhamento_t1`).
- A saída organiza os perfis em **4 faixas de prioridade** (`Alta Prioridade >= 0,36`, `Acompanhamento Prioritário [0,21; 0,36)`, `Atenção Preventiva [0,11; 0,21)`, `Monitoramento Regular < 0,11`), acompanhadas da **atribuição local contrafactual do modelo (`delta_pp`)** e de orientação operacional.

### Usos Estritamente Fora de Escopo (Proibidos)
- **Decisão automatizada isolada** sobre permanência, bolsa de estudos, reprovação ou desligamento de estudantes.
- **Rotulagem definitiva ou diagnóstico psicológico/clínico** de crianças e adolescentes.
- **Inferência causal**: importâncias globais e atribuições locais expressam **associação preditiva histórica**, nunca relação de causa e efeito.
- **Aplicação a universitários (Fase 8 / 12) ou formados (Fase 9 / 13)** sem indicadores `INDE` completos no ciclo `t`.

---

## 3. Definição do Alvo, População e Contrato de Entrada

- **Alvo prospectivo (`risco_acompanhamento_t1`) — alinhado às fronteiras oficiais PEDE 2025**:
  - `1` se `INDE_{t+1} <= 6,0` (faixa crítica **Quartzo**) **OU** (`INDE_{t+1} <= 7,0` [faixa **Ágata**] **e** `INDE_{t+1} - INDE_t <= -0,3`);
  - `0` caso contrário.
- **Justificativa da substituição de `Atingiu PV`**: auditado como **100% nulo** em `PEDE2023` (`1.014/1.014`), `PEDE2024` (`1.156/1.156`) e `PEDE2025` (`1.062/1.062`).
- **Particionamento rigoroso (`n = 2.001` transições 100% observáveis, zero `NaN` colapsado)**:
  - **Desenvolvimento / Validação (`dev`)**: `2022→2023` (`n=570`, `24,56%` positivos) + `2023→2024` (`n=678`, `21,98%` positivos) → **`n = 1.248` (`23,16%` positivos)**. Validação cruzada `StratifiedGroupKFold(n_splits=5)` agrupada por `student_uid` + avaliação de threshold OOF aninhada + backtest temporal estrito (`2022→2023` → `2023→2024`).
  - **Teste Final Out-of-Time (`oot_test`)**: `2024→2025` → **`n = 753` (`29,22%` positivos)**, mantido **intocado** até aprovação fail-closed no Quality Gate.
- **Assinatura de Entrada (`infer_signature` — Zero Skew)**: **19 colunas brutas** estritamente do ciclo `t` (`16` numéricas `double` + `3` categóricas `string`: `genero_t`, `tipo_instituicao_t`, `pedra_anterior_t`; `6` campos opcionais anuláveis: `ipp_t`, `mat_t`, `por_t`, `ing_t`, `num_av_t`, `pedra_anterior_t`). As `16` features derivadas (totalizando `34` colunas internas após remoção de duplicatas colineares e da feature morta `eh_casa_magica_t`) são calculadas internamente pelo `FeatureEngineeringTransformer` embutido no modelo servido.

---

## 4. Desempenho Global, Calibração e Quality Gate

| Conjunto de Avaliação | `n` | Prevalência | `PR-AUC` | Lift (`PR-AUC / p`) | `ROC-AUC` | `Recall` | `Precision` | `F1` | `Brier` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dev/Val Grouped CV (OOF — Threshold Aninhado)** | 1.248 | 23,16% | **0,4661** | **2,01×** | **0,7573** | **0,7924** | 0,3664 | 0,5011 | **0,1519** |
| **Backtest Temporal Estrito (`22→23` em `23→24`)** | 678 | 21,98% | **0,4035** | **1,84×** | **0,7436** | **0,7450** | 0,3700 | 0,4944 | **0,1521** |
| **Teste Final OOT (`2024→2025`, intocado)** | 753 | 29,22% | **0,5679** | **1,94×** | **0,7911** | **0,7818** | **0,4986** | **0,6088** | **0,1734** |
| *Referência: `baseline_heuristic_inde` (Dev CV)* | 1.248 | 23,16% | 0,3628 | 1,57× | 0,6890 | 0,7509 | 0,3328 | 0,4612 | 0,1672 |
| *Referência: `baseline_dummy` (Dev CV)* | 1.248 | 23,16% | 0,2308 | 1,00× | 0,4982 | 1,0000 | 0,2316 | 0,3761 | 0,1779 |

### Auditoria do Quality Gate (v1 vs. v2 — ADR-002 Fail-Closed)
- **Gate v1 (corte absoluto `PR-AUC >= 0,50`)**: **REPROVADO / BLOQUEADO** (`0,4661 < 0,50`), acionando bloqueio fail-closed e `PermissionError` no registro.
- **Gate v2 (ADR-002 — formulado *a priori* em Dev)**: **APROVADO** em 7/7 critérios (`lift = 2,01× >= 1,90×`, ganho sobre baseline heurístico `+0,1033 >= +0,05`, `ROC-AUC = 0,7573 >= 0,72`, `Recall Nested OOF = 0,7924 >= 0,65`, `Brier = 0,1519 <= 0,22`, `10/10` checks Gold com `0` falhas).

### Análise de Sensibilidade OOT — Casa Mágica (Fase 11 em `t+1`)
Como a Fase 11 (Casa Mágica) em `PEDE2025` adotou fórmula específica de `INDE` (`0,5·IDA`, sem `IAN`), auditamos o impacto isolado desses `30` estudantes no OOT:

| Recorte OOT (`2024→2025`) | `n` | Positivos | Prevalência | `PR-AUC` | `ROC-AUC` | `Recall` | `Precision` | `F1` | `Brier` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **OOT Completo** | 753 | 220 | 29,22% | 0,5679 | 0,7911 | 0,7818 | 0,4986 | 0,6088 | 0,1734 |
| **OOT excluindo Casa Mágica `t+1`** | 723 | 219 | 30,29% | **0,5712** | **0,7853** | **0,7854** | **0,5029** | **0,6132** | 0,1788 |
| **Somente Casa Mágica `t+1`** | 30 | 1 | 3,33% | 0,0588 | 0,4483 | 0,0000 | 0,0000 | 0,0000 | 0,0438 |

> A estabilidade quase idêntica entre o OOT completo (`PR-AUC = 0,5679`) e o recorte sem Casa Mágica (`PR-AUC = 0,5712`) confirma que o desempenho global não é inflado pela mudança de fórmula na Fase 11, ao mesmo tempo que evidencia a necessidade de monitoramento separado da Fase 11 na safra `2025→2026`.

---

## 5. Explicabilidade Global e Local (Associação Preditiva — Não Causalidade)

### Importância Global (Permutation Importance sobre as 19 Features Brutas — OOT `n_repeats=15`)
Como `FeatureEngineeringTransformer` roda dentro do pipeline, permutar cada feature bruta recalcula automaticamente todas as derivadas (sem diluição por colinearidade):
1. `inde_t` (`0,0552 ± 0,0146`) — principal indicador composto de partida no ciclo `t`.
2. `ipv_t` (`0,0497 ± 0,0125`) — indicador de ponto de virada / orientação de estudos.
3. `defasagem_t` (`0,0379 ± 0,0080`) — distância entre fase efetiva e fase ideal pela idade.
4. `fase_ord_t` (`0,0231 ± 0,0032`) — estágio escolar harmonizado na escala 2025.
5. `idade_t` (`0,0092 ± 0,0076`) e `por_t` (`0,0077 ± 0,0026`).
6. `pedra_anterior_t` (`0,0069 ± 0,0119`) — histórico longitudinal `t-1 → t` incorporado nesta versão.
7. `ipp_t` (`0,0062 ± 0,0040`), `ips_t` (`0,0056 ± 0,0038`) e `ieg_t` (`0,0031 ± 0,0079`).

### Explicabilidade Local (Por Estudante)
Na inferência (`src/predict.py::explain_individual_signals`), cada perfil recebe atribuição contrafactual fiel ao modelo (`delta_probability = P(x) - P(x_{j ← mediana/moda_dev})`), classificando cada variável como `aumenta_risco` (`Δ > +0,5 p.p.`), `reduz_risco` (`Δ < -0,5 p.p.`) ou `efeito_neutro` — com consistência matemática garantida com o `predict_proba` real do modelo.

---

## 6. Análise de Erros por Segmento (Teste OOT `2024→2025`, 100% de cobertura: `n = 753`)

### Por Faixa de Fase Harmonizada (`fase_grupo_t` — Total: `753/753`)
| Segmento | `n` | Positivos | Prevalência | `PR-AUC` | `ROC-AUC` | `Recall` | `Precision` | `FP` | `FN` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Alfa_a_F4` | 661 | 212 | 32,07% | 0,5949 | 0,7877 | **0,7972** | 0,5184 | 157 | 43 |
| `F5_a_F7` | 62 | 7 | 11,29% | 0,1679 | **0,6416** | 0,4286 | 0,1579 | 16 | 4 |
| `F8_ou_Superior` | 30 | 1 | 3,33% | 0,3333 | 0,9310 | 0,0000 | 0,0000 | 0 | 1 |
| **Total** | **753** | **220** | **29,22%** | **0,5679** | **0,7911** | **0,7818** | **0,4986** | **173** | **48** |

### Por Tipo de Instituição (`tipo_instituicao_t` — Total: `753/753`)
| Segmento | `n` | Positivos | Prevalência | `PR-AUC` | `ROC-AUC` | `Recall` | `Precision` | `FP` | `FN` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Publica` | 651 | 215 | 33,03% | 0,5745 | 0,7625 | **0,7814** | 0,5091 | 162 | 47 |
| `Privada_Bolsa_Parceria` | 85 | 3 | 3,53% | 0,4757 | 0,8659 | **0,6667** | 0,3333 | 4 | 1 |
| `Privada_Outros` | 16 | 2 | 12,50% | 0,8333 | 0,9643 | **1,0000** | 0,2500 | 6 | 0 |
| `Concluiu_EM_Univ` | 1 | 0 | 0,00% | — | — | 0,0000 | 0,0000 | 1 | 0 |
| **Total** | **753** | **220** | **29,22%** | **0,5679** | **0,7911** | **0,7818** | **0,4986** | **173** | **48** |

### Por Tempo na Associação (`tempo_passos_grupo` — após reconciliação causal `cummin`, Total: `753/753`)
| Segmento | `n` | Positivos | Prevalência | `PR-AUC` | `ROC-AUC` | `Recall` | `Precision` | `FP` | `FN` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0_a_1_ano` | 418 | 133 | 31,82% | 0,5551 | 0,7732 | **0,7293** | 0,5105 | 93 | 36 |
| `2_a_3_anos` | 212 | 69 | 32,55% | 0,6437 | 0,8020 | **0,8261** | 0,5700 | 43 | 12 |
| `4_ou_mais_anos` | 123 | 18 | 14,63% | 0,6253 | **0,9101** | **1,0000** | 0,3273 | 37 | 0 |
| **Total** | **753** | **220** | **29,22%** | **0,5679** | **0,7911** | **0,7818** | **0,4986** | **173** | **48** |

### Diagnóstico Honesto de Limitações e Vieses Conhecidos
1. **Subgrupos de baixa volumetria (`F5_a_F7`: 7 positivos com `ROC-AUC = 0,6416` e `Recall = 42,9%`; `F8_ou_Superior`: 1 positivo com `ROC-AUC = 0,9310`; `Privada_Bolsa_Parceria`: 3 positivos com `ROC-AUC = 0,8659`)**: em `F5_a_F7`, a discriminação é moderada (`0,6416`), exigindo revisão pedagógica complementar obrigatória para estudantes de fases intermediárias/avançadas.
2. **Mudança metodológica na Fase 11 (Casa Mágica, `n=30` em 2025)**: apenas `1` positivo (`3,33%`) sob a nova fórmula sem `IAN`; requer acompanhamento dedicado quando existir a primeira transição completa `2025→2026`.
3. **Evasão não observada e veteranos sem `INDE 24`**: o modelo é treinado apenas em transições com `INDE_t` e `INDE_{t+1}` observados (~65%–75% da coorte anual; além de `13` veteranos 2025 com `INDE 24` nulo não vinculáveis); não substitui acompanhamento específico de evasão escolar.
4. **Fatores externos não observados**: eventos familiares, socioeconômicos ou de saúde ocorridos durante `t+1` impõem teto natural à previsibilidade.
