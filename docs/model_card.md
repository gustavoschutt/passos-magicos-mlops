# Model Card — `passos_magicos_risco_t1` (`@champion`, v1)

## 1. Identificação do Modelo
- **Nome no Unity Catalog (Databricks):** `workspace.passos_magicos.passos_magicos_risco_t1`
- **Nome no Registry Local (MLflow):** `passos_magicos_risco_t1`
- **Versão / Alias Promovido:** `v1` (`@champion`)
- **MLflow Source Run ID (execução de referência):** `08bbfd1f0b574be4a98a8638d999db58` (`models:/m-d1ad39d5a35c44dbbca15bf33a80b692`)
- **Algoritmo:** `HistGradientBoostingClassifier` regularizado (`max_iter=100`, `max_depth=3`, `learning_rate=0.03`, `min_samples_leaf=30`, `l2_regularization=5.0`) encapsulado em `sklearn.pipeline.Pipeline` + `ColumnTransformer` (imputação por mediana com indicador de ausência + `StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`).
- **Threshold Congelado (Dev/Val OOF):** `0,24` (otimizado sob custo assimétrico `3 × FN + 1 × FP` com restrição `Recall >= 0,65`).
- **Responsáveis:** Wilker Ferreira Cunha, Tainá Julianotti, Gustavo Schilling Schutt (Pós-Tech IA Scientist — FIAP).

---

## 2. Uso Pretendido e Usos Fora de Escopo

### Uso Pretendido
- **Apoio à triagem psicopedagógica preventiva** ao final de um ciclo letivo `t`, estimando a probabilidade de um estudante necessitar de acompanhamento adicional no ciclo `t+1` (`risco_acompanhamento_t1`).
- A saída organiza os perfis em **4 faixas de prioridade** (`Alta Prioridade >= 0,39`, `Acompanhamento Prioritário [0,24; 0,39)`, `Atenção Preventiva [0,14; 0,24)`, `Monitoramento Regular < 0,14`), acompanhadas dos principais sinais observados e de recomendação operacional.

### Usos Estritamente Fora de Escopo (Proibidos)
- **Decisão automatizada isolada** sobre permanência, bolsa de estudos, reprovação ou desligamento de estudantes.
- **Rotulagem definitiva ou diagnóstico psicológico/clínico** de crianças e adolescentes.
- **Inferência causal**: coeficientes ou importâncias de variáveis expressam **associação preditiva histórica**, nunca relação de causa e efeito.
- **Aplicação a universitários (Fase 8 / 12) ou formados (Fase 9 / 13)** sem indicadores `INDE` completos no ciclo `t`.

---

## 3. Definição do Alvo, População e Dados de Origem

- **Alvo prospectivo (`risco_acompanhamento_t1`)**:
  - `1` se `INDE_{t+1} < 6,0` (faixa crítica **Quartzo**) **OU** (`INDE_{t+1} < 7,0` **e** `INDE_{t+1} - INDE_t <= -0,3`, deterioração relevante abaixo do patamar **Ametista**);
  - `0` caso contrário.
  - *Nota metodológica:* os cortes `6,0` e `7,0` refletem os limiares empíricos aplicados nas quatro abas `PEDE2022–2025` da planilha oficial (enquanto a Figura 3 da p. 6 do documento `PEDE 2025` ilustra uma projeção normal padronizada `±1σ = 6,2 / 7,4`).
- **Justificativa da substituição de `Atingiu PV`**: auditado como **100% nulo** em `PEDE2023` (`1.014/1.014`), `PEDE2024` (`1.156/1.156`) e `PEDE2025` (`1.062/1.062`).
- **Particionamento rigoroso (`n = 2.001` transições 100% observáveis, zero `NaN` colapsado)**:
  - **Desenvolvimento / Validação (`dev`)**: `2022→2023` (`n=570`, `24,56%` positivos) + `2023→2024` (`n=678`, `21,98%` positivos) → **`n = 1.248` (`23,16%` positivos)**. Validação cruzada `StratifiedGroupKFold(n_splits=5)` agrupada por `student_uid`.
  - **Teste Final Out-of-Time (`oot_test`)**: `2024→2025` → **`n = 753` (`28,95%` positivos)**, mantido **intocado** até o congelamento do algoritmo, hiperparâmetros e threshold.
- **Assinatura de Entrada (`infer_signature`)**: 34 features estritamente do ciclo `t` (31 numéricas `double` + 3 categóricas `string`; 6 campos opcionais aceitam nulos: `ipp_t`, `mat_t`, `por_t`, `ing_t`, `num_av_t` e `media_notas_t`, em paridade 1:1 com o contrato Pydantic; zero PII e zero variáveis de `t+1`).
- **Cobertura Casa Mágica (`eh_casa_magica_t`)**: inclui os `13` estudantes da turma `7E` em `PEDE2023` (registrados na coluna `Turma`), `25` em `PEDE2024` (`Fase == '7E'`) e `30` em `PEDE2025` (`Fase 11`).

---

## 4. Desempenho Global, Calibração e Quality Gate

| Conjunto de Avaliação | `n` | Prevalência | `PR-AUC` | Lift (`PR-AUC / p`) | `ROC-AUC` | `Recall` | `Precision` | `F1` | `Brier` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dev/Val Grouped CV (OOF)** | 1.248 | 23,16% | **0,4606** | **1,99×** | **0,7500** | **0,7509** | 0,3709 | 0,4966 | **0,1535** |
| **Estabilidade Interanual (`22→23` em `23→24`)** | 678 | 21,98% | 0,3793 | 1,73× | 0,7262 | 0,6779 | 0,3507 | 0,4622 | 0,1550 |
| **Teste Final OOT (`2024→2025`, intocado)** | 753 | 28,95% | **0,5635** | **1,95×** | **0,7862** | **0,7706** | **0,5045** | **0,6098** | **0,1718** |
| *Referência: `baseline_heuristic_inde` (Dev CV)* | 1.248 | 23,16% | 0,3628 | 1,57× | 0,6890 | 0,8478 | 0,3280 | 0,4730 | 0,1672 |
| *Referência: `baseline_dummy` (Dev CV)* | 1.248 | 23,16% | 0,2308 | 1,00× | 0,4982 | 1,0000 | 0,2316 | 0,3761 | 0,1779 |

### Auditoria do Quality Gate (v1 vs. v2 — ADR-002)
- **Gate v1 (corte absoluto `PR-AUC >= 0,50`)**: **REPROVADO / BLOQUEADO** (`0,4606 < 0,50`), acionando `PermissionError` em código — prova operacional de que o gate não promove modelos fora dos critérios.
- **Gate v2 (ADR-002 — invariante à prevalência)**: **APROVADO** em 7/7 critérios (`lift = 1,99× >= 1,90×`, ganho sobre baseline heurístico `+0,0978 >= +0,05`, `ROC-AUC = 0,7500 >= 0,72`, `Recall = 0,7509 >= 0,65`, `Brier = 0,1535 <= 0,22`, `9/9` checks Gold executados com `0` falhas).

---

## 5. Explicabilidade (Associação Preditiva — Não Causalidade)

Principais variáveis por queda média de `PR-AUC` na *Permutation Importance* (`n_repeats=15` no conjunto OOT):
1. `inde_t` (`0,0679 ± 0,0168`) — principal indicador composto de partida no ciclo `t`.
2. `fase_ord_t` (`0,0313 ± 0,0039`) — estágio escolar harmonizado (séries iniciais vs. avançadas apresentam dinâmicas distintas de variação).
3. `defasagem_t` (`0,0265 ± 0,0087`) — distância entre fase efetiva e fase ideal pela idade.
4. `ieg_t` (`0,0142 ± 0,0061`) — engajamento em tarefas e atividades.
5. `ipv_t` (`0,0138 ± 0,0202`) — indicador de ponto de virada / orientação de estudos.
6. `idade_t` (`0,0098 ± 0,0054`) e `academic_composite_t` (`0,0073 ± 0,0039`).

> **Ressalva científica:** A importância por permutação indica apenas quanto o modelo depende de cada variável para ordenar probabilidades; **não** prova que alterar isoladamente uma variável causará redução do risco.

---

## 6. Análise de Erros por Segmento (Teste OOT `2024→2025`, `n=753`)

### Por Faixa de Fase Harmonizada (`fase_grupo_t`)
| Segmento | `n` | Positivos | Prevalência | `PR-AUC` | `ROC-AUC` | `Recall` | `Precision` | `FP` | `FN` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Alfa_a_F4` | 661 | 210 | 31,77% | 0,5877 | 0,7823 | **0,7905** | 0,5321 | 146 | 44 |
| `F5_a_F7` | 62 | 7 | 11,29% | 0,1705 | 0,6545 | 0,2857 | 0,1000 | 18 | 5 |
| `F8_ou_Superior` | 30 | 1 | 3,33% | 0,3333 | 0,9310 | 0,0000 | 0,0000 | 1 | 1 |

### Por Tipo de Instituição (`tipo_instituicao_t`)
| Segmento | `n` | Positivos | Prevalência | `PR-AUC` | `ROC-AUC` | `Recall` | `Precision` | `FP` | `FN` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Publica` | 651 | 213 | 32,72% | 0,5736 | 0,7577 | **0,7746** | 0,5140 | 156 | 48 |
| `Privada_Bolsa_Parceria` | 85 | 3 | 3,53% | 0,4431 | 0,8699 | 0,3333 | 0,2000 | 4 | 2 |
| `Privada_Outros` | 16 | 2 | 12,50% | 0,3667 | 0,8214 | 1,0000 | 0,3333 | 4 | 0 |

### Por Tempo na Associação (`tempo_passos_grupo`)
| Segmento | `n` | Positivos | Prevalência | `PR-AUC` | `ROC-AUC` | `Recall` | `Precision` | `FP` | `FN` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0_a_1_ano` | 418 | 131 | 31,34% | 0,5606 | 0,7686 | **0,7176** | 0,5165 | 88 | 37 |
| `2_a_3_anos` | 335 | 87 | 25,97% | 0,5762 | 0,8141 | **0,8506** | 0,4901 | 77 | 13 |

### Diagnóstico de Limitações e Vieses Conhecidos
1. **Baixa volumetria de positivos em fases avançadas (`F5_a_F7`: 7 positivos; `F8_ou_Superior`: 1 positivo) e bolsistas (`Privada_Bolsa_Parceria`: 3 positivos)**: o `ROC-AUC` permanece elevado (`0,87–0,93`), mas o threshold global `0,24` gera `Recall` menor nesses subgrupos de baixíssima prevalência. Recomenda-se revisão pedagógica complementar obrigatória para esses grupos.
2. **Mudança metodológica na Fase 11 (Casa Mágica, `n=30` em 2025)**: usa pesos específicos de `INDE` (`0,5·IDA`, `ITP` e `OE` nas colunas `IPP`/`IPV`). Na próxima safra (`2025→2026`), recomenda-se monitorar separadamente o segmento `eh_casa_magica_t == 1`.
3. **Evasão não observada**: o modelo foi treinado apenas em estudantes que permaneceram de `t` para `t+1` com `INDE` válido (~65%–75% da coorte anual); não substitui acompanhamento específico de evasão escolar.
4. **Fatores externos não observados**: eventos familiares, socioeconômicos ou de saúde ocorridos durante o ano `t+1` não constam nos indicadores do fim do ano `t` e impõem um teto natural à previsibilidade.
