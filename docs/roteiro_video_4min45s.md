# Roteiro Cronometrado do Vídeo Demonstrativo (Alvo: 4min45s — Limite Máximo: 5min00s)

> **Regras Obrigatórias do Edital (Entregável 10, p. 9) e Feedbacks Fases 1–4:**
> - **Duração máxima absoluta:** **5min00s** (alvo seguro: **4min35s–4min45s**).
> - **Apresentação HUMANA obrigatória:** ao menos **um integrante do grupo** deve narrar (preferencialmente com webcam Picture-in-Picture ligada) — **não utilizar voz sintetizada/TTS nem gravar apenas slides estáticos**.
> - **Demonstração AO VIVO na Databricks + UI:** mostrar telas reais do pipeline (Lakeflow Job / notebooks), experimentos MLflow, modelo `v2 @champion` no Unity Catalog, Model Serving REST `passos-magicos-risco-t1` e app Streamlit (`localhost:8501`).
> - **Segurança:** nunca exibir tokens (`DATABRICKS_TOKEN`), senhas ou dados identificáveis de estudantes.

---

## Pré-checklist Antes de Apertar REC (5 abas já abertas e prontas)
1. **Aba 1:** Repositório GitHub (`passos-magicos-mlops`) mostrando `databricks.yml`, `Dockerfile`, `.github/workflows/ci.yml` + terminal com `pytest -v` (`45 passed`).
2. **Aba 2:** Databricks Free Edition → **Catalog Explorer** (`workspace.passos_magicos`: 4 tabelas Delta com `COMMENT`s + modelo `passos_magicos_risco_t1` `v2 @champion`) e **Workflows → Jobs** (`job_id=1017086047001310`, `run_id=714755576748005` `SUCCESS`).
3. **Aba 3:** Databricks → **Experiments (MLflow)** (`3331542350448114`) mostrando os 8 runs comparados + `champion_candidate_gb_reg` (`37ab747b5d774d8b92f88867b55dcdd6`, gráficos e assinatura 19 colunas).
4. **Aba 4:** Databricks → **Serving Endpoints** (`passos-magicos-risco-t1`, `v2`, `READY`, teste rápido na aba *Query* ou evidência `artifacts/serving_endpoint_evidence.json`).
5. **Aba 5:** Interface **Streamlit** (`streamlit run app/streamlit_app.py`) aberta em `localhost:8501` nas 3 abas (*Triagem Individual*, *Validação de Contrato* e *Monitoramento*).

---

## Roteiro Minuto a Minuto (Divisão Sugerida Entre os 3 Integrantes)

### [00:00 – 00:35] Bloco 1 — Abertura, Problema e Achados Reais da Base *(35s — Wilker)*
- **Tela:** Slide 1 (Capa) → Slide 2/3 (Auditoria PEDE 2022–2025 e Alvo `risco_acompanhamento_t1`).
- **Fala objetiva:**
  > "Olá! Somos Wilker, Tainá e Gustavo, e apresentamos a solução completa de MLOps do Datathon Fase 5 para a ONG Passos Mágicos na Databricks Free Edition.
  > Auditando a base PEDE 2022–2025, comprovamos que `Atingiu PV` é 100% nulo de 2023 a 2025, que `RA` foi renumerado em 2025 e que `Ano ingresso` foi truncado em `>= 2021` em 2024/2025. Corrigimos tudo de forma determinística e causal e definimos o alvo prospectivo `risco_acompanhamento_t1` alinhado às fronteiras oficiais PEDE 2025 (`<= 6,0` Quartzo ou `<= 7,0` com queda `<= -0,3`), sempre como apoio à triagem humana."

### [00:35 – 01:25] Bloco 2 — Medallion na Databricks, DABs e 51/51 Checks *(50s — Wilker)*
- **Tela:** Databricks **Workflows (Job `1017086047001310`)** + **Catalog Explorer (`workspace.passos_magicos`)** mostrando as 4 tabelas Delta com `COMMENT`s.
- **Fala objetiva:**
  > "Orquestramos o pipeline via Databricks Asset Bundle (`databricks.yml`) em um Lakeflow Job persistente de 3 tasks em Serverless Compute.
  > Na camada Medallion, `bronze_pede_raw` guarda payloads JSON completos sem PII bruto para que `silver_pede_unified` seja 100% reprocessável diretamente da Bronze. Na Silver aplicamos deduplicação em 2025, linkage 1:1 de 753 alunos, extração de `pedra_anterior_t` nos 4 anos e reconciliação causal `cummin(ano_ingresso)` corrigindo 314 registros sem regressão de `tempo_passos`. Na Gold fechamos 2.001 transições com **51 de 51 checks de qualidade aprovados** e verificação programática de zero leakage."

### [01:25 – 02:35] Bloco 3 — MLflow, Calibração Group-Aware, Quality Gate Fail-Closed e OOT *(70s — Tainá)*
- **Tela:** Databricks **Experiments (MLflow)** comparando os 8 runs → `champion_candidate_gb_reg` (métricas + gráficos `pr_roc_dev_oof.png`, `calibration_curve.png`, `permutation_importance.png`).
- **Fala objetiva:**
  > "Separamos rigorosamente Dev (`n=1.248`, `StratifiedGroupKFold 5x`, calibração group-aware e avaliação de threshold OOF aninhada) do OOT `2024→2025` (`n=753`), além de reportar o backtest temporal estrito `22→23` em `23→24`.
  > O vencedor `candidate_gb_reg` alcançou em Dev `PR-AUC = 0,4661` (`+0,1033` acima da regra `-INDE_t`, lift `2,01×`), `ROC-AUC = 0,7573`, `Recall aninhado = 79,2%` no threshold `0,21` (`3×FN + 1×FP`) e `Brier = 0,1519`.
  > Nosso Quality Gate é fail-closed: o Gate v1 absoluto (`0,50`) bloqueou a promoção sem tocar no OOT; o Gate v2 (ADR-002, invariante à prevalência de Dev com lift `>= 1,90×` e ganho `>= +0,05`) aprovou 7/7 critérios.
  > No OOT intocado `2024→2025`, o modelo generalizou com **`PR-AUC = 0,5679`**, **`ROC-AUC = 0,7911`** e **`Recall = 78,2%`** — estável mesmo excluindo os 30 alunos da Casa Mágica (`PR-AUC = 0,5712`). Também documentamos honestamente o `ROC-AUC = 0,6416` em `F5_a_F7` pela baixa volumetria (`7` positivos)."

### [02:35 – 03:55] Bloco 4 — Unity Catalog `v2 @champion`, Serving REST Zero Skew e Streamlit *(80s — Gustavo)*
- **Tela:** Databricks **Unity Catalog Model (`v2 @champion`)** → **Serving Endpoint `passos-magicos-risco-t1` (`READY`)** → **App Streamlit (`localhost:8501`)**.
- **Fala objetiva:**
  > "Promovemos a versão `v2` com alias `@champion` no Unity Catalog empacotando validação Pydantic e `FeatureEngineeringTransformer` dentro do próprio `PassosMagicosServingModel`, eliminando training-serving skew: o endpoint REST `passos-magicos-risco-t1` recebe diretamente as 19 colunas brutas e já validou HTTP 200 nos 3 perfis sintéticos (`55,6%`, `27,6%`, `4,9%`), bloqueando entradas fora de faixa ou inconsistentes diretamente no servidor.
  > Aqui no Streamlit, todos os 19 campos estão explícitos sem valores ocultos. Ao simular o perfil de risco elevado, vemos a faixa **Alta Prioridade**, a explicabilidade local contrafactual (`Δ p.p.`) fiel ao modelo e o aviso obrigatório de uso responsável. Na aba de validação, payloads inválidos e tentativas de envio de PII (`nome`, `ra`) são bloqueados imediatamente."

### [03:55 – 04:45] Bloco 5 — Monitoramento (12+4 Features, PSI/KS/TVD), Rollback, Testes e Encerramento *(50s — Gustavo)*
- **Tela:** Aba **Monitoramento** do Streamlit (logs sem PII + `drift_monitoring_simulation.png`) → terminal mostrando **`45 passed`** no `pytest -v` + GitHub Actions CI.
- **Fala objetiva:**
  > "A tabela Delta `monitoring_inference_logs` registra chamadas `pyfunc` e `REST` com zero PII e 100% de paridade nas 12 features numéricas e 4 categóricas monitoradas. Na simulação de drift sobre Dev OOF com recálculo das features derivadas, o lote saudável fica `STABLE` (`Score PSI = 0,0175`), o OOT real sinaliza mudanças de questionário mantendo `Score PSI` estável (`0,0867`), e o choque estrutural dispara `CRITICAL_DRIFT` (`Score PSI = 3,00`).
  > Nosso playbook de rollback cobre tanto o alias `@champion` quanto o `update-config` do endpoint REST aguardando `READY` e `NOT_UPDATING`. Fechamos com **45/45 testes `pytest` (incluindo `AppTest`)**, CI no GitHub Actions e `Dockerfile`. Muito obrigado!"

---

## Tabela de Conferência de Tempo
| Bloco | Conteúdo | Tempo | Acumulado |
|---|---|---:|---:|
| 1 | Abertura, auditoria `Atingiu PV` e alvo PEDE 2025 | 0:35 | 0:35 |
| 2 | Lakeflow Job DABs + Medallion na Databricks (`51/51` checks) | 0:50 | 1:25 |
| 3 | MLflow, Group Cal., Nested OOF, Fail-Closed Gate e OOT | 1:10 | 2:35 |
| 4 | Unity Catalog `v2 @champion` + Serving REST Zero Skew + Streamlit | 1:20 | 3:55 |
| 5 | Logs 12+4 sem PII, Drift PSI/KS/TVD, Rollback, `pytest` (`45/45`) | 0:50 | **4:45** |
