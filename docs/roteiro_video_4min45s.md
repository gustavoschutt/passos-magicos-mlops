# Roteiro Cronometrado do Vídeo Demonstrativo (Alvo: 4min45s — Limite Máximo: 5min00s)

> **Regras Críticas dos Feedbacks Anteriores (Fases 1 a 4):**
> - **Duração máxima absoluta:** **5min00s** (o vídeo da Fase 2 perdeu nota por passar de 5 minutos!). Alvo seguro: **4min35s–4min45s** (margem de 15–25s).
> - **Câmera ligada (Picture-in-Picture):** manter ao menos um apresentador visível em webcam durante a gravação (recomendação explícita do feedback da Fase 1).
> - **Resolução:** 1920×1080 Full HD, áudio limpo, zoom confortável (`125%`) nas telas da Databricks e do código.
> - **Foco da rubrica (55% da nota):** priorizar demonstração real na **Databricks** (Delta, MLflow, Unity Catalog `@champion`, inferência válida/inválida e monitoramento), sem gastar metade do vídeo só em EDA.
> - **Segurança:** nunca exibir tokens, chaves pessoais ou dados identificáveis de alunos na tela.

---

## Pré-checklist Antes de Apertar REC (5 abas já abertas e prontas)
1. **Aba 1:** Repositório GitHub (`passos-magicos-mlops`) aberto na raiz + terminal pronto com `pytest -v` já testado.
2. **Aba 2:** Databricks Free Edition → **Catalog Explorer** (`workspace.passos_magicos` mostrando `bronze_pede_raw`, `silver_pede_unified`, `gold_student_transitions`, `monitoring_inference_logs` e modelo `passos_magicos_risco_t1` com alias `@champion`).
3. **Aba 3:** Databricks → **Experiments (MLflow)** mostrando os 8 runs comparados (baselines vs. candidatos + `champion_candidate_hgb_reg` + aba Artifacts com gráficos e `MLmodel`).
4. **Aba 4:** Databricks → **Notebook 03 (`03_register_and_inference`)** (e aba `/ml/endpoints` se o endpoint REST tiver sido provisionado com sucesso na cota Free Edition).
5. **Aba 5:** Interface **Streamlit** (`streamlit run app/streamlit_app.py`) aberta em `localhost:8501` nas abas *Triagem Individual*, *Validação de Contrato* e *Monitoramento*.

---

## Roteiro Minuto a Minuto (Divisão Sugerida Entre os 3 Integrantes)

### [00:00 – 00:35] Bloco 1 — Abertura, Problema e Achado Crítico dos Dados *(35s — Integrante 1: Wilker)*
- **Tela:** Slide 1 (Capa com nomes do grupo) → Slide 2/3 (Auditoria PEDE 2022–2025 e Alvo `risco_acompanhamento_t1`).
- **Fala objetiva:**
  > "Olá! Somos Wilker, Tainá e Gustavo, e apresentamos a solução completa de MLOps do Datathon Fase 5 para a ONG Passos Mágicos na Databricks Free Edition.
  > Ao auditar a base PEDE 2022–2025, comprovamos que `Atingiu PV` está 100% nulo de 2023 a 2025 e que os `RA`s foram renumerados em 2025. Corrigimos isso reconstruindo a identidade longitudinal 1:1 de 753 alunos e definimos o alvo prospectivo `risco_acompanhamento_t1` (entrar em Quartzo `< 6,0` ou cair `>= 0,3` abaixo de Ametista `< 7,0`), sempre como **sinal de apoio à triagem pedagógica**, nunca decisão isolada."

### [00:35 – 01:25] Bloco 2 — Camadas Delta na Databricks, Zero Leakage e Qualidade *(50s — Integrante 1: Wilker)*
- **Tela:** Databricks **Catalog Explorer** (`workspace.passos_magicos`: Bronze, Silver, Gold) + trecho rápido do **Notebook 01** (outputs `40/40 checks` e prevalência `24,6% / 22,0% / 29,0%`).
- **Fala objetiva:**
  > "Na Databricks Unity Catalog, construímos o pipeline Medallion no schema `workspace.passos_magicos`: `bronze_pede_raw` (4.092 registros sem PII bruto), `silver_pede_unified` (4.091 após deduplicação exata, correção de 399 datas `1900-01-XX` em `Idade 2023`, tratamento dos 38 `'INCLUIR'`, harmonização das fases de 2025 e da fórmula da Casa Mágica Fase 11) e `gold_student_transitions` com 2.001 transições rotuladas sem colapso de nulos.
  > Todos os 40 checks de qualidade passaram — incluindo verificação programática de zero data leakage e consistência entre camadas, bloqueando qualquer falso `SUCCESS`."

### [01:25 – 02:35] Bloco 3 — Experimentos MLflow, Calibração, Análise de Erros e Quality Gate (ADR-002) *(70s — Integrante 2: Tainá)*
- **Tela:** Databricks **Experiments (MLflow)** comparando os 8 runs → abrir `champion_candidate_hgb_reg` (métricas + gráficos `pr_roc_dev_oof.png`, `calibration_curve.png`, `permutation_importance.png`) → outputs do **Notebook 02**.
- **Fala objetiva:**
  > "Separamos estritamente Desenvolvimento (`2022→2023` e `2023→2024`, `n=1.248`, `StratifiedGroupKFold 5x` por estudante) do Teste Final Out-of-Time (`2024→2025`, `n=753`), que ficou intocado até o congelamento.
  > No MLflow registramos 2 baselines e 5 candidatos. O vencedor `candidate_hgb_reg` atingiu `PR-AUC = 0,4606` (`+0,0978` acima da regra simples `-INDE_t`), `ROC-AUC = 0,7500`, `Recall = 0,7509` no threshold `0,24` (otimizado com custo `3×FN + 1×FP`) e `Brier = 0,1535`.
  > No Quality Gate, preservamos a evidência real de bloqueio do Gate v1 (`0,50` absoluto) e formalizamos a **ADR-002 (Gate v2)**, invariante à prevalência (`lift >= 1,90×` e ganho `>= +0,05`), aprovando 7/7 critérios.
  > No OOT intocado `2024→2025`, o modelo generalizou com **`PR-AUC = 0,5635`**, **`ROC-AUC = 0,7862`** e **`Recall = 77,1%`**. Lembrando: a importância por permutação indica associação preditiva, nunca causalidade; e documentamos no Model Card a menor massa crítica em fases avançadas e bolsistas."

### [02:35 – 03:55] Bloco 4 — Unity Catalog `@champion`, Deploy e Consumo (Válido vs. Inválido) *(80s — Integrante 3: Gustavo)*
- **Tela:** Databricks **Unity Catalog Model** (`workspace.passos_magicos.passos_magicos_risco_t1`, versão `1`, alias `@champion`, schema 34 colunas) → **Notebook 03** (célula de bloqueio v1 + promoção v2 + inferência) → **App Streamlit** (`localhost:8501`).
- **Fala objetiva:**
  > "Aprovado pelo Gate v2, o modelo foi registrado no Unity Catalog com `mlflow.set_registry_uri('databricks-uc')`, assinatura de 34 features e alias `@champion`.
  > *(Se Model Serving REST estiver ativo na Free Edition, mostrar a aba `/ml/endpoints` respondendo HTTP 200; caso contrário, afirmar com transparência:)* Para consumo reprodutível sem custos na Free Edition, carregamos `models:/...@champion` via `mlflow.pyfunc` (retornando probabilidades calibradas) integrado ao nosso app Streamlit — mantendo o cliente REST pronto via variáveis de ambiente.
  > Aqui no Streamlit, testando um perfil sintético de risco elevado (`INDE = 5,35`), o modelo retorna `55,8%` — **Alta Prioridade**, com sinais observados e o aviso obrigatório de uso responsável. Para um perfil estável (`INDE = 8,65`), retorna `4,6%` — **Monitoramento Regular**.
  > Na aba de validação Pydantic, ao enviar payload com campo faltante, `INDE = 14,5`, tipo incorreto ou campo extra com PII (`nome`), o contrato bloqueia em menos de 1 ms sem vazar dados."

### [03:55 – 04:45] Bloco 5 — Monitoramento (Logs sem PII + Drift PSI/KS), Testes e Encerramento *(50s — Integrante 3: Gustavo)*
- **Tela:** Aba **Monitoramento** do Streamlit (logs sem PII + gráfico `drift_monitoring_simulation.png`) → terminal rápido mostrando `37 passed` no `pytest -v` + GitHub.
- **Fala objetiva:**
  > "Todas as chamadas gravam telemetria sem PII na tabela Delta `monitoring_inference_logs`. No monitoramento de drift com PSI e teste KS, nosso lote saudável fica `STABLE` (`Score PSI = 0,032`), o lote real OOT detecta mudanças reais de escala em `IAA/IPS/IPP` (`Score PSI = 0,120`), e a simulação de choque dispara `CRITICAL_DRIFT` (`Score PSI = 2,13`, incluindo `+22,7 p.p.` de nulos em `ipp_t`), acionando o plano de retreinamento e rollback atômico via alias `@champion`.
  > Todo o código está no GitHub sem credenciais, com 37 testes unitários passando no `pytest` e documentação completa em `docs/`. Muito obrigado!"

---

## Tabela de Conferência de Tempo
| Bloco | Conteúdo | Tempo | Acumulado |
|---|---|---:|---:|
| 1 | Abertura, auditoria `Atingiu PV` e alvo | 0:35 | 0:35 |
| 2 | Medallion Delta na Databricks + 40/40 checks DQ | 0:50 | 1:25 |
| 3 | MLflow, CV vs. OOT, calibração, erros e Quality Gate (ADR-002) | 1:10 | 2:35 |
| 4 | Unity Catalog `@champion` + Deploy/Streamlit (válido vs. inválido) | 1:20 | 3:55 |
| 5 | Logs sem PII, Drift PSI/KS, `pytest` (37/37) e encerramento | 0:50 | **4:45** |
