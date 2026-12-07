"""Streamlit consumption app — ONG Passos Mágicos (Datathon Fase 5 MLOps).

Execução local:
    streamlit run app/streamlit_app.py

Segurança & Uso Responsável:
- Nenhum campo de PII (nome, RA, data de nascimento) é coletado ou logado.
- Tokens/host do Databricks Model Serving são lidos exclusivamente de variáveis de ambiente.
- Todos os 19 campos do contrato bruto são explícitos na interface (zero vazamento de presets ocultos).
- Todas as saídas exibem faixa de prioridade, atribuição local fiel ao modelo e aviso de uso responsável.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

PROJ_ROOT = Path(__file__).resolve().parent.parent
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from src.config import CHAMPION_ALIAS, PathConfig
from src.monitoring import load_inference_logs
from src.predict import (
    ALLOWED_INSTITUICOES,
    ALLOWED_PEDRAS,
    DatabricksServingClient,
    PassosMagicosPredictor,
    RESPONSIBLE_USE_DISCLAIMER,
    get_synthetic_demo_payloads,
)

st.set_page_config(
    page_title="Passos Mágicos — Triagem Pedagógica (MLOps)",
    page_icon="🎓",
    layout="wide",
)

st.title("Passos Mágicos — Apoio à Triagem Psicopedagógica (Ciclo t → t+1)")
st.caption(
    "Consumo do modelo versionado @champion (MLflow / Unity Catalog) com validação Pydantic, "
    "feature engineering embutido, logs sem PII e monitoramento de drift (PSI/KS/TVD)."
)
st.info(RESPONSIBLE_USE_DISCLAIMER)

paths = PathConfig(project_root=PROJ_ROOT)
rest_client = DatabricksServingClient()

with st.sidebar:
    st.header("Configuração de Inferência")
    backend_options = ["MLflow Registry (@champion — pyfunc)"]
    if rest_client.is_configured:
        backend_options.append("Databricks Model Serving (REST)")
    selected_backend = st.radio("Mecanismo de Inferência", backend_options)
    use_rest = selected_backend == "Databricks Model Serving (REST)"

    if not rest_client.is_configured:
        st.caption(
            "Databricks Model Serving REST: defina `DATABRICKS_HOST`, `DATABRICKS_TOKEN` e "
            "`DATABRICKS_SERVING_ENDPOINT` via variáveis de ambiente para ativar o modo REST."
        )

    reg_path = paths.artifacts_dir / "registry_evidence.json"
    if reg_path.is_file():
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        st.divider()
        st.subheader("Modelo Registrado")
        st.markdown(f"- **Nome:** `{reg['model_name']}`")
        st.markdown(f"- **Versão / Alias:** `v{reg['version']}` (`@{reg['alias']}`)")
        st.markdown(f"- **Algoritmo:** `{reg['champion_algorithm']}`")
        st.markdown(f"- **Threshold congelado:** `{reg['frozen_threshold']}`")
        st.markdown(f"- **Quality Gate:** `{reg['quality_gate_version']}` (APROVADO)")


@st.cache_resource(show_spinner=False)
def _load_predictor(use_databricks_rest: bool) -> PassosMagicosPredictor:
    return PassosMagicosPredictor(
        alias=CHAMPION_ALIAS,
        path_config=paths,
        use_databricks_rest=use_databricks_rest,
    )


try:
    predictor = _load_predictor(use_rest)
except Exception as exc:
    st.error(
        f"Não foi possível carregar o modelo @{CHAMPION_ALIAS}. "
        f"Execute os notebooks 01, 02 e 03 antes de iniciar o app. Erro: {exc}"
    )
    st.stop()

with st.sidebar:
    st.divider()
    st.markdown(f"- **Backend ativo:** `{predictor.inference_backend}`")
    if predictor.inference_backend == "local_joblib_bundle_fallback":
        st.caption(
            "Modo fallback ativo (`artifacts/champion_model.joblib`): permite testar o app "
            "imediatamente após `git clone` sem banco `mlflow.db` local prévio."
        )

demo_payloads = get_synthetic_demo_payloads()

tab_triage, tab_validation, tab_monitoring = st.tabs(
    [
        "1. Triagem Individual (Sem PII)",
        "2. Validação de Contrato (Válidas vs. Inválidas)",
        "3. Monitoramento (Logs & Data Drift)",
    ]
)


def _optional_slider(
    label: str,
    default_val: Optional[float],
    fallback_val: float,
    key_prefix: str,
) -> Optional[float]:
    """Render an optional [0, 10] numeric widget preserving 0.0 and None faithfully."""
    has_val = st.checkbox(
        f"Informar {label}",
        value=(default_val is not None),
        key=f"{key_prefix}_enabled",
    )
    if not has_val:
        return None
    init = float(default_val) if default_val is not None else float(fallback_val)
    return float(
        st.slider(label, 0.0, 10.0, init, 0.1, key=f"{key_prefix}_val")
    )


with tab_triage:
    st.subheader("Simulação com Perfil Sintético ou Indicadores do Ciclo t")
    preset_choice = st.selectbox(
        "Carregar perfil sintético de demonstração (sem dados reais de alunos):",
        [
            "Perfil 1 — Risco Elevado (Quartzo / Queda)",
            "Perfil 2 — Zona de Atenção (Ágata limítrofe)",
            "Perfil 3 — Estável (Topázio / Bolsa)",
        ],
    )
    preset_key = {
        "Perfil 1 — Risco Elevado (Quartzo / Queda)": "valid_high_risk",
        "Perfil 2 — Zona de Atenção (Ágata limítrofe)": "valid_watch",
        "Perfil 3 — Estável (Topázio / Bolsa)": "valid_stable",
    }[preset_choice]
    base = demo_payloads[preset_key]

    col1, col2, col3 = st.columns(3)
    with col1:
        inde_t = st.slider("INDE (t)", 0.0, 10.0, float(base["inde_t"]), 0.05, key=f"{preset_key}_inde")
        ida_t = st.slider("IDA — Desempenho Acadêmico", 0.0, 10.0, float(base["ida_t"]), 0.1, key=f"{preset_key}_ida")
        ieg_t = st.slider("IEG — Engajamento", 0.0, 10.0, float(base["ieg_t"]), 0.1, key=f"{preset_key}_ieg")
        ian_opts = [2.5, 5.0, 10.0]
        ian_t = st.selectbox("IAN — Adequação de Nível", ian_opts, index=ian_opts.index(float(base["ian_t"])), key=f"{preset_key}_ian")
        iaa_t = st.slider("IAA — Autoavaliação", 0.0, 10.0, float(base["iaa_t"]), 0.1, key=f"{preset_key}_iaa")
        ips_t = st.slider("IPS — Psicossocial", 0.0, 10.0, float(base["ips_t"]), 0.1, key=f"{preset_key}_ips")
    with col2:
        ipv_t = st.slider("IPV — Ponto de Virada / OE", 0.0, 10.0, float(base["ipv_t"]), 0.1, key=f"{preset_key}_ipv")
        ipp_t = _optional_slider("IPP — Psicopedagógico / ITP", base["ipp_t"], 7.0, f"{preset_key}_ipp")
        mat_t = _optional_slider("Nota Matemática", base["mat_t"], 6.0, f"{preset_key}_mat")
        por_t = _optional_slider("Nota Português", base["por_t"], 6.0, f"{preset_key}_por")
        ing_t = _optional_slider("Nota Inglês", base["ing_t"], 6.0, f"{preset_key}_ing")
    with col3:
        fase_ord_t = st.slider("Fase Harmonizada (0=Alfa .. 13=Formados)", 0.0, 13.0, float(base["fase_ord_t"]), 0.5, key=f"{preset_key}_fase")
        defasagem_t = st.slider("Defasagem (Efetiva - Ideal)", -8.0, 5.0, float(base["defasagem_t"]), 1.0, key=f"{preset_key}_defas")
        idade_t = st.number_input("Idade (anos)", min_value=5.0, max_value=35.0, value=float(base["idade_t"]), step=1.0, key=f"{preset_key}_idade")
        tempo_passos_t = st.number_input("Tempo na Passos Mágicos (anos)", min_value=0.0, max_value=15.0, value=float(base["tempo_passos_t"]), step=1.0, key=f"{preset_key}_tempo")
        num_av_t = st.number_input("Nº de avaliações registradas", min_value=0.0, max_value=10.0, value=float(base["num_av_t"] if base["num_av_t"] is not None else 3.0), step=1.0, key=f"{preset_key}_numav")
        genero_t = st.selectbox("Gênero", ["Feminino", "Masculino"], index=0 if base["genero_t"] == "Feminino" else 1, key=f"{preset_key}_gen")
        inst_opts = list(ALLOWED_INSTITUICOES)
        tipo_instituicao_t = st.selectbox("Instituição de Ensino", inst_opts, index=inst_opts.index(base["tipo_instituicao_t"]), key=f"{preset_key}_inst")
        pedra_opts = ["Sem histórico (ingressante)"] + list(ALLOWED_PEDRAS)
        default_pedra = base.get("pedra_anterior_t") or "Sem histórico (ingressante)"
        pedra_choice = st.selectbox("Pedra no ciclo anterior (t-1)", pedra_opts, index=pedra_opts.index(default_pedra), key=f"{preset_key}_pedra")
        pedra_anterior_t = None if pedra_choice == "Sem histórico (ingressante)" else pedra_choice

    payload = {
        "inde_t": inde_t,
        "ian_t": float(ian_t),
        "ida_t": ida_t,
        "ieg_t": ieg_t,
        "iaa_t": iaa_t,
        "ips_t": ips_t,
        "ipp_t": ipp_t,
        "ipv_t": ipv_t,
        "defasagem_t": defasagem_t,
        "idade_t": idade_t,
        "tempo_passos_t": tempo_passos_t,
        "fase_ord_t": fase_ord_t,
        "mat_t": mat_t,
        "por_t": por_t,
        "ing_t": ing_t,
        "num_av_t": num_av_t,
        "genero_t": genero_t,
        "tipo_instituicao_t": tipo_instituicao_t,
        "pedra_anterior_t": pedra_anterior_t,
    }

    if st.button("Gerar Sinal de Triagem Pedagógica", type="primary"):
        res = predictor.predict_single(payload, log_telemetry=True)
        if res["status"] != "ok":
            st.error("Payload rejeitado pela validação Pydantic:")
            st.json(res)
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Probabilidade Estimada", f"{res['risk_probability']*100:.1f}%")
            m2.metric("Faixa de Prioridade", res["priority_tier"])
            m3.metric("Aciona Triagem?", "Sim" if res["flagged_for_triage"] else "Não")
            m4.metric("Latência", f"{res['latency_ms']:.1f} ms")

            st.markdown(f"**Orientação operacional sugerida:** {res['recommended_action']}")
            st.markdown("**Atribuição local do modelo neste perfil (Δ probabilidade vs. referência, não implica causalidade):**")
            st.dataframe(pd.DataFrame(res["top_contributing_signals"]), use_container_width=True)
            with st.expander("Resposta JSON completa (rastreabilidade)"):
                st.json(res)

with tab_validation:
    st.subheader("Demonstração de Contrato Pydantic (Entradas Válidas vs. Inválidas)")
    st.write(
        "Valida a recusa limpa de campos faltantes, indicadores fora de [0, 10], "
        "tipos inválidos, inconsistência temporal e campos extras contendo PII (`nome`, `ra`)."
    )
    case_name = st.selectbox("Selecione o caso de teste:", list(demo_payloads.keys()))
    st.code(json.dumps(demo_payloads[case_name], indent=2, ensure_ascii=False), language="json")
    if st.button("Testar Validação & Inferência neste Payload"):
        out = predictor.predict_single(demo_payloads[case_name], log_telemetry=True)
        if out["status"] == "ok":
            st.success(f"VÁLIDO — Prioridade: {out['priority_tier']} (p={out['risk_probability']:.4f})")
        else:
            st.warning(f"INVÁLIDO BLOQUEADO COM SEGURANÇA ({len(out['errors'])} erro(s)):")
        st.json(out)

with tab_monitoring:
    st.subheader("Telemetria de Inferência (Zero PII) e Data Drift (PSI / Teste KS / TVD)")
    logs_df = load_inference_logs(path_config=paths, limit=50)
    if len(logs_df) > 0:
        st.markdown(f"**Últimas {len(logs_df)} chamadas registradas (sem PII — 12/12 features monitoradas):**")
        st.dataframe(logs_df.tail(15), use_container_width=True)
    else:
        st.caption("Nenhum log de inferência registrado ainda nesta sessão.")

    drift_path = paths.artifacts_dir / "drift_report.json"
    drift_img = paths.artifacts_dir / "plots" / "drift_monitoring_simulation.png"
    if drift_path.is_file():
        drift_data = json.loads(drift_path.read_text(encoding="utf-8"))
        c1, c2, c3 = st.columns(3)
        c1.metric("Lote Saudável Simulado", drift_data["healthy_batch"]["overall_status"])
        c2.metric("Lote OOT Real (2024→2025)", drift_data["real_oot_batch"]["overall_status"])
        c3.metric("Lote Drift Severo Simulado", drift_data["simulated_drifted_batch"]["overall_status"])
        if drift_img.is_file():
            st.image(str(drift_img), use_container_width=True)
        with st.expander("Tabela detalhada PSI / KS — Lote Drift Severo Simulado"):
            st.dataframe(pd.DataFrame(drift_data["simulated_drifted_batch"]["features"]), use_container_width=True)
        if drift_data["real_oot_batch"].get("categorical_features"):
            with st.expander("Drift Categórico (PSI / TVD) — Lote OOT Real 2024→2025"):
                st.dataframe(pd.DataFrame(drift_data["real_oot_batch"]["categorical_features"]), use_container_width=True)
    else:
        st.caption("Execute o Notebook 03 para gerar o relatório e o gráfico de simulação de drift.")
