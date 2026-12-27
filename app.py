import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Grupo 13 | Simulador CRM ML", layout="wide")
st.title("Sistema Predictivo de Retención CRM — Grupo 13")
st.caption("Autor: Gabriel Jaime Montoya Betancur | Especialización en Inteligencia Artificial (CUN)")

MODEL_PATHS = {
    "LightGBM (Modelo Ganador)": "artifacts/lightgbm.joblib",
    "Red Neuronal Profunda (MLP)": "artifacts/mlp_neural_net.joblib",
    "Regresión Logística (Baseline)": "artifacts/logistic_regression.joblib",
}


@st.cache_resource
def load_models():
    loaded = {}
    for label, path in MODEL_PATHS.items():
        if os.path.exists(path):
            loaded[label] = joblib.load(path)
    return loaded


modelos = load_models()
if not modelos:
    st.error("No se encontraron artefactos en 'artifacts/'. Ejecute primero: python train_pipeline.py")
    st.stop()

with st.sidebar:
    st.header("Configuración del Modelo")
    modelo_nombre = st.selectbox("Algoritmo Predictivo", list(modelos.keys()))
    umbral = st.slider("Umbral de Alerta Comercial (τ)", 0.10, 0.80, 0.38, 0.01)
    margen_usd = st.number_input("Margen bruto cliente (USD)", 10.0, 500.0, 85.0)
    costo_camp = st.number_input("Costo campaña retención (USD)", 1.0, 100.0, 12.0)

tab_ind, tab_batch = st.tabs(["Simulación Individual", "Evaluación por Lotes (CSV)"])

with tab_ind:
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Parámetros del Cliente")
        recency = st.slider("Recencia (días desde última compra)", 1, 365, 65)
        frequency = st.number_input("Frecuencia (órdenes históricas)", 1, 50, 2)
        monetary = st.number_input("Monto acumulado (USD)", 10.0, 10000.0, 320.0)
        delay = st.slider("Retraso promedio entrega (días)", -10, 30, 3)
        review = st.slider("Calificación promedio reseñas", 1.0, 5.0, 3.8, 0.1)
        lead_days = st.number_input("Días conversión MQL -> SQL", 0, 120, 12)
        origin = st.selectbox(
            "Canal de Origen CRM",
            ["organic_search", "paid_search", "social", "email", "direct", "organic_untracked"]
        )

    with col2:
        st.subheader("Diagnóstico Predictivo en Tiempo Real")
        sample = pd.DataFrame([{
            "recency_days": recency,
            "frequency_orders": frequency,
            "monetary_total": monetary,
            "avg_ticket": monetary / max(frequency, 1),
            "delivery_delay_days": delay,
            "review_score_mean": review,
            "lead_conversion_days": lead_days,
            "lead_origin": origin,
            "payment_type_main": "credit_card",
            "customer_state": "SP",
        }])
        prob = float(modelos[modelo_nombre].predict_proba(sample)[0, 1])
        riesgo = "ALTO RIESGO DE FUGA — Activar Campaña" if prob >= umbral else "CLIENTE ESTABLE — Fidelización Estándar"
        m1, m2 = st.columns(2)
        m1.metric("Probabilidad Estimada de Abandono", f"{prob * 100:.2f}%", delta=riesgo)
        m2.metric("Valor Esperado en Riesgo (USD)", f"${prob * margen_usd - costo_camp:.2f}")
        st.dataframe(sample, use_container_width=True)

with tab_batch:
    st.subheader("Scoring Masivo de Cartera CRM")
    uploaded = st.file_uploader("Cargar archivo CSV de clientes", type=["csv"])
    if uploaded is not None:
        df_batch = pd.read_csv(uploaded)
        probs = modelos[modelo_nombre].predict_proba(df_batch)[:, 1]
        df_batch["prob_churn"] = probs.round(4)
        df_batch["alerta_retencion"] = (probs >= umbral).astype(int)
        st.dataframe(df_batch.head(50), use_container_width=True)
        st.download_button(
            "Descargar Resultados CSV",
            df_batch.to_csv(index=False).encode("utf-8"),
            file_name="predicciones_crm_grupo13.csv",
            mime="text/csv",
        )
