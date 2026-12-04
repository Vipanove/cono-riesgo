"""
Cono de riesgo a 3 anios  —  app Streamlit (con histórico y gráficas por parámetro).

Ejecutar:
    pip install streamlit yfinance statsmodels plotly pandas numpy
    streamlit run app.py

Mantener app.py y cono_riesgo_3y.py en la MISMA carpeta.
"""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy import stats

from cono_riesgo_3y import (
    analizar, simular_cono, validar_martingala, fan, resumen,
    tasa_libre_riesgo_usd,
)

st.set_page_config(page_title="Cono de riesgo 3Y", layout="wide")
st.title("Cono de riesgo a 3 años")
st.caption("Merton risk-neutral · el centro del cono es la capitalización libre de riesgo; "
           "la anchura la ponen la volatilidad y los saltos. No es un pronóstico de retorno.")


# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=True)
def _analisis(ticker, sigma_mode, ventana, ewma):
    return analizar(ticker, sigma_mode=sigma_mode, ventana_anios=ventana, ewma_lambda=ewma)

@st.cache_data(show_spinner=False)
def _rate_usd(H):
    return tasa_libre_riesgo_usd(H)

def _sub(x, n=3500):
    """Submuestrea una serie larga para que el navegador no sufra."""
    x = np.asarray(x)
    if len(x) <= n:
        return np.arange(len(x)), x
    k = int(np.ceil(len(x) / n))
    idx = np.arange(0, len(x), k)
    return idx, x[idx]


# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Parámetros")
    ticker = st.text_input("Ticker (Yahoo)", value="AAPL",
                           help="AAPL, MSFT, SAN.MC, BP.L, 7203.T …").strip().upper()
    H = st.slider("Horizonte (años)", 1.0, 5.0, 3.0, 0.5)
    hist_anios = st.slider("Histórico a mostrar (años)", 1.0, 15.0, 5.0, 1.0)
    st.subheader("Volatilidad de difusión")
    sigma_mode = st.radio("Recencia de σ", ["ventana", "ewma", "completa"], index=0,
                          help="Los saltos SIEMPRE usan todo el histórico; esto solo afecta "
                               "a la vol de difusión.")
    ventana = st.slider("Ventana (años)", 2.0, 15.0, 7.0, 1.0,
                        disabled=(sigma_mode != "ventana"))
    ewma = st.slider("λ EWMA", 0.90, 0.99, 0.97, 0.01, disabled=(sigma_mode != "ewma"))
    st.subheader("Simulación")
    n_paths = st.select_slider("Trayectorias", [2000, 5000, 10000, 20000, 50000], 20000)
    seed = st.number_input("Semilla", 0, 9999, 0, 1)
    run = st.button("Calcular / recalibrar", type="primary")


if run or "bundle" in st.session_state:
    if run:
        try:
            st.session_state["bundle"] = _analisis(ticker, sigma_mode, ventana, ewma)
        except Exception as e:
            st.error(f"No se pudo calibrar: {e}")
            st.stop()
    b = st.session_state["bundle"]
    c = b.calib

    # ----------------------- tasa libre de riesgo ------------------------- #
    r_usd = _rate_usd(H)
    if c.divisa == "USD":
        r = st.number_input("r (tasa libre de riesgo)", value=round(r_usd, 4),
                            step=0.0025, format="%.4f")
    else:
        st.warning(f"Divisa del activo: **{c.divisa}**. La tasa autorrellenada es USD "
                   f"({r_usd:.2%}); ajústala a la tasa libre de riesgo en {c.divisa}.")
        r = st.number_input(f"r en {c.divisa}", value=round(r_usd, 4),
                            step=0.0025, format="%.4f")

    # ----------------------- simulacion ----------------------------------- #
    S = simular_cono(c, r, horizonte_anios=H, n_paths=int(n_paths), seed=int(seed))
    res = resumen(S, c, r, H); mart = validar_martingala(S, c, r, H)

    # ===================================================================== #
    # 1) GRAFICO PRINCIPAL: historico encadenado + cono
    # ===================================================================== #
    st.subheader("1 · Precio histórico + cono de simulación")
    fechas = pd.to_datetime(b.fechas)
    corte = fechas[-1] - pd.DateOffset(years=int(hist_anios))
    mh = fechas >= corte
    fh, ph = fechas[mh], b.precios[mh]
    N = S.shape[1] - 1
    fut = pd.bdate_range(start=fechas[-1], periods=N + 1)
    _, q = fan(S, H)

    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=fh, y=ph, line=dict(color="black", width=1.2),
                              name="histórico"))
    fig1.add_trace(go.Scatter(x=np.r_[fut, fut[::-1]], y=np.r_[q[95], q[5][::-1]],
                              fill="toself", fillcolor="rgba(70,130,180,0.12)",
                              line=dict(width=0), name="P5–P95", hoverinfo="skip"))
    fig1.add_trace(go.Scatter(x=np.r_[fut, fut[::-1]], y=np.r_[q[75], q[25][::-1]],
                              fill="toself", fillcolor="rgba(70,130,180,0.28)",
                              line=dict(width=0), name="P25–P75", hoverinfo="skip"))
    fig1.add_trace(go.Scatter(x=fut, y=q[50], line=dict(color="navy", width=2),
                              name="mediana simulada"))
    fig1.add_trace(go.Scatter(x=fut, y=c.S0 * np.exp(r * np.linspace(0, H, N + 1)),
                              line=dict(color="crimson", dash="dash", width=1.5),
                              name=f"centro e^(rt), r={r:.2%}"))
    fig1.add_vline(x=fechas[-1], line=dict(color="grey", dash="dot", width=1))
    fig1.update_layout(height=520, yaxis_title=f"precio ({c.divisa})",
                       legend=dict(orientation="h", y=1.02), margin=dict(t=30))
    st.plotly_chart(fig1, use_container_width=True)
    st.markdown(
        f"**Cómo leerla.** La línea negra es el precio real de los últimos {int(hist_anios)} años; "
        f"a la derecha de la línea de puntos (hoy, {c.fecha_fin}) empieza la simulación. "
        "La banda clara es el 90% de los escenarios (P5–P95) y la oscura el 50% central (P25–P75). "
        "La **mediana** (azul) queda por **debajo** de la recta roja e^(rt) porque la asimetría "
        "lognormal y los saltos desplazan la masa: la *media* crece a la tasa libre de riesgo, "
        "pero el escenario *típico* es más bajo. La anchura del cono —no su centro— es la lectura "
        "de riesgo relevante.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("S₀", f"{c.S0:,.2f}")
    k2.metric(f"Mediana {H:.0f}a", f"{res['mediana']:,.2f}", f"{100*(res['mediana']/c.S0-1):+.1f}%")
    k3.metric("Prob. pérdida nominal", f"{res['prob_perdida_nominal']:.0%}")
    k4.metric("σ difusión (anual)", f"{c.sigma:.1%}")

    st.divider()
    st.header("Cada parámetro, en una gráfica")

    # ===================================================================== #
    # 2) sigma: vol realizada rolling
    # ===================================================================== #
    st.subheader("2 · σ — volatilidad de difusión")
    idx, rv = _sub(b.roll_vol)
    rf = pd.to_datetime(b.roll_fechas)[idx]
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=rf, y=rv, line=dict(color="teal", width=1),
                              name="vol realizada 63d (anualizada)"))
    fig2.add_hline(y=c.sigma, line=dict(color="crimson", dash="dash"),
                   annotation_text=f"σ usada = {c.sigma:.1%} ({c.sigma_mode})")
    fig2.update_layout(height=320, yaxis_title="vol anual", margin=dict(t=20),
                       legend=dict(orientation="h", y=1.02))
    st.plotly_chart(fig2, use_container_width=True)
    st.markdown(
        "**Qué muestra.** La volatilidad realizada móvil (ventana 63 sesiones) a lo largo de toda "
        "la historia. La línea roja es la σ que usa la simulación según la recencia elegida. "
        "Si la línea roja está muy por encima del nivel reciente, estás metiendo vol de regímenes "
        "antiguos en un cono a futuro —de ahí la opción *ventana/EWMA*. Elige la recencia para que "
        "la roja represente el régimen de vol que esperas, no la media de 40 años.")

    # ===================================================================== #
    # 3) y 4) saltos
    # ===================================================================== #
    cL, cR = st.columns(2)
    with cL:
        st.subheader("3 · Saltos — detección (λ)")
        clean_mask = ~b.mask_salto
        ic, rc = _sub(b.ret[clean_mask])
        fc = pd.to_datetime(b.fechas_ret[clean_mask])[ic]
        fj = pd.to_datetime(b.fechas_ret[b.mask_salto])
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=fc, y=rc, mode="markers",
                                  marker=dict(color="lightgrey", size=2), name="difusión"))
        fig3.add_trace(go.Scatter(x=fj, y=b.jump_sizes, mode="markers",
                                  marker=dict(color="crimson", size=5), name="saltos"))
        fig3.update_layout(height=320, yaxis_title="retorno log diario",
                           margin=dict(t=20), legend=dict(orientation="h", y=1.02))
        st.plotly_chart(fig3, use_container_width=True)
        st.markdown(
            f"**Qué muestra.** Cada punto es un retorno diario. En rojo, las sesiones marcadas como "
            f"**salto** (umbral de 4σ robustas, §4.1): {len(b.jump_sizes)} eventos en "
            f"{c.n_obs} sesiones → **λ = {c.lam:.1f} saltos/año**. Se separan de la difusión (gris) "
            "para no contaminar σ. Verás que se agrupan en las crisis.")
    with cR:
        st.subheader("4 · Saltos — tamaño (μ_J, σ_J)")
        fig4 = go.Figure()
        fig4.add_trace(go.Histogram(x=b.jump_sizes, histnorm="probability density",
                                    nbinsx=40, marker_color="salmon", name="saltos"))
        xs = np.linspace(b.jump_sizes.min(), b.jump_sizes.max(), 200)
        fig4.add_trace(go.Scatter(x=xs, y=stats.norm.pdf(xs, c.mu_J, c.sigma_J),
                                  line=dict(color="navy"), name=f"N({c.mu_J:.3f}, {c.sigma_J:.3f})"))
        fig4.add_vline(x=c.mu_J, line=dict(color="crimson", dash="dash"))
        fig4.update_layout(height=320, xaxis_title="tamaño del salto (log)",
                           margin=dict(t=20), legend=dict(orientation="h", y=1.02))
        st.plotly_chart(fig4, use_container_width=True)
        st.markdown(
            f"**Qué muestra.** La distribución de los tamaños de salto, con la normal ajustada "
            f"N(μ_J, σ_J) que usa el modelo. **μ_J = {c.mu_J:.3f}** (sesgo medio del salto; "
            f"negativo = las sorpresas tienden a la baja) y **σ_J = {c.sigma_J:.3f}** (su dispersión). "
            "Si la campana azul no ajusta bien las colas, los saltos no son gaussianos y habría que "
            "revisar el supuesto de Merton.")

    # ===================================================================== #
    # 5) distribucion de retornos diarios vs normal (peso de los saltos)
    # ===================================================================== #
    st.subheader("5 · Distribución diaria vs normal — por qué importan los saltos")
    lo, hi = np.percentile(b.ret, [0.3, 99.7])
    fig5 = go.Figure()
    fig5.add_trace(go.Histogram(x=b.ret, histnorm="probability density", nbinsx=120,
                                marker_color="steelblue", name="retornos reales"))
    xs = np.linspace(lo, hi, 300)
    sd_dif = c.sigma / np.sqrt(252)
    fig5.add_trace(go.Scatter(x=xs, y=stats.norm.pdf(xs, b.ret.mean(), sd_dif),
                              line=dict(color="crimson", width=2),
                              name="normal solo-difusión"))
    fig5.update_layout(height=340, xaxis_range=[lo, hi], xaxis_title="retorno log diario",
                       yaxis_title="densidad", margin=dict(t=20),
                       legend=dict(orientation="h", y=1.02))
    st.plotly_chart(fig5, use_container_width=True)
    st.markdown(
        f"**Qué muestra.** El histograma real contra una normal que solo tuviera la difusión. "
        f"El pico más alto y las **colas más gruesas** son justo lo que aporta el componente de "
        f"saltos: representan el **{c.frac_var_salto:.0%} de la varianza total**. Un modelo "
        "gaussiano puro subestimaría la probabilidad de movimientos extremos —esa diferencia es la "
        "razón de ser de Merton frente a GBM.")

    # ===================================================================== #
    # 6) y 7) reversion
    # ===================================================================== #
    cL2, cR2 = st.columns(2)
    with cL2:
        st.subheader("6 · Variance Ratio — ¿reversión o paseo aleatorio?")
        fig6 = go.Figure()
        fig6.add_trace(go.Scatter(x=b.vr_qs, y=b.vr_vals, mode="lines+markers",
                                  line=dict(color="purple"), name="VR(q)"))
        fig6.add_hline(y=1.0, line=dict(color="grey", dash="dash"),
                       annotation_text="paseo aleatorio")
        fig6.update_layout(height=320, xaxis_title="horizonte q (días)", yaxis_title="VR(q)",
                           margin=dict(t=20), legend=dict(orientation="h", y=1.02))
        st.plotly_chart(fig6, use_container_width=True)
        st.markdown(
            "**Qué muestra.** El Variance Ratio por horizonte. **VR≈1** = paseo aleatorio; "
            "**VR<1** = reversión; **VR>1** = momento. Para una acción individual la curva se "
            "pega a 1 (a veces >1 a plazos largos), confirmando que **no hay reversión del nivel "
            "que explotar** a 3 años. Por eso el cono es neutral y no OU.")
    with cR2:
        st.subheader("7 · Desviación de la tendencia (vida media)")
        iu, uu = _sub(b.U)
        fu = pd.to_datetime(b.fechas_U)[iu]
        fig7 = go.Figure()
        fig7.add_trace(go.Scatter(x=fu, y=uu, line=dict(color="darkgreen", width=1),
                                  name="ln S − tendencia"))
        fig7.add_hline(y=0.0, line=dict(color="grey", dash="dash"))
        fig7.update_layout(height=320, yaxis_title="desviación (log)", margin=dict(t=20),
                           legend=dict(orientation="h", y=1.02))
        st.plotly_chart(fig7, use_container_width=True)
        st.markdown(
            f"**Qué muestra.** La desviación del log-precio respecto a su tendencia de largo plazo. "
            f"Si revirtiera rápido cruzaría el cero con frecuencia; aquí deambula durante años "
            f"(**vida media = {c.vida_media_anios:.1f} años**, ADF p={c.adf_pvalue:.2f}). Con vida "
            "media mayor que el horizonte, la reversión es irrelevante a 3 años: el dato confirma "
            "el veredicto, no lo contradice.")

    # ===================================================================== #
    # 8) distribucion terminal
    # ===================================================================== #
    st.subheader(f"8 · Distribución del precio a {H:.0f} años")
    ST = S[:, -1]
    fig8 = go.Figure()
    fig8.add_trace(go.Histogram(x=ST, histnorm="probability density", nbinsx=100,
                                marker_color="steelblue", name="S_T"))
    for lab, val, col in [("P5", res["P5"], "grey"), ("mediana", res["mediana"], "navy"),
                          ("P95", res["P95"], "grey"), ("E[S]=S₀e^{rT}", res["centro_e^rT"], "crimson")]:
        fig8.add_vline(x=val, line=dict(color=col, dash="dash"), annotation_text=lab)
    fig8.update_layout(height=340, xaxis_title=f"precio a {H:.0f}a ({c.divisa})",
                       yaxis_title="densidad", margin=dict(t=20))
    st.plotly_chart(fig8, use_container_width=True)
    st.markdown(
        "**Qué muestra.** La distribución completa del precio al final del horizonte. La **cola "
        "derecha larga** (lognormal) es la que arrastra la media por encima de la mediana. La "
        "distancia entre P5 y P95 es tu rango de riesgo a ese plazo; la línea roja es dónde está "
        "la media teórica, que debe coincidir con la capitalización libre de riesgo (ver validación).")

    # ----------------------- validacion ---------------------------------- #
    with st.expander("Validación y calibración (detalle)"):
        st.dataframe(pd.DataFrame({
            "parámetro": ["histórico", "divisa", "σ (modo)", "λ saltos/año", "μ_J", "σ_J",
                          "varianza de salto", "tendencia log anual b",
                          "ADF p-valor", "VR(252)", "vida media reversión",
                          "martingala E[S_T]/S₀ vs e^{rT}"],
            "valor": [f"{c.fecha_ini} → {c.fecha_fin} ({c.n_obs} obs)", c.divisa,
                      f"{c.sigma:.1%} ({c.sigma_mode})", f"{c.lam:.1f}", f"{c.mu_J:.4f}",
                      f"{c.sigma_J:.4f}", f"{c.frac_var_salto:.0%}", f"{c.b_trend_anual:.3f}",
                      f"{c.adf_pvalue:.3f}", f"{c.vr_252:.2f}", f"{c.vida_media_anios:.1f} a",
                      f"{mart['E[S_T]/S0_emp']:.4f} / {mart['e^{rT}']:.4f} (err {mart['error_rel']:.2%})"],
        }), hide_index=True, use_container_width=True)
else:
    st.info("Configura los parámetros y pulsa **Calcular / recalibrar**.")
