"""
Cono PREDICTIVO a 3 anios  —  app Streamlit (medida fisica P).
Histórico + cono, una gráfica por parámetro, todas las trayectorias, filtro de
precio y laboratorio de sensibilidad con explicación económica.

Ejecutar:
    pip install -r requirements.txt
    streamlit run app.py
Mantener app.py y cono_riesgo_3y.py en la MISMA carpeta.
"""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy import stats

from cono_riesgo_3y import (
    analizar, simular_cono_params, validar_centro, fan, resumen,
    tasa_libre_riesgo_usd,
)

st.set_page_config(page_title="Cono predictivo 3Y", layout="wide")
st.title("Cono predictivo a 3 años")
st.caption("Merton en medida física · el centro del cono es el RETORNO TOTAL ESPERADO "
           "μ = r + β·ERP (supuesto, no calibrado); la anchura la ponen la volatilidad y "
           "los saltos. Es una distribución predictiva CONDICIONAL a la ERP que elijas.")


# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=True)
def _analisis(ticker, sigma_mode, ventana, ewma):
    return analizar(ticker, sigma_mode=sigma_mode, ventana_anios=ventana, ewma_lambda=ewma)

@st.cache_data(show_spinner=False)
def _rate_usd(H):
    return tasa_libre_riesgo_usd(H)

@st.cache_data(show_spinner=False)
def _sim(S0, sigma, lam, muJ, sigJ, mu, H, n_paths, seed):
    return simular_cono_params(S0, sigma, lam, muJ, sigJ, mu, H, n_paths, seed)

def _sub(x, n=3500):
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
    st.subheader("Localización — SUPUESTO")
    erp = st.slider("ERP — prima de riesgo de la renta variable", 0.00, 0.10, 0.05, 0.005,
                    help="El parámetro que DOMINA el cono a 3 años. No se calibra de los "
                         "datos (inestimable): se supone. μ = r + β·ERP.")
    st.subheader("Volatilidad de difusión")
    sigma_mode = st.radio("Recencia de σ", ["ventana", "ewma", "completa"], index=0)
    ventana = st.slider("Ventana (años)", 2.0, 15.0, 7.0, 1.0, disabled=(sigma_mode != "ventana"))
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
    b = st.session_state["bundle"]; c = b.calib
    N = int(H * 252)

    r_usd = _rate_usd(H)
    if c.divisa == "USD":
        r = st.number_input("r (tasa libre de riesgo)", value=round(r_usd, 4), step=0.0025, format="%.4f")
    else:
        st.warning(f"Divisa del activo: **{c.divisa}**. Tasa autorrellenada USD ({r_usd:.2%}); "
                   f"ajústala a la tasa libre de riesgo en {c.divisa}.")
        r = st.number_input(f"r en {c.divisa}", value=round(r_usd, 4), step=0.0025, format="%.4f")

    # --- deriva física: CENTRO = retorno total esperado -------------------- #
    mu = r + c.beta * erp
    bse = "n/d" if np.isnan(c.beta_se) else f"{c.beta_se:.2f}"
    st.info(f"β = **{c.beta:.2f}** (± {bse}, vs {c.indice}, estimada) · "
            f"ERP = **{erp:.1%}** (supuesto) · "
            f"**μ esperado = r + β·ERP = {mu:.2%}/año** → E[S_T] = S₀·e^(μT). "
            f"Sin restar dividendo: la serie ajustada ya es de retorno total.")

    S = _sim(c.S0, c.sigma, c.lam, c.mu_J, c.sigma_J, mu, H, int(n_paths), int(seed))
    res = resumen(S, c, mu, H); mart = validar_centro(S, c, mu, H)
    fechas = pd.to_datetime(b.fechas)
    fut = pd.bdate_range(start=fechas[-1], periods=N + 1)

    # ===================================================================== #
    st.subheader("1 · Precio histórico + cono predictivo")
    corte = fechas[-1] - pd.DateOffset(years=int(hist_anios))
    mh = fechas >= corte
    _, q = fan(S, H)
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=fechas[mh], y=b.precios[mh], line=dict(color="black", width=1.2), name="histórico"))
    fig1.add_trace(go.Scatter(x=np.r_[fut, fut[::-1]], y=np.r_[q[95], q[5][::-1]], fill="toself",
                              fillcolor="rgba(70,130,180,0.12)", line=dict(width=0), name="P5–P95", hoverinfo="skip"))
    fig1.add_trace(go.Scatter(x=np.r_[fut, fut[::-1]], y=np.r_[q[75], q[25][::-1]], fill="toself",
                              fillcolor="rgba(70,130,180,0.28)", line=dict(width=0), name="P25–P75", hoverinfo="skip"))
    fig1.add_trace(go.Scatter(x=fut, y=q[50], line=dict(color="navy", width=2), name="mediana"))
    fig1.add_trace(go.Scatter(x=fut, y=c.S0 * np.exp(mu * np.linspace(0, H, N + 1)),
                              line=dict(color="crimson", dash="dash", width=1.5), name="media esperada e^(μt)"))
    fig1.add_vline(x=fechas[-1], line=dict(color="grey", dash="dot", width=1))
    fig1.update_layout(height=500, yaxis_title=f"precio total-return ({c.divisa})", legend=dict(orientation="h", y=1.02), margin=dict(t=30))
    st.plotly_chart(fig1, use_container_width=True)
    st.markdown(
        f"**Cómo leerla.** Línea negra = precio real (ajustado); a la derecha de la línea de puntos "
        f"(hoy, {c.fecha_fin}) empieza la simulación. Banda clara = 90% de escenarios, oscura = 50% central. "
        "La media crece al **retorno total esperado μ = r + β·ERP**; la mediana queda por debajo porque la "
        "asimetría lognormal y los saltos (μ_J<0) desplazan la masa. Es una distribución predictiva, no un "
        "cono de valor justo: su centro depende por completo de la ERP que supongas.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("S₀", f"{c.S0:,.2f}")
    k2.metric(f"Mediana {H:.0f}a", f"{res['mediana']:,.2f}", f"{100*(res['mediana']/c.S0-1):+.1f}%")
    k3.metric("Prob. pérdida nominal", f"{res['prob_perdida_nominal']:.0%}")
    k4.metric("σ difusión (anual)", f"{c.sigma:.1%}")

    # ===================================================================== #
    # 1b · SENSIBILIDAD A LA ERP  (la incertidumbre que domina, visible)
    # ===================================================================== #
    st.subheader("1b · Sensibilidad a la ERP — el centro es un supuesto")
    figS = go.Figure()
    med_por_erp = {}
    for e, col in [(0.03, "seagreen"), (0.05, "navy"), (0.07, "firebrick")]:
        mu_e = r + c.beta * e
        Se = _sim(c.S0, c.sigma, c.lam, c.mu_J, c.sigma_J, mu_e, H, 5000, int(seed))
        _, qe = fan(Se, H)
        med_por_erp[e] = qe[50][-1]
        figS.add_trace(go.Scatter(x=fut, y=qe[50], line=dict(color=col, width=2),
                                  name=f"ERP {e:.0%} (μ={mu_e:.1%})"))
    figS.update_layout(height=320, yaxis_title=f"mediana ({c.divisa})", margin=dict(t=20),
                       legend=dict(orientation="h", y=1.02))
    st.plotly_chart(figS, use_container_width=True)
    spread = (med_por_erp[0.07] / med_por_erp[0.03] - 1) * 100
    st.markdown(
        f"**Qué muestra.** La misma forma calibrada, centrada en tres ERP distintas. A {H:.0f} años, pasar de "
        f"3% a 7% mueve la mediana terminal **{spread:+.0f}%** — más que casi toda la estructura de saltos que "
        "calibras. Mostrar un único cono escondería que el resultado cuelga de un número que no se mide: se elige.")

    st.divider(); st.header("Cada parámetro, en una gráfica")

    # 2 · sigma rolling
    st.subheader("2 · σ — volatilidad de difusión")
    idx, rv = _sub(b.roll_vol); rf = pd.to_datetime(b.roll_fechas)[idx]
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=rf, y=rv, line=dict(color="teal", width=1), name="vol realizada 63d"))
    fig2.add_hline(y=c.sigma, line=dict(color="crimson", dash="dash"), annotation_text=f"σ usada = {c.sigma:.1%} ({c.sigma_mode})")
    fig2.update_layout(height=300, yaxis_title="vol anual", margin=dict(t=20), legend=dict(orientation="h", y=1.02))
    st.plotly_chart(fig2, use_container_width=True)
    st.markdown("**Qué muestra.** Vol realizada móvil (63 sesiones) en toda la historia; la línea roja es la σ de la "
                "simulación según la recencia elegida. Si la roja está por encima del nivel reciente, metes vol de regímenes viejos.")

    # 3 y 4 · saltos
    cL, cR = st.columns(2)
    with cL:
        st.subheader("3 · Saltos — detección (λ)")
        cm = ~b.mask_salto; ic, rc = _sub(b.ret[cm]); fc = pd.to_datetime(b.fechas_ret[cm])[ic]
        fj = pd.to_datetime(b.fechas_ret[b.mask_salto])
        fig3 = go.Figure()
        fig3.add_trace(go.Scattergl(x=fc, y=rc, mode="markers", marker=dict(color="lightgrey", size=2), name="difusión"))
        fig3.add_trace(go.Scattergl(x=fj, y=b.jump_sizes, mode="markers", marker=dict(color="crimson", size=5), name="saltos"))
        fig3.update_layout(height=300, yaxis_title="retorno log diario", margin=dict(t=20), legend=dict(orientation="h", y=1.02))
        st.plotly_chart(fig3, use_container_width=True)
        st.markdown(f"**Qué muestra.** Cada punto, un retorno diario; en rojo los **saltos** (umbral 4σ robustas): "
                    f"{len(b.jump_sizes)} en {c.n_obs} sesiones → **λ = {c.lam:.1f}/año**. Se agrupan en crisis.")
    with cR:
        st.subheader("4 · Saltos — tamaño (μ_J, σ_J)")
        fig4 = go.Figure()
        fig4.add_trace(go.Histogram(x=b.jump_sizes, histnorm="probability density", nbinsx=40, marker_color="salmon", name="saltos"))
        xs = np.linspace(b.jump_sizes.min(), b.jump_sizes.max(), 200)
        fig4.add_trace(go.Scatter(x=xs, y=stats.norm.pdf(xs, c.mu_J, c.sigma_J), line=dict(color="navy"), name="N(μ_J,σ_J)"))
        fig4.update_layout(height=300, xaxis_title="tamaño del salto (log)", margin=dict(t=20), legend=dict(orientation="h", y=1.02))
        st.plotly_chart(fig4, use_container_width=True)
        st.markdown(f"**Qué muestra.** Tamaños de salto vs la normal ajustada. **μ_J = {c.mu_J:.3f}** (negativo = sorpresas "
                    f"a la baja) y **σ_J = {c.sigma_J:.3f}** (su dispersión).")

    # 5 · distribucion diaria
    st.subheader("5 · Distribución diaria vs normal")
    lo, hi = np.percentile(b.ret, [0.3, 99.7])
    fig5 = go.Figure()
    fig5.add_trace(go.Histogram(x=b.ret, histnorm="probability density", nbinsx=120, marker_color="steelblue", name="reales"))
    xs = np.linspace(lo, hi, 300)
    fig5.add_trace(go.Scatter(x=xs, y=stats.norm.pdf(xs, b.ret.mean(), c.sigma/np.sqrt(252)),
                              line=dict(color="crimson", width=2), name="normal solo-difusión"))
    fig5.update_layout(height=320, xaxis_range=[lo, hi], xaxis_title="retorno log diario", yaxis_title="densidad",
                       margin=dict(t=20), legend=dict(orientation="h", y=1.02))
    st.plotly_chart(fig5, use_container_width=True)
    st.markdown(f"**Qué muestra.** Pico más alto y **colas más gruesas** que la normal: es el componente de saltos "
                f"(**{c.frac_var_salto:.0%} de la varianza**). Un gaussiano puro subestimaría los extremos.")

    # 6 y 7 · reversion
    cL2, cR2 = st.columns(2)
    with cL2:
        st.subheader("6 · Variance Ratio")
        fig6 = go.Figure()
        fig6.add_trace(go.Scatter(x=b.vr_qs, y=b.vr_vals, mode="lines+markers", line=dict(color="purple"), name="VR(q)"))
        fig6.add_hline(y=1.0, line=dict(color="grey", dash="dash"), annotation_text="paseo aleatorio")
        fig6.update_layout(height=300, xaxis_title="horizonte q (días)", yaxis_title="VR(q)", margin=dict(t=20), legend=dict(orientation="h", y=1.02))
        st.plotly_chart(fig6, use_container_width=True)
        st.markdown("**Qué muestra.** VR≈1 paseo aleatorio, <1 reversión, >1 momento. Pegada a 1 → **no hay reversión del nivel** que explotar.")
    with cR2:
        st.subheader("7 · Desviación de la tendencia")
        iu, uu = _sub(b.U); fu = pd.to_datetime(b.fechas_U)[iu]
        fig7 = go.Figure()
        fig7.add_trace(go.Scatter(x=fu, y=uu, line=dict(color="darkgreen", width=1), name="ln S − tendencia"))
        fig7.add_hline(y=0.0, line=dict(color="grey", dash="dash"))
        fig7.update_layout(height=300, yaxis_title="desviación (log)", margin=dict(t=20), legend=dict(orientation="h", y=1.02))
        st.plotly_chart(fig7, use_container_width=True)
        st.markdown(f"**Qué muestra.** Deambula años sin cruzar cero (**vida media {c.vida_media_anios:.1f}a**, ADF p={c.adf_pvalue:.2f}) "
                    "> horizonte → reversión irrelevante a 3a. Justifica la ausencia de O-U en el nivel.")

    # 8 · terminal
    st.subheader(f"8 · Distribución del precio a {H:.0f} años")
    ST = S[:, -1]
    fig8 = go.Figure()
    fig8.add_trace(go.Histogram(x=ST, histnorm="probability density", nbinsx=100, marker_color="steelblue", name="S_T"))
    for lab, val, col in [("P5", res["P5"], "grey"), ("mediana", res["mediana"], "navy"),
                          ("P95", res["P95"], "grey"), ("media esperada", res["centro_esperado"], "crimson")]:
        fig8.add_vline(x=val, line=dict(color=col, dash="dash"), annotation_text=lab)
    fig8.update_layout(height=320, xaxis_title=f"precio a {H:.0f}a ({c.divisa})", yaxis_title="densidad", margin=dict(t=20))
    st.plotly_chart(fig8, use_container_width=True)
    st.markdown("**Qué muestra.** Distribución completa a horizonte. La cola derecha (lognormal) arrastra la media sobre la mediana; "
                "P5–P95 es tu rango; la línea roja es la media teórica S₀·e^(μT) (= retorno total esperado supuesto).")

    st.divider(); st.header("Explorar las simulaciones")

    # ===================================================================== #
    # 9 · todas las trayectorias
    # ===================================================================== #
    st.subheader("9 · Todas las trayectorias a futuro")
    n_show = st.slider("Trayectorias a mostrar", 100, min(2000, int(n_paths)), min(1000, int(n_paths)), 100)
    rng_disp = np.random.default_rng(1)
    sel = rng_disp.choice(S.shape[0], size=int(n_show), replace=False)
    stride = max(1, N // 250)
    tcol = fut[::stride]; tlist = list(tcol)
    xs_sp, ys_sp = [], []
    for i in sel:
        xs_sp.extend(tlist); xs_sp.append(None)
        ys_sp.extend(S[i, ::stride].tolist()); ys_sp.append(None)
    fig9 = go.Figure()
    fig9.add_trace(go.Scattergl(x=xs_sp, y=ys_sp, mode="lines",
                                line=dict(color="rgba(70,130,180,0.18)", width=0.5),
                                name=f"{n_show} trayectorias", hoverinfo="skip"))
    fig9.add_trace(go.Scatter(x=fut, y=q[50], line=dict(color="navy", width=2), name="mediana"))
    fig9.add_trace(go.Scatter(x=fut, y=q[5], line=dict(color="grey", width=1, dash="dot"), name="P5"))
    fig9.add_trace(go.Scatter(x=fut, y=q[95], line=dict(color="grey", width=1, dash="dot"), name="P95"))
    fig9.update_layout(height=480, yaxis_title=f"precio ({c.divisa})", margin=dict(t=20), legend=dict(orientation="h", y=1.02))
    st.plotly_chart(fig9, use_container_width=True)
    st.markdown("**Qué muestra.** Cada hilo es un futuro posible generado por el modelo. El ojo no puede seguir miles de líneas: "
                "la nube sirve para la intuición (dispersión, trayectorias que se disparan o colapsan), pero la lectura rigurosa "
                "son los **percentiles** (mediana y P5/P95 superpuestos). Sirven lo mismo que el cono, solo que aquí ves el detalle.")

    # ===================================================================== #
    # 10 · filtro de precio
    # ===================================================================== #
    st.subheader("10 · Filtro de precio — probabilidades a una fecha")
    cfa, cfb = st.columns([1, 1])
    with cfa:
        hz = st.slider("Fecha de consulta (años desde hoy)", 0.25, float(H), min(1.0, float(H)), 0.25)
    idx_h = int(round(hz / H * N))
    St = S[:, idx_h]; fecha_h = fut[min(idx_h, len(fut) - 1)].date()
    with cfb:
        lo_s, hi_s = float(np.percentile(St, 1)), float(np.percentile(St, 99))
        X = st.slider(f"Nivel de precio ({c.divisa})", round(lo_s, 2), round(hi_s, 2),
                      round(float(np.median(St)), 2))
    p_below = float((St <= X).mean())
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Fecha ≈ {fecha_h}", f"{hz:.2f} a")
    m2.metric("Mediana a esa fecha", f"{np.median(St):,.2f}")
    m3.metric(f"P(precio ≤ {X:g})", f"{p_below:.1%}")
    m4.metric(f"P(precio > {X:g})", f"{1 - p_below:.1%}")
    figf = go.Figure()
    figf.add_trace(go.Histogram(x=St, histnorm="probability density", nbinsx=90, marker_color="steelblue", name="precio"))
    figf.add_vline(x=X, line=dict(color="crimson", width=2), annotation_text=f"{X:g}")
    figf.update_layout(height=320, xaxis_title=f"precio a {hz:.2f}a ({c.divisa})", yaxis_title="densidad", margin=dict(t=20))
    st.plotly_chart(figf, use_container_width=True)
    st.markdown("**Cómo usarla.** Mueve la **fecha** y el **nivel de precio**: la app te da la probabilidad de que el precio "
                "esté por debajo o por encima de ese nivel en esa fecha, según las simulaciones. Recuerda: estas probabilidades "
                "heredan el supuesto de ERP del cono principal.")

    # ===================================================================== #
    # 11 · laboratorio de sensibilidad + explicacion economica
    # ===================================================================== #
    st.divider(); st.header("11 · Laboratorio: qué significa cada parámetro y cómo mueve el precio")
    st.caption("Mueve un parámetro y compara el cono resultante (línea) con el calibrado (banda gris). "
               "Cada valor lleva su lectura económica.")

    lab_paths = 5000
    cPa, cPb = st.columns(2)
    with cPa:
        sig_o = st.slider("σ — volatilidad de difusión", 0.05, 1.0, float(round(c.sigma, 3)), 0.01)
        st.caption("**Económico:** incertidumbre ordinaria del mercado (el ruido continuo). "
                   "↑σ ensancha el cono (más riesgo) y **baja la mediana**: el término −½σ² es el lastre de la "
                   "volatilidad sobre el crecimiento compuesto. La media se mantiene en e^(μT); lo que cae es el escenario típico.")
        lam_o = st.slider("λ — saltos por año", 0.0, 30.0, float(round(c.lam, 1)), 0.5)
        st.caption("**Económico:** frecuencia de shocks (noticias, resultados, crisis). "
                   "↑λ engorda las colas; con μ_J negativo, más saltos **arrastran la mediana a la baja** "
                   "(compensador −λk̄) y aumentan la probabilidad de caídas bruscas.")
        erp_o = st.slider("ERP — prima de riesgo (mueve el CENTRO)", 0.0, 0.12, float(round(erp, 4)), 0.0025)
        st.caption("**Económico:** el parámetro DOMINANTE a 3 años y el único no calibrado. "
                   "μ = r + β·ERP **sube o baja todo el cono**. No es una vista sobre esta acción concreta: es la "
                   "prima que el mercado paga por el riesgo de renta variable, escalada por la β del nombre.")
    with cPb:
        muJ_o = st.slider("μ_J — tamaño medio del salto", -0.10, 0.10, float(round(c.mu_J, 4)), 0.005)
        st.caption("**Económico:** dirección típica de las sorpresas. Negativo = sesgo bajista (crash risk, normal en equity). "
                   "↓μ_J acentúa la **asimetría negativa**: cola izquierda más gruesa, mediana más baja.")
        sigJ_o = st.slider("σ_J — dispersión del salto", 0.0, 0.30, float(round(c.sigma_J, 3)), 0.005)
        st.caption("**Económico:** cuán grandes e impredecibles son los shocks. ↑σ_J engorda **ambas colas** "
                   "y sube la curtosis: más peso a los eventos extremos en los dos sentidos.")
        st.caption("— Reinicia moviendo los deslizadores a los valores calibrados "
                   f"(σ={c.sigma:.3f}, λ={c.lam:.1f}, μ_J={c.mu_J:.4f}, σ_J={c.sigma_J:.3f}, ERP={erp:.3f}).")

    mu_o = r + c.beta * erp_o
    S2 = _sim(c.S0, sig_o, lam_o, muJ_o, sigJ_o, mu_o, H, lab_paths, int(seed))
    _, q2 = fan(S2, H)
    figL = go.Figure()
    figL.add_trace(go.Scatter(x=np.r_[fut, fut[::-1]], y=np.r_[q[95], q[5][::-1]], fill="toself",
                              fillcolor="rgba(150,150,150,0.18)", line=dict(width=0), name="calibrado P5–P95", hoverinfo="skip"))
    figL.add_trace(go.Scatter(x=fut, y=q[50], line=dict(color="grey", width=1.5, dash="dot"), name="mediana calibrada"))
    figL.add_trace(go.Scatter(x=np.r_[fut, fut[::-1]], y=np.r_[q2[95], q2[5][::-1]], fill="toself",
                              fillcolor="rgba(200,70,70,0.15)", line=dict(width=0), name="modificado P5–P95", hoverinfo="skip"))
    figL.add_trace(go.Scatter(x=fut, y=q2[50], line=dict(color="crimson", width=2), name="mediana modificada"))
    figL.update_layout(height=460, yaxis_title=f"precio ({c.divisa})", margin=dict(t=20), legend=dict(orientation="h", y=1.02))
    st.plotly_chart(figL, use_container_width=True)
    r2 = resumen(S2, c, mu_o, H)
    d1, d2, d3 = st.columns(3)
    d1.metric("Mediana (mod.)", f"{r2['mediana']:,.2f}", f"{100*(r2['mediana']/res['mediana']-1):+.1f}% vs calibrado")
    d2.metric("P5 (mod.)", f"{r2['P5']:,.2f}", f"{100*(r2['P5']/res['P5']-1):+.1f}%")
    d3.metric("P95 (mod.)", f"{r2['P95']:,.2f}", f"{100*(r2['P95']/res['P95']-1):+.1f}%")

    with st.expander("Validación y calibración (detalle)"):
        st.dataframe(pd.DataFrame({
            "parámetro": ["histórico", "divisa", "β (vs índice)", "σ (modo)", "λ saltos/año", "μ_J", "σ_J",
                          "varianza de salto", "tendencia log anual", "ADF p", "VR(252)", "vida media",
                          "μ esperado (r+β·ERP)", "centro E[S_T]/S₀ vs e^{μT}"],
            "valor": [f"{c.fecha_ini} → {c.fecha_fin} ({c.n_obs})", c.divisa, f"{c.beta:.2f} ({c.indice})",
                      f"{c.sigma:.1%} ({c.sigma_mode})", f"{c.lam:.1f}", f"{c.mu_J:.4f}", f"{c.sigma_J:.4f}",
                      f"{c.frac_var_salto:.0%}", f"{c.b_trend_anual:.3f}", f"{c.adf_pvalue:.3f}", f"{c.vr_252:.2f}",
                      f"{c.vida_media_anios:.1f} a", f"{mu:.2%}",
                      f"{mart['E[S_T]/S0_emp']:.4f} / {mart['e^{muT}']:.4f} (err {mart['error_rel']:.2%})"],
        }), hide_index=True, use_container_width=True)

    st.caption("⚠️ Distribución predictiva CONDICIONAL al supuesto de ERP. La forma (σ, saltos, β) está calibrada "
               "y es validable a corto plazo; la localización a 3 años no se valida contra nada — descansa en la ERP. "
               "El ~80% de la variación del resultado vive en ese único deslizador.")
else:
    st.info("Configura los parámetros y pulsa **Calcular / recalibrar**.")
