"""
Cono PREDICTIVO a 3 anios para cualquier accion  —  Merton en medida FISICA (P).
Nucleo reutilizable (lo consume app.py / Streamlit).

Proposito: distribucion predictiva del RETORNO TOTAL, condicional a la ERP.
  - Descarga maximo historico de precio AJUSTADO (Yahoo) -> serie de retorno total.
  - FORMA (sigma, saltos, beta) se CALIBRA; LOCALIZACION (mu) no:
       mu = r + beta_adj * ERP   (sin restar dividendo: serie ajustada = retorno total).
       drift = mu - ½sigma² - lam·k̄,  =>  E[S_T] = S0·e^{mu·T}, saltos direccionales.
  - beta_adj: beta OLS ENCOGIDA. Default Blume (0.67·beta+0.33), que corrige la
    reversion out-of-sample de beta hacia 1 (= 'adjusted beta' de Bloomberg).
    Vasicek disponible pero infra-encoge con SE in-sample pequeno (ver nota).
  - ERP: por defecto la IMPLICITA forward, resuelta de payout+crecimiento+rf
    (market-neutral, auditable). La historica/encuesta son contraste, no input.
  - Sin reversion del nivel para nombres individuales (ADF/VR/vida-media).
"""
from __future__ import annotations
from dataclasses import dataclass
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.tsa.stattools import adfuller

TD = 252
DT = 1.0 / TD

INDICE_POR_DIVISA = {"USD": "^GSPC", "EUR": "^STOXX50E", "GBP": "^FTSE",
                     "JPY": "^N225", "CHF": "^SSMI", "CAD": "^GSPTSE",
                     "HKD": "^HSI", "AUD": "^AXJO"}


# --------------------------------------------------------------------------- #
# Datos
# --------------------------------------------------------------------------- #
def descargar(ticker: str) -> pd.Series:
    df = yf.download(ticker, period="max", interval="1d", progress=False, auto_adjust=True)
    if df is None or len(df) == 0:
        raise ValueError(f"Sin datos para '{ticker}'")
    px = df["Close"]
    if isinstance(px, pd.DataFrame):
        px = px.iloc[:, 0]
    px = px.dropna()
    if len(px) < 252:
        raise ValueError(f"Historico insuficiente para '{ticker}' ({len(px)} obs)")
    return px


def detectar_divisa(ticker: str) -> str:
    try:
        cur = yf.Ticker(ticker).fast_info.get("currency")
        if cur:
            return "GBP" if cur == "GBp" else cur
    except Exception:
        pass
    return "USD"


def tasa_libre_riesgo_usd(horizonte_anios: float = 3.0) -> float:
    try:
        irx = yf.download("^IRX", period="5d", progress=False)["Close"].dropna().iloc[-1]
        tnx = yf.download("^TNX", period="5d", progress=False)["Close"].dropna().iloc[-1]
        irx = float(np.ravel(irx)[0]) / 100.0
        tnx = float(np.ravel(tnx)[0]) / 100.0
        w = (horizonte_anios - 0.25) / (10.0 - 0.25)
        return float(irx + w * (tnx - irx))
    except Exception:
        return 0.04


# --------------------------------------------------------------------------- #
# Beta (CAPM) + encogido
# --------------------------------------------------------------------------- #
def estimar_beta(px: pd.Series, divisa: str):
    """Beta OLS de retornos diarios vs el indice de la divisa. Devuelve (beta, se, indice)."""
    idx_tkr = INDICE_POR_DIVISA.get(divisa, "^GSPC")
    try:
        ix = yf.download(idx_tkr, period="max", interval="1d", progress=False, auto_adjust=True)["Close"]
        if isinstance(ix, pd.DataFrame):
            ix = ix.iloc[:, 0]
        rs = np.log(px / px.shift(1)); rm = np.log(ix / ix.shift(1))
        d = pd.concat([rs, rm], axis=1).dropna()
        a, m = d.iloc[:, 0].values, d.iloc[:, 1].values
        beta = float(np.cov(a, m, ddof=1)[0, 1] / np.var(m, ddof=1))
        resid = a - beta * m
        se = float(np.sqrt(np.var(resid, ddof=2) / (np.var(m, ddof=1) * len(m))))
        return beta, se, idx_tkr
    except Exception:
        return 1.0, float("nan"), idx_tkr


def beta_ajustada(beta: float, se: float = float("nan"),
                  metodo: str = "blume", prior_mean: float = 1.0, prior_sd: float = 0.35):
    """Encogimiento de beta hacia prior_mean (normalmente 1).
    - 'blume' (default): 0.67*beta + 0.33*prior_mean. Corrige la deriva out-of-sample de
      beta; es el 'adjusted beta' estandar. No depende del SE (robusto).
    - 'vasicek': Bayesiano, pondera por precision. OJO: con SE in-sample pequeno apenas
      encoge; usar solo con un prior_sd que refleje de verdad la dispersion transversal."""
    if metodo == "vasicek" and se == se and se > 0:   # se==se filtra NaN
        w = prior_sd**2 / (prior_sd**2 + se**2)
        return float(w * beta + (1 - w) * prior_mean)
    return float(0.67 * beta + 0.33 * prior_mean)


# --------------------------------------------------------------------------- #
# ERP implicita (forward, market-neutral) — modelo a dos etapas, se despeja la TIR
# --------------------------------------------------------------------------- #
def erp_implicita(payout_yield: float, growth5: float, rf: float, years: int = 5) -> float:
    """Resuelve k tal que el nivel del indice (normalizado a 1) iguala el VP de sus flujos:
    payout crece a growth5 durante `years`, luego a perpetuidad al rf (terminal).
    ERP = k - rf. Es la cifra que un HF usa como ancla: forward y auditable."""
    g, gt, cf0 = growth5, rf, payout_yield
    def precio(k):
        pv = sum(cf0 * (1 + g) ** t / (1 + k) ** t for t in range(1, years + 1))
        cfN = cf0 * (1 + g) ** years
        term = cfN * (1 + gt) / ((k - gt) * (1 + k) ** years)
        return pv + term
    lo, hi = gt + 1e-4, 1.0
    for _ in range(200):                       # biseccion: precio decrece en k
        mid = 0.5 * (lo + hi)
        if precio(mid) > 1.0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi) - rf)


# --------------------------------------------------------------------------- #
def variance_ratio(r: np.ndarray, q: int) -> float:
    n = len(r); mu = r.mean()
    var1 = ((r - mu) ** 2).sum() / n
    agg = np.convolve(r, np.ones(q), "valid")
    m = q * (n - q + 1) * (1 - q / n)
    varq = ((agg - q * mu) ** 2).sum() / m
    return varq / var1


def _sigma_por_modo(r_clean, r_all, mask_clean, modo, ventana_anios, ewma_lambda):
    if modo == "completa":
        return r_clean.std(ddof=1) * np.sqrt(TD)
    if modo == "ventana":
        k = int(ventana_anios * TD)
        rc = r_all[-k:][mask_clean[-k:]]
        return rc.std(ddof=1) * np.sqrt(TD)
    if modo == "ewma":
        rc = r_all[mask_clean]
        var = rc[0] ** 2
        for x in rc[1:]:
            var = ewma_lambda * var + (1 - ewma_lambda) * x ** 2
        return np.sqrt(var * TD)
    raise ValueError(f"sigma_mode desconocido: {modo}")


# --------------------------------------------------------------------------- #
@dataclass
class Calib:
    ticker: str; divisa: str; n_obs: int; fecha_ini: str; fecha_fin: str; S0: float
    sigma: float; sigma_mode: str
    lam: float; mu_J: float; sigma_J: float; frac_var_salto: float
    adf_pvalue: float; vr_252: float; vida_media_anios: float; nota_reversion: str
    a_trend: float; b_trend_anual: float
    beta_raw: float; beta_se: float; beta_adj: float; beta_metodo: str; indice: str


@dataclass
class Bundle:
    calib: Calib
    fechas: pd.DatetimeIndex
    precios: np.ndarray
    fechas_ret: pd.DatetimeIndex
    ret: np.ndarray
    mask_salto: np.ndarray
    roll_fechas: pd.DatetimeIndex
    roll_vol: np.ndarray
    vr_qs: list
    vr_vals: list
    fechas_U: pd.DatetimeIndex
    U: np.ndarray
    jump_sizes: np.ndarray


def analizar(ticker: str, sigma_mode: str = "ventana", ventana_anios: float = 7.0,
             ewma_lambda: float = 0.97, beta_metodo: str = "blume") -> Bundle:
    px = descargar(ticker)
    divisa = detectar_divisa(ticker)
    beta_raw, beta_se, indice = estimar_beta(px, divisa)
    beta_adj = beta_ajustada(beta_raw, beta_se, metodo=beta_metodo)
    fechas = px.index
    P = px.values.astype(float)
    X = np.log(P); n = len(X)
    r = np.diff(X); fechas_ret = fechas[1:]

    sd_rob = 1.4826 * np.median(np.abs(r - np.median(r)))
    mask_salto = np.abs(r - np.median(r)) > 4.0 * sd_rob
    mask_clean = ~mask_salto
    r_clean, r_jmp = r[mask_clean], r[mask_salto]

    sigma = _sigma_por_modo(r_clean, r, mask_clean, sigma_mode, ventana_anios, ewma_lambda)

    anios = n / TD
    lam = len(r_jmp) / anios
    mu_J = float(r_jmp.mean()) if len(r_jmp) else 0.0
    sigma_J = float(r_jmp.std(ddof=1)) if len(r_jmp) > 1 else 0.0
    var_tot = r.var(ddof=1) * TD
    frac = (lam * (mu_J**2 + sigma_J**2)) / var_tot if var_tot > 0 else 0.0

    adf_p = float(adfuller(X, maxlag=21, regression="ct", autolag=None)[1])
    t = np.arange(n) * DT
    A = np.vstack([np.ones(n), t]).T
    (a_tr, b_tr), *_ = np.linalg.lstsq(A, X, rcond=None)
    U = X - (a_tr + b_tr * t)
    phi = min(max(np.polyfit(U[:-1], U[1:], 1)[0], 1e-6), 0.999999)
    vm = float(np.log(2) / (-np.log(phi) / DT))
    qs = [2, 5, 10, 21, 63, 126, 252]
    vr_vals = [float(variance_ratio(r, q)) for q in qs]
    vr252 = vr_vals[-1]
    nota = ("reversion util a 3a (OU justificado)" if (adf_p < 0.05 and vm < 3)
            else f"sin reversion util (ADF p={adf_p:.2f}, vida media {vm:.1f}a) -> cono sin reversion")

    roll = pd.Series(r, index=fechas_ret).rolling(63).std() * np.sqrt(TD)
    roll = roll.dropna()

    calib = Calib(ticker, divisa, n, str(pd.Timestamp(fechas[0]).date()),
                  str(pd.Timestamp(fechas[-1]).date()), float(P[-1]),
                  float(sigma), sigma_mode, float(lam), mu_J, sigma_J, float(frac),
                  adf_p, vr252, vm, nota, float(a_tr), float(b_tr),
                  float(beta_raw), float(beta_se), float(beta_adj), beta_metodo, indice)

    return Bundle(calib, fechas, P, fechas_ret, r, mask_salto,
                  roll.index, roll.values, qs, vr_vals, fechas_ret, U, r_jmp)


def calibrar(ticker: str, **kw) -> Calib:
    return analizar(ticker, **kw).calib


# --------------------------------------------------------------------------- #
def simular_cono_params(S0: float, sigma: float, lam: float, mu_J: float, sigma_J: float,
                        mu: float, horizonte_anios: float = 3.0,
                        n_paths: int = 20000, seed: int = 0):
    """Motor Merton fisico. `mu` = retorno total esperado anual (CENTRO)."""
    rng = np.random.default_rng(seed)
    N = int(horizonte_anios * TD)
    kbar = np.exp(mu_J + 0.5 * sigma_J**2) - 1.0
    drift = mu - 0.5 * sigma**2 - lam * kbar
    sd = sigma * np.sqrt(DT)
    p_jump = min(lam * DT, 1.0)
    X = np.empty((n_paths, N + 1)); X[:, 0] = np.log(S0)
    for k in range(N):
        Z = rng.standard_normal(n_paths)
        B = (rng.random(n_paths) < p_jump).astype(float)
        Y = mu_J + sigma_J * rng.standard_normal(n_paths)
        X[:, k + 1] = X[:, k] + drift * DT + sd * Z + B * Y
    return np.exp(X)


def simular_cono(c: Calib, mu: float, horizonte_anios: float = 3.0,
                 n_paths: int = 20000, seed: int = 0):
    return simular_cono_params(c.S0, c.sigma, c.lam, c.mu_J, c.sigma_J, mu,
                               horizonte_anios, n_paths, seed)


def validar_centro(S, c: Calib, mu: float, H: float = 3.0):
    emp = float(S[:, -1].mean() / c.S0); teo = float(np.exp(mu * H))
    return {"E[S_T]/S0_emp": emp, "e^{muT}": teo, "error_rel": abs(emp - teo) / teo}


def fan(S, H=3.0, percentiles=(5, 25, 50, 75, 95)):
    N = S.shape[1] - 1
    t = np.linspace(0, H, N + 1)
    return t, {q: np.percentile(S, q, axis=0) for q in percentiles}


def resumen(S, c: Calib, mu: float, H=3.0):
    ST = S[:, -1]
    return {"S0": c.S0, "centro_esperado": c.S0 * np.exp(mu * H),
            "mediana": float(np.median(ST)),
            "P5": float(np.percentile(ST, 5)), "P25": float(np.percentile(ST, 25)),
            "P75": float(np.percentile(ST, 75)), "P95": float(np.percentile(ST, 95)),
            "prob_perdida_nominal": float((ST < c.S0).mean())}


if __name__ == "__main__":
    b = analizar("AAPL"); c = b.calib
    r = tasa_libre_riesgo_usd(3.0)
    erp = erp_implicita(payout_yield=0.035, growth5=0.09, rf=r)
    mu = r + c.beta_adj * erp
    print(f"beta_raw={c.beta_raw:.2f} -> beta_adj={c.beta_adj:.2f} ({c.beta_metodo})")
    print(f"rf={r:.2%}  ERP_impl={erp:.2%}  mu={mu:.2%}")
    print("centro:", validar_centro(simular_cono(c, mu), c, mu))
