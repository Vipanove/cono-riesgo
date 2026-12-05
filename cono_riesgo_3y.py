"""
Cono de riesgo a 3 anios para cualquier accion  —  Merton risk-neutral.
Nucleo reutilizable (lo consume app.py / Streamlit).

Proposito: DIMENSIONAR riesgo a 3 anios, no predecir retorno.
  - Descarga maximo historico de precio (Yahoo).
  - Difusion (sigma) con eleccion de RECENCIA; saltos (lam, mu_J, sigma_J) SIEMPRE
    sobre todo el historico (eventos raros -> mas datos mejor), §4.1.
  - Deriva NEUTRAL: m = r - ½sigma² - lam·k̄,  k̄ = e^{mu_J+½sigma_J²}-1  (§3.1),
    de modo que E[S_T] = S0·e^{rT}. r = tasa libre de riesgo de la DIVISA del activo.
  - Sin reversion del nivel para nombres individuales (ADF/VR/vida-media, §4.4);
    la diagnosis se reporta igual como lectura del nombre.

`analizar()` devuelve TODO lo necesario para graficar cada parametro (Bundle).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.tsa.stattools import adfuller

TD = 252
DT = 1.0 / TD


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


@dataclass
class Bundle:
    calib: Calib
    fechas: pd.DatetimeIndex          # fechas de precio
    precios: np.ndarray
    fechas_ret: pd.DatetimeIndex      # fechas de retornos (len-1)
    ret: np.ndarray                   # retornos log diarios
    mask_salto: np.ndarray            # bool: True = salto
    roll_fechas: pd.DatetimeIndex     # fechas de vol rolling
    roll_vol: np.ndarray              # vol realizada anualizada (63d)
    vr_qs: list                       # horizontes q
    vr_vals: list                     # VR(q)
    fechas_U: pd.DatetimeIndex        # fechas de la desviacion
    U: np.ndarray                     # desviacion respecto a tendencia (log)
    jump_sizes: np.ndarray            # tamanos de salto (log)


def analizar(ticker: str, sigma_mode: str = "ventana",
             ventana_anios: float = 7.0, ewma_lambda: float = 0.97) -> Bundle:
    px = descargar(ticker)
    divisa = detectar_divisa(ticker)
    fechas = px.index
    P = px.values.astype(float)
    X = np.log(P); n = len(X)
    r = np.diff(X); fechas_ret = fechas[1:]

    # saltos vs difusion (umbral robusto, §4.1)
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

    # diagnosis de reversion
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
            else f"sin reversion util (ADF p={adf_p:.2f}, vida media {vm:.1f}a) -> cono neutral")

    # vol realizada rolling (63d) para visualizar sigma y su regimen
    roll = pd.Series(r, index=fechas_ret).rolling(63).std() * np.sqrt(TD)
    roll = roll.dropna()

    calib = Calib(ticker, divisa, n, str(pd.Timestamp(fechas[0]).date()),
                  str(pd.Timestamp(fechas[-1]).date()), float(P[-1]),
                  float(sigma), sigma_mode, float(lam), mu_J, sigma_J, float(frac),
                  adf_p, vr252, vm, nota, float(a_tr), float(b_tr))

    return Bundle(calib, fechas, P, fechas_ret, r, mask_salto,
                  roll.index, roll.values, qs, vr_vals, fechas_ret, U, r_jmp)


def calibrar(ticker: str, sigma_mode="ventana", ventana_anios=7.0, ewma_lambda=0.97) -> Calib:
    return analizar(ticker, sigma_mode, ventana_anios, ewma_lambda).calib


# --------------------------------------------------------------------------- #
def simular_cono_params(S0: float, sigma: float, lam: float, mu_J: float, sigma_J: float,
                        r: float, horizonte_anios: float = 3.0,
                        n_paths: int = 20000, seed: int = 0):
    """Motor Merton risk-neutral con parametros sueltos (para el laboratorio de sensibilidad)."""
    rng = np.random.default_rng(seed)
    N = int(horizonte_anios * TD)
    kbar = np.exp(mu_J + 0.5 * sigma_J**2) - 1.0
    drift = r - 0.5 * sigma**2 - lam * kbar
    sd = sigma * np.sqrt(DT)
    p_jump = min(lam * DT, 1.0)
    X = np.empty((n_paths, N + 1)); X[:, 0] = np.log(S0)
    for k in range(N):
        Z = rng.standard_normal(n_paths)
        B = (rng.random(n_paths) < p_jump).astype(float)
        Y = mu_J + sigma_J * rng.standard_normal(n_paths)
        X[:, k + 1] = X[:, k] + drift * DT + sd * Z + B * Y
    return np.exp(X)


def simular_cono(c: Calib, r: float, horizonte_anios: float = 3.0,
                 n_paths: int = 20000, seed: int = 0):
    return simular_cono_params(c.S0, c.sigma, c.lam, c.mu_J, c.sigma_J, r,
                               horizonte_anios, n_paths, seed)


def validar_martingala(S, c: Calib, r: float, H: float = 3.0):
    emp = float(S[:, -1].mean() / c.S0); teo = float(np.exp(r * H))
    return {"E[S_T]/S0_emp": emp, "e^{rT}": teo, "error_rel": abs(emp - teo) / teo}


def fan(S, H=3.0, percentiles=(5, 25, 50, 75, 95)):
    N = S.shape[1] - 1
    t = np.linspace(0, H, N + 1)
    return t, {q: np.percentile(S, q, axis=0) for q in percentiles}


def resumen(S, c: Calib, r: float, H=3.0):
    ST = S[:, -1]
    return {"S0": c.S0, "centro_e^rT": c.S0 * np.exp(r * H),
            "mediana": float(np.median(ST)),
            "P5": float(np.percentile(ST, 5)), "P25": float(np.percentile(ST, 25)),
            "P75": float(np.percentile(ST, 75)), "P95": float(np.percentile(ST, 95)),
            "prob_perdida_nominal": float((ST < c.S0).mean())}


if __name__ == "__main__":
    b = analizar("AAPL", sigma_mode="ventana", ventana_anios=7)
    c = b.calib
    print(c)
    print("roll_vol pts:", len(b.roll_vol), "| VR:", list(zip(b.vr_qs, [round(v,2) for v in b.vr_vals])))
    print("saltos:", len(b.jump_sizes), "| hist pts:", len(b.precios))
