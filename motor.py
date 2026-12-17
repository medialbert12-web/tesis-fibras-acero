"""
motor.py - Modelo final + problema inverso (algoritmo genetico y busqueda exhaustiva).
Lo usan 03_algoritmo_genetico.py y app_streamlit.py.
"""
import numpy as np
import pandas as pd

import sfrc

COLS_MEZCLA = ["fc", "c", "w", "sand", "ca", "ld"]   # entradas que da el usuario (ademas del MR requerido)


def entrenar_modelo(nombre="Gradient Boosting (monotono en Vf)", semilla=0):
    """Entrena el modelo elegido con TODA la base y devuelve un diccionario con lo necesario."""
    d = sfrc.cargar_datos()
    X, med = sfrc.matriz_X(d)
    y, g = d.y.values, d.art.values
    modelo = sfrc.fabrica_modelos(semilla=semilla)[nombre]().fit(X, y)

    # Margen de incertidumbre: cuantil 90 % del |residuo| de la validacion por articulo
    P = sfrc.prediccion_cv(sfrc.fabrica_modelos(semilla=semilla)[nombre], X, y, g, "articulo", 8, semilla)
    semi_ancho = float(np.quantile(np.abs(y - P), 0.90))

    rangos = {c: (float(d[c].min()), float(d[c].max())) for c in COLS_MEZCLA}
    return {"modelo": modelo, "medianas": med, "semi_ancho90": semi_ancho,
            "rangos": rangos, "n": len(d), "n_art": d.art.nunique(), "nombre": nombre}


def _fila(entrada, vf):
    """Arma el vector de entrada (en el orden de sfrc.FEATURES) para un Vf dado."""
    vf = np.atleast_1d(vf).astype(float)
    n = len(vf)
    f = {"fc": entrada["fc"], "vf": vf, "ld": entrada["ld"], "ri": vf * entrada["ld"],
         "c": entrada["c"], "w": entrada["w"], "wc": entrada["w"] / entrada["c"],
         "sand": entrada["sand"], "ca": entrada["ca"]}
    return np.column_stack([np.broadcast_to(f[c], n) for c in sfrc.FEATURES])


def predecir_mr(M, entrada, vf):
    return M["modelo"].predict(_fila(entrada, vf))


def advertencias(M, entrada, mr_req):
    av = []
    for c, (lo, hi) in M["rangos"].items():
        if not lo <= entrada[c] <= hi:
            av.append(f"{c} = {entrada[c]:g} fuera del rango de entrenamiento ({lo:g}-{hi:g}).")
    lo, hi = sfrc.DOMINIO["fc"]
    if not lo <= entrada["fc"] <= hi:
        av.append(f"f'c fuera del dominio de pavimentos ({lo}-{hi} MPa).")
    lo, hi = sfrc.DOMINIO["mr"]
    if not lo <= mr_req <= hi:
        av.append(f"MR requerido fuera del dominio de pavimentos ({lo}-{hi} MPa).")
    return av


# ----------------------------------------------------------------------------
# Busqueda exhaustiva (referencia)
# ----------------------------------------------------------------------------
def optimizar_malla(M, entrada, mr_req, delta=0.0, vf_max=1.0, paso=0.01):
    """Menor Vf de una malla que cumple MR_pred >= MR_req + delta. None si no se alcanza."""
    malla = np.round(np.arange(0, vf_max + 1e-9, paso), 6)
    pred = predecir_mr(M, entrada, malla)
    ok = np.where(pred >= mr_req + delta)[0]
    return None if len(ok) == 0 else float(malla[ok[0]])


# ----------------------------------------------------------------------------
# Algoritmo genetico (variable de decision: Vf)
# ----------------------------------------------------------------------------
def optimizar_ga(M, entrada, mr_req, delta=0.0, vf_max=1.0, pobl=40, gener=60,
                 p_cruce=0.9, p_mut=0.3, sigma=0.05, torneo=3, semilla=42, historial=False):
    """AG real-codificado: torneo, cruce aritmetico, mutacion gaussiana y elitismo.

    Aptitud (se minimiza):  Vf + 1000 * max(0, MR_req + delta - MR_pred)
    Casos limite: si sin fibra ya se cumple -> Vf = 0; si en vf_max no se cumple -> None.
    """
    rng = np.random.RandomState(semilla)
    meta = mr_req + delta
    if predecir_mr(M, entrada, 0.0)[0] >= meta:
        return (0.0, [0.0]) if historial else 0.0
    if predecir_mr(M, entrada, vf_max)[0] < meta:
        return (None, []) if historial else None

    def aptitud(v):
        return v + 1000.0 * np.maximum(0.0, meta - predecir_mr(M, entrada, v))

    P = rng.uniform(0, vf_max, pobl)
    P[0], P[1] = 0.0, vf_max                      # semillas en los extremos
    hist = []
    for _ in range(gener):
        f = aptitud(P)
        hist.append(float(P[np.argmin(f)]) if predecir_mr(M, entrada, P[np.argmin(f)])[0] >= meta else np.nan)
        elite = P[np.argmin(f)]
        hijos = []
        while len(hijos) < pobl - 1:
            i = rng.choice(pobl, torneo); j = rng.choice(pobl, torneo)
            pa, pb = P[i[np.argmin(f[i])]], P[j[np.argmin(f[j])]]
            if rng.rand() < p_cruce:
                al = rng.rand(); h = al * pa + (1 - al) * pb
            else:
                h = pa
            if rng.rand() < p_mut:
                h += rng.normal(0, sigma * vf_max)
            hijos.append(np.clip(h, 0, vf_max))
        P = np.array([elite] + hijos)
    f = aptitud(P); mejor = float(P[np.argmin(f)])
    if predecir_mr(M, entrada, mejor)[0] < meta:      # no factible
        mejor = None
    return (mejor, hist) if historial else mejor


def kg_m3(vf_pct):
    return vf_pct * sfrc.DENSIDAD_ACERO / 100.0
