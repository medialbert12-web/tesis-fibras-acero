"""
sfrc.py - Funciones comunes del proyecto (carga de datos, modelos, validacion).
Tesis: dosificacion de fibras de acero (hooked) segun la resistencia a flexotraccion requerida.
"""
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# CONFIGURACION
# ----------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent
EXCEL = RAIZ / "datos" / "Base_nueva_SFRC.xlsx"
SALIDA = RAIZ / "resultados"
SALIDA.mkdir(exist_ok=True)

# Variables de entrada del modelo (las que ingresa el usuario en la app)
FEATURES = ["fc", "vf", "ld", "ri", "c", "w", "wc", "sand", "ca"]
# ri = vf * ld (indice de refuerzo); wc = w / c (relacion agua/cemento)

DENSIDAD_ACERO = 7850.0  # kg/m3  ->  kg/m3 de fibra = Vf[%] * 78.5

# Dominio de validez para pavimentos (se usa para advertencias y para el MAE "pavimento")
DOMINIO = {"fc": (25, 45), "vf": (0.0, 1.0), "mr": (4.0, 6.5)}


# ----------------------------------------------------------------------------
# DATOS
# ----------------------------------------------------------------------------
def cargar_datos(solo_incluidos=True):
    """Lee la hoja 'Datos' del Excel y devuelve un DataFrame limpio.

    Requiere que el Excel haya sido calculado/guardado en Excel (valores en cache).
    """
    d = pd.read_excel(EXCEL, sheet_name="Datos")
    d["art"] = d["Reference"].ffill()          # articulo (grupo de validacion)
    if solo_incluidos:
        d = d[d["Incluir en modelo"] == "Sí"].copy()

    num = lambda col: pd.to_numeric(d[col], errors="coerce")
    d["fc"] = num("f'c 28d [MPa]")
    d["y"] = num("Flexural_Strength [MPa]")     # MR (MPa)
    d["vf"] = num("Vf [%]").fillna(0)
    d["ld"] = num("L/D").fillna(0)
    d["ri"] = d["vf"] * d["ld"]
    d["w"] = num("Water [kg]")
    d["c"] = num("Cement [kg]")
    d["wc"] = d["w"] / d["c"]
    d["sand"] = num("Sand [kg]")
    d["ca"] = num("CA [kg]")
    d = d.dropna(subset=["fc", "y"]).reset_index(drop=True)
    return d


def matriz_X(d, cols=FEATURES, medianas=None):
    """Devuelve X (con NaN imputados por la mediana) y las medianas usadas."""
    X = d[cols].copy()
    if medianas is None:
        medianas = X.median()
    return X.fillna(medianas).values, medianas


# ----------------------------------------------------------------------------
# MODELOS
# ----------------------------------------------------------------------------
def fabrica_modelos(cols=FEATURES, semilla=0):
    """Diccionario nombre -> funcion que crea el modelo (sin entrenar)."""
    from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                                  RandomForestRegressor)
    from sklearn.linear_model import LinearRegression
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    mono = [1 if c in ("vf", "ri") else 0 for c in cols]  # MR no baja al subir Vf
    idx_vf = cols.index("vf")

    class Referencia:
        """Linea base: regresion lineal solo con Vf."""
        def fit(self, X, y):
            self.m = LinearRegression().fit(X[:, [idx_vf]], y); return self
        def predict(self, X):
            return self.m.predict(X[:, [idx_vf]])

    return {
        "Referencia (lineal en Vf)": lambda: Referencia(),
        "Random Forest": lambda: RandomForestRegressor(
            300, min_samples_leaf=2, random_state=semilla, n_jobs=-1),
        "Extra Trees": lambda: ExtraTreesRegressor(
            300, min_samples_leaf=2, random_state=semilla, n_jobs=-1),
        "Gradient Boosting (monotono en Vf)": lambda: HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=5,
            monotonic_cst=mono, random_state=semilla),
        "Red neuronal (MLP)": lambda: make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=3000,
                         random_state=semilla)),
    }


# ----------------------------------------------------------------------------
# VALIDACION
# ----------------------------------------------------------------------------
def prediccion_cv(crear_modelo, X, y, grupos, esquema="articulo", k=8, semilla=0):
    """Predicciones fuera de muestra.

    esquema = 'articulo' -> GroupKFold (un articulo completo queda fuera)   [recomendado]
    esquema = 'aleatorio' -> KFold mezclando filas (resultado optimista)    [solo comparacion]
    """
    from sklearn.model_selection import GroupKFold, KFold

    P = np.zeros(len(y))
    if esquema == "articulo":
        # GroupKFold es determinista; para variar por semilla se permutan los articulos
        rng = np.random.RandomState(semilla)
        ids = {a: i for i, a in enumerate(rng.permutation(pd.unique(grupos)))}
        g = np.array([ids[a] for a in grupos])
        partes = GroupKFold(k).split(X, y, g)
    else:
        partes = KFold(k, shuffle=True, random_state=semilla).split(X)
    for tr, te in partes:
        P[te] = crear_modelo().fit(X[tr], y[tr]).predict(X[te])
    return P


def metricas(y, P, mascara_pav=None):
    from sklearn.metrics import mean_absolute_error, r2_score
    m = {"R2": r2_score(y, P), "MAE": mean_absolute_error(y, P),
         "RMSE": float(np.sqrt(np.mean((y - P) ** 2)))}
    if mascara_pav is not None and mascara_pav.sum() > 0:
        m["MAE_pav"] = mean_absolute_error(y[mascara_pav], P[mascara_pav])
    return m


def mascara_pavimento(d):
    return (d.fc.between(*DOMINIO["fc"]) & (d.vf <= DOMINIO["vf"][1])
            & d.y.between(*DOMINIO["mr"])).values
