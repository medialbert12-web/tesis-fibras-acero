"""
app_streamlit.py - Aplicacion web: dosis de fibra (Vf y kg/m3) para un MR requerido.
Ejecutar:  streamlit run app_streamlit.py
"""
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import motor, sfrc

st.set_page_config(page_title="Dosificación de fibras de acero", layout="wide")
st.title("Dosificación de fibras de acero (hooked) para pavimentos rígidos")
st.caption("Modelo de ensamble + algoritmo genético. Viga estándar 150×150×550 mm, ensayo a 28 días.")


@st.cache_resource(show_spinner="Entrenando modelo...")
def cargar():
    return motor.entrenar_modelo()


M = cargar()

with st.sidebar:
    st.header("Datos de entrada")
    mr = st.number_input("Resistencia a flexotracción requerida, MR (MPa)", 2.0, 10.0, 4.5, 0.1)
    fc = st.number_input("Resistencia a compresión f'c (MPa)", 10.0, 90.0, 35.0, 1.0)
    c = st.number_input("Cemento (kg/m³)", 200.0, 700.0, 380.0, 5.0)
    w = st.number_input("Agua (kg/m³)", 100.0, 300.0, 170.0, 1.0)
    sand = st.number_input("Agregado fino (kg/m³)", 400.0, 1200.0, 800.0, 10.0)
    ca = st.number_input("Agregado grueso (kg/m³)", 600.0, 1400.0, 1000.0, 10.0)
    ld = st.number_input("Relación de aspecto de la fibra (L/D)", 20.0, 100.0, 65.0, 1.0)
    delta = st.slider("Margen de seguridad sobre el MR (MPa)", 0.0, 1.5, 0.5, 0.1)
    calcular = st.button("Calcular dosis", type="primary")

if calcular:
    ent = dict(fc=fc, c=c, w=w, sand=sand, ca=ca, ld=ld)
    for a in motor.advertencias(M, ent, mr):
        st.warning("⚠️ " + a)
    vf = motor.optimizar_ga(M, ent, mr, delta)
    sa = M["semi_ancho90"]
    if vf is None:
        st.error("El MR requerido (más el margen) no se alcanza dentro del dominio del modelo "
                 f"(Vf ≤ {sfrc.DOMINIO['vf'][1]} %). Revise f'c, la mezcla o el MR.")
    else:
        mr_pred = float(motor.predecir_mr(M, ent, vf)[0])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Vf", f"{vf:.2f} %")
        c2.metric("Fibra", f"{motor.kg_m3(vf):.1f} kg/m³")
        c3.metric("MR predicho", f"{mr_pred:.2f} MPa")
        c4.metric("Intervalo 90 %", f"{mr_pred - sa:.2f} – {mr_pred + sa:.2f} MPa")
        if vf == 0:
            st.info("El concreto sin fibras ya alcanza el MR requerido (Vf = 0).")
        vfs = np.linspace(0, sfrc.DOMINIO["vf"][1], 101); mrs = motor.predecir_mr(M, ent, vfs)
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.plot(vfs, mrs, label="MR predicho"); ax.fill_between(vfs, mrs - sa, mrs + sa, alpha=.2, label="Intervalo 90 %")
        ax.axhline(mr, color="r", ls="--", label="MR requerido"); ax.axvline(vf, color="g", label="Vf resultante")
        ax.set_xlabel("Vf (%)"); ax.set_ylabel("MR (MPa)"); ax.legend()
        st.pyplot(fig)
    st.caption(f"Base: {M['n']} mezclas de {M['n_art']} artículos. El intervalo sale de los errores de validación "
               "por artículo; úselo como orientación de diseño y confirme con ensayos de laboratorio.")
else:
    st.info("Complete los datos en el panel izquierdo y presione «Calcular dosis».")
