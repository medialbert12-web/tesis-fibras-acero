import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
import random

# Configurar la página de la App
st.set_page_config(page_title="Dosificación de Fibras - UNSCH", page_icon="🏗️", layout="wide")

st.title("🏗️ Optimizador de Dosificación de Fibras de Acero")
st.markdown("**Tesis:** Aplicación de Inteligencia Computacional para la dosificación de fibras de acero en pavimentos rígidos.")
st.markdown("---")

# Usar caché para que no entrene la red cada vez que el usuario cambie un dato
@st.cache_resource
def cargar_y_entrenar_modelo():
    df = pd.read_excel('base_datos_tesis.xls', engine='xlrd')
    
    df.rename(columns={df.columns[-1]: 'Flexural_Strength'}, inplace=True)
    df = df.replace('—', 0).fillna(0)
    
    cols_numericas = ['Water [kg]', 'Cement [kg]', 'Sand [kg]', 'CA [kg]', 'gmax [mm]', 'SP [kg]', 'Vf [%]', 'Lf [mm]', 'df [mm]', 'Flexural_Strength']
    for col in cols_numericas:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    df['a_c'] = np.where(df['Cement [kg]'] > 0, df['Water [kg]'] / df['Cement [kg]'], 0)
    df['L_D'] = np.where(df['df [mm]'] > 0, df['Lf [mm]'] / df['df [mm]'], 0)
    
    # Codificación One-Hot para el tipo de fibra
    df = pd.get_dummies(df, columns=['Fiber type'], drop_first=True)

    columnas_X = ['Water [kg]', 'Cement [kg]', 'Sand [kg]', 'CA [kg]', 'gmax [mm]', 'SP [kg]', 
                  'Vf [%]', 'Lf [mm]', 'df [mm]', 'a_c', 'L_D'] + [col for col in df.columns if 'Fiber type_' in col]

    df = df[df['Flexural_Strength'] > 0]
    X = df[columnas_X].values
    y = df['Flexural_Strength'].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    
    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()

    modelos_rna = []
    for i in range(10): # Ensemble de 10 redes
        rna = MLPRegressor(hidden_layer_sizes=(100, 50), activation='relu', solver='adam', max_iter=3000, alpha=0.01, random_state=i)
        rna.fit(X_train_scaled, y_train_scaled)
        modelos_rna.append(rna)
        
    return modelos_rna, scaler_X, scaler_y, columnas_X

# Cargar modelo
with st.spinner('Cargando base de datos y entrenando Redes Neuronales... (esto toma unos segundos)'):
    modelos_rna, scaler_X, scaler_y, columnas_X = cargar_y_entrenar_modelo()

# --- INTERFAZ DE USUARIO ---
st.sidebar.header("1. Parámetros de Diseño")

mr_requerido = st.sidebar.number_input("Resistencia a Flexión Requerida (MR) [MPa]", min_value=3.0, max_value=8.0, value=4.5, step=0.1)
f_c_base = st.sidebar.number_input("Resistencia a Compresión Base (f'c) [kg/cm²]", min_value=175, max_value=450, value=280, step=10)

st.sidebar.markdown("---")
st.sidebar.header("2. Dosificación Base (por m³ de concreto)")

# Agregamos las unidades entre paréntesis aquí
agua = st.sidebar.number_input("Agua (Litros o kg)", value=180.0)
cemento = st.sidebar.number_input("Cemento (kg)", value=360.0)
arena = st.sidebar.number_input("Arena Fina (kg)", value=750.0)
grava = st.sidebar.number_input("Agregado Grueso (kg)", value=1050.0)
gmax = st.sidebar.number_input("T.M.N. Agregado [mm]", value=19.0)
sp = st.sidebar.number_input("Aditivo Plastificante (kg)", value=1.8)

st.sidebar.markdown("---")
st.sidebar.header("3. Fibra de Acero")

# Selector de tipo de fibra
tipos_fibra = ["Hooked", "Crimped", "Straight smooth", "Straight", "Corrugated", "Waved", "Mill-cut", "Chopped with butt ends", "Flat end"]
tipo_fibra = st.sidebar.selectbox("Tipo de Fibra", tipos_fibra)

lf = st.sidebar.number_input("Longitud Fibra (Lf) [mm]", value=35.0)
df_fibra = st.sidebar.number_input("Diámetro Fibra (df) [mm]", value=0.55)

# --- EJECUCIÓN DEL ALGORITMO GENÉTICO ---
if st.button("🚀 Calcular Dosis Óptima de Fibra", use_container_width=True):
    with st.spinner('Ejecutando Algoritmo Genético...'):
        
        a_c = agua / cemento
        l_d = lf / df_fibra
        
        def fitness(vf):
            # 1. Armamos el diccionario con las variables numéricas
            entrada_dict = {
                'Water [kg]': agua, 'Cement [kg]': cemento, 'Sand [kg]': arena, 
                'CA [kg]': grava, 'gmax [mm]': gmax, 'SP [kg]': sp, 
                'Vf [%]': vf[0], 'Lf [mm]': lf, 'df [mm]': df_fibra, 
                'a_c': a_c, 'L_D': l_d
            }
            
            # 2. Lógica para el tipo de fibra (One-Hot Encoding manual)
            for col in columnas_X:
                if col.startswith('Fiber type_'):
                    if col == f'Fiber type_{tipo_fibra}':
                        entrada_dict[col] = 1
                    else:
                        entrada_dict[col] = 0
            
            # 3. Creamos el vector de entrada en el orden exacto
            entrada = [entrada_dict.get(col, 0) for col in columnas_X]
            entrada = np.array([entrada])
            entrada_scaled = scaler_X.transform(entrada)
            
            # 4. Predecimos con el comité de 10 redes
            pred_promedio = 0
            for rna in modelos_rna:
                pred_scaled = rna.predict(entrada_scaled)
                pred_promedio += scaler_y.inverse_transform(pred_scaled.reshape(-1, 1))[0][0]
            pred_real = pred_promedio / 10
            
            return abs(pred_real - mr_requerido),

        poblacion = [ [random.uniform(0, 1.5)] for _ in range(50) ] 
        generaciones = 100

        for gen in range(generaciones):
            aptitudes = [fitness(ind)[0] for ind in poblacion]
            poblacion_ordenada = [ind for _, ind in sorted(zip(aptitudes, poblacion))]
            elite = poblacion_ordenada[:10]
            nueva_poblacion = elite.copy()
            
            while len(nueva_poblacion) < 50:
                padre1 = random.choice(elite)[0]
                padre2 = random.choice(elite)[0]
                hijo = [(padre1 + padre2) / 2]
                if random.random() < 0.2:
                    hijo[0] += random.uniform(-0.05, 0.05)
                    hijo[0] = max(0, hijo[0])
                nueva_poblacion.append(hijo)
            poblacion = nueva_poblacion

        mejor_vf = poblacion[0][0]
        
        # Cálculos de validación
        f_c_base_MPa = f_c_base / 10.197 
        mr_base_MPa = 0.62 * np.sqrt(f_c_base_MPa)
        
        if mejor_vf == 0: incremento_fc = 0.0
        elif mejor_vf <= 0.5: incremento_fc = 5.0
        elif mejor_vf <= 1.0: incremento_fc = 10.0
        else: incremento_fc = 15.0
            
        f_c_final_kgcm2 = f_c_base * (1 + incremento_fc / 100)

        # --- MOSTRAR RESULTADOS EN PANTALLA ---
        st.success("¡Cálculo completado con éxito!")
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Dosis Volumétrica (Vf)", f"{mejor_vf:.2f} %")
        col2.metric("Dosis en Peso", f"{mejor_vf * 78.5:.2f} kg/m³")
        col3.metric("MR Base del Concreto", f"{mr_base_MPa:.2f} MPa")
        
        st.markdown("### 📋 Resumen de Validación Estructural")
        st.info(f"""
        *   **Para lograr un MR de {mr_requerido} MPa**, partiendo de un concreto base de {f_c_base} kg/cm² (MR natural de {mr_base_MPa:.2f} MPa).
        *   **Se utilizará fibra de tipo {tipo_fibra} (L={lf} mm, d={df_fibra} mm).**
        *   **La Inteligencia Artificial determina que se requieren {mejor_vf * 78.5:.2f} kg/m³ de fibra de acero** (Vf = {mejor_vf:.2f}%).
        *   **Validación a Compresión:** Según la literatura, a esta dosis, el concreto base experimentará un incremento del **+{incremento_fc}%** en su resistencia a compresión.
        *   **F'c final estimado:** {f_c_final_kgcm2:.2f} kg/cm². *(La resistencia base no se compromete, se optimiza).*
        """)
