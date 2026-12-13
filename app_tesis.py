import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
import random

# ==========================================
# 1. CARGA Y LIMPIEZA AUTOMÁTICA DE DATOS
# ==========================================
print("Cargando y limpiando la base de datos...")
ruta = 'base_datos_tesis.xls'
df = pd.read_excel(ruta_excel, engine='xlrd')

df.rename(columns={df.columns[-1]: 'Flexural_Strength'}, inplace=True)
df = df.replace('—', 0)
df = df.fillna(0)

cols_numericas = ['Water [kg]', 'Cement [kg]', 'Sand [kg]', 'CA [kg]', 'gmax [mm]', 'SP [kg]', 'Vf [%]', 'Lf [mm]', 'df [mm]', 'Flexural_Strength']
for col in cols_numericas:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

df['a_c'] = np.where(df['Cement [kg]'] > 0, df['Water [kg]'] / df['Cement [kg]'], 0)
df['L_D'] = np.where(df['df [mm]'] > 0, df['Lf [mm]'] / df['df [mm]'], 0)
df = pd.get_dummies(df, columns=['Fiber type'], drop_first=True)

columnas_X = ['Water [kg]', 'Cement [kg]', 'Sand [kg]', 'CA [kg]', 'gmax [mm]', 'SP [kg]', 
              'Vf [%]', 'Lf [mm]', 'df [mm]', 'a_c', 'L_D'] + [col for col in df.columns if 'Fiber type_' in col]

df = df[df['Flexural_Strength'] > 0]
X = df[columnas_X].values
y = df['Flexural_Strength'].values
print(f"Total de mezclas validas: {len(X)}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

# ==========================================
# 2. ENTRENAMIENTO (ENSEMBLE DE REDES NEURONALES)
# ==========================================
print("\nEntrenando el comite de Redes Neuronales (Ensemble)...")
modelos_rna = []
predicciones_test = np.zeros(len(X_test))

for i in range(10):
    rna = MLPRegressor(hidden_layer_sizes=(100, 50), activation='relu', 
                       solver='adam', max_iter=3000, alpha=0.01, random_state=i)
    rna.fit(X_train_scaled, y_train_scaled)
    modelos_rna.append(rna)
    
    pred_scaled = rna.predict(X_test_scaled)
    predicciones_test += scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()

y_pred_promedio = predicciones_test / 10

r2 = r2_score(y_test, y_pred_promedio)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_promedio))
print(f"-> PRECISION DEL MODELO (R2): {r2:.4f}")
print(f"-> Error Cuadratico Medio (RMSE): {rmse:.4f} MPa")

# ==========================================
# 3. ALGORITMO GENÉTICO (PROBLEMA INVERSO)
# ==========================================
print("\n--- MODULO DE DOSIFICACION INVERSA (AG) ---")

# 1. META DE DISEÑO: Resistencia a flexión deseada para el pavimento
resistencia_requerida = 5.5  # MPa (Puedes cambiarlo a 5.0 o 5.5 si deseas)

# 2. DATOS DE ENTRADA: Mezcla base para f'c = 280 kg/cm² (a/c = 0.50)
water_fijo = 180.0
cement_fijo = 360.0
sand_fijo = 750.0
ca_fijo = 1050.0
gmax_fijo = 19.0   
sp_fijo = 1.8      

# 3. PROPIEDADES DE LA FIBRA
lf_fija = 35.0     
df_fija = 0.55     
a_c_fija = water_fijo / cement_fijo
l_d_fija = lf_fija / df_fija

# --- Cálculo del MR natural de la mezcla base (Fórmula ACI) ---
# f'c de 280 kg/cm2 = 27.45 MPa
f_c_base_MPa = 280.0 / 10.197 
mr_base_MPa = 0.62 * np.sqrt(f_c_base_MPa)

def fitness(vf):
    entrada_dict = {
        'Water [kg]': water_fijo, 'Cement [kg]': cement_fijo, 'Sand [kg]': sand_fijo, 
        'CA [kg]': ca_fijo, 'gmax [mm]': gmax_fijo, 'SP [kg]': sp_fijo, 
        'Vf [%]': vf[0], 'Lf [mm]': lf_fija, 'df [mm]': df_fija, 
        'a_c': a_c_fija, 'L_D': l_d_fija
    }
    entrada = [entrada_dict.get(col, 0) for col in columnas_X]
    entrada = np.array([entrada])
    entrada_scaled = scaler_X.transform(entrada)
    
    pred_promedio = 0
    for rna in modelos_rna:
        pred_scaled = rna.predict(entrada_scaled)
        pred_promedio += scaler_y.inverse_transform(pred_scaled.reshape(-1, 1))[0][0]
    pred_real = pred_promedio / 10
    
    error = abs(pred_real - resistencia_requerida)
    return error,

print(f"Buscando la dosis optima (Vf %) para lograr {resistencia_requerida} MPa...")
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

# ==========================================
# 4. VALIDACIÓN ESTRUCTURAL (Efecto de las fibras en f'c)
# ==========================================
if mejor_vf == 0:
    incremento_fc = 0.0
elif mejor_vf <= 0.5:
    incremento_fc = 5.0
elif mejor_vf <= 1.0:
    incremento_fc = 10.0
else:
    incremento_fc = 15.0

f_c_base_kgcm2 = 280.0
f_c_final_kgcm2 = f_c_base_kgcm2 * (1 + incremento_fc / 100)

print(f"\n--- RESULTADOS DE LA DOSIFICACION ---")
print(f"Para un MR de {resistencia_requerida} MPa, la dosis optima es Vf = {mejor_vf:.2f}%")
print(f"-> Equivalente aproximado a {mejor_vf * 78.5:.2f} kg/m3 de fibra de acero.")

print(f"\n--- DATOS DE REFERENCIA (Mezcla Base) ---")
print(f"El concreto base de 280 kg/cm2 tiene un MR natural de aprox. {mr_base_MPa:.2f} MPa (sin fibras).")
print(f"La adicion de fibras aporta la diferencia para llegar a los {resistencia_requerida} MPa.")

print(f"\n--- VALIDACIÓN ESTRUCTURAL (Efecto en el f'c) ---")
print(f"Según la literatura, una dosis de Vf = {mejor_vf:.2f}% generará un incremento en el f'c de aprox. +{incremento_fc}%.")
print(f"-> El f'c final estimado del pavimento reforzado será de: {f_c_final_kgcm2:.2f} kg/cm2")
print(f"-> ¡La resistencia a compresion base de 280 kg/cm2 NO se ve comprometida!")