import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Predicción de puntaje de taza SCA", page_icon="☕", layout="centered")


@st.cache_resource
def cargar_modelo():
    return joblib.load("mejor_modelo_cafe.joblib")


@st.cache_data
def cargar_opciones():
    with open("opciones_app.json", encoding="utf-8") as f:
        return json.load(f)


modelo = cargar_modelo()
op = cargar_opciones()
cats, rangos, MAE = op["categorias"], op["rangos"], op["mae_test"]
SIN_DATO = "No sé / sin dato"


def categoria_sca(p):
    if p < 80:
        return "Bajo (< 80)"
    if p < 85:
        return "Especialidad (80 - 84.99)"
    return "Alto (≥ 85)"


def lista(nombre, clave):
    valor = st.selectbox(nombre, [SIN_DATO] + cats[clave], key=clave)
    return np.nan if valor == SIN_DATO else valor


def numero(nombre, clave, defecto, paso, formato):
    lo, hi = rangos[clave]
    col_a, col_b = st.columns([3, 1])
    sin_dato = col_b.checkbox("Sin dato", key=f"nd_{clave}")
    valor = col_a.number_input(nombre, min_value=float(lo), max_value=float(hi), value=float(defecto),
                               step=float(paso), format=formato, disabled=sin_dato, key=clave)
    return np.nan if sin_dato else valor


st.title("☕ Predicción del puntaje de taza SCA")
st.write(
    "Estima el **puntaje total de catación (SCA)** de un lote de café **antes de la catación**, usando "
    "información del lote (origen, variedad, proceso, altitud, humedad y defectos). "
    "Modelo: ensamble de votación entrenado con la *Coffee Quality Database* (CQI, Kaggle)."
)

st.header("Características del lote")
c1, c2 = st.columns(2)
with c1:
    pais = lista("País de origen", "country_of_origin")
    variedad = lista("Variedad", "variety")
with c2:
    proceso = lista("Método de proceso", "processing_method")
    color = lista("Color del grano", "color")

altitud = numero("Altitud media (m)", "altitude_mean_meters", 1500, 50, "%.0f")
humedad = numero("Humedad del grano (fracción, 0.11 = 11 %)", "moisture", 0.11, 0.005, "%.3f")
d1 = numero("Defectos categoría 1", "category_one_defects", 0, 1, "%.0f")
d2 = numero("Defectos categoría 2", "category_two_defects", 2, 1, "%.0f")
bolsas = numero("Número de sacos", "number_of_bags", 100, 1, "%.0f")
peso = numero("Peso del saco (kg)", "bag_weight_kg", 60, 1, "%.1f")

entrada = pd.DataFrame([{
    "country_of_origin": pais, "number_of_bags": bolsas, "variety": variedad,
    "processing_method": proceso, "moisture": humedad, "category_one_defects": d1,
    "color": color, "category_two_defects": d2, "altitude_mean_meters": altitud, "bag_weight_kg": peso,
}])[op["columnas"]]
for c in cats:
    entrada[c] = entrada[c].astype(object)

with st.expander("Datos que recibirá el modelo"):
    st.dataframe(entrada)

st.markdown("---")
if st.button("Predecir puntaje", type="primary"):
    pred = float(modelo.predict(entrada)[0])
    inf, sup = pred - MAE, pred + MAE

    m1, m2 = st.columns(2)
    m1.metric("Puntaje SCA estimado", f"{pred:.2f}")
    m2.metric("Categoría", categoria_sca(pred))
    st.write(f"Rango de error típico: **{inf:.2f} a {sup:.2f}** puntos (± MAE en prueba = {MAE:.2f}).")

    if categoria_sca(inf) != categoria_sca(sup):
        st.warning("El rango de error cruza un límite de categoría: la clasificación es incierta.")
    else:
        st.success("La categoría se mantiene dentro del rango de error.")

    with st.expander("Predicción de cada modelo de la votación"):
        indiv = {n: round(float(m.predict(entrada)[0]), 2) for n, m in modelo.named_estimators_.items()}
        st.dataframe(pd.DataFrame(indiv, index=["Puntaje"]))

st.caption(
    "Aviso: el modelo explica cerca de una cuarta parte de la variabilidad del puntaje (R² ≈ 0.24) porque "
    "no usa los atributos sensoriales de la catación. Es una estimación orientativa, no reemplaza la catación."
)
