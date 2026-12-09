import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Predicción de puntaje de taza SCA", page_icon="☕", layout="centered")

st.markdown("""
<style>
.tarjeta {border-radius: 14px; padding: 18px 22px; text-align: center; color: #ffffff; margin: 8px 0 4px 0;}
.tarjeta .titulo {font-size: 15px; opacity: 0.9;}
.tarjeta .puntaje {font-size: 46px; font-weight: 800; line-height: 1.1;}
.tarjeta .categoria {font-size: 20px; font-weight: 600;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def cargar_modelo():
    return joblib.load("mejor_modelo_cafe.joblib")


@st.cache_data
def cargar_opciones():
    with open("opciones_app.json", encoding="utf-8") as f:
        return json.load(f)


modelo = cargar_modelo()
op = cargar_opciones()
cats, rangos, MAE, MEDIA = op["categorias"], op["rangos"], op["mae_test"], op["media_train"]
SIN_DATO = "No sé / sin dato"


def info_categoria(p):
    if p < 80:
        return ("#C0392B", "Bajo (menos de 80)",
                "Con estas características, el lote probablemente quedaría por debajo de 80 puntos, "
                "es decir, no alcanzaría la categoría de café de especialidad.")
    if p < 85:
        return ("#2E7D32", "Especialidad (80 a 84.99)",
                "Con estas características, el lote probablemente alcanzaría la categoría de café de "
                "especialidad (80 puntos o más).")
    return ("#1565C0", "Alto (85 o más)",
            "Con estas características, el lote probablemente tendría un puntaje alto, de 85 puntos o más.")


def nombre_categoria(p):
    return "Bajo" if p < 80 else ("Especialidad" if p < 85 else "Alto")


def lista(nombre, clave, ayuda):
    valor = st.selectbox(nombre, [SIN_DATO] + cats[clave], key=clave, help=ayuda)
    return np.nan if valor == SIN_DATO else valor


def numero(nombre, clave, defecto, paso, formato, ayuda):
    lo, hi = rangos[clave]
    col_a, col_b = st.columns([4, 1], vertical_alignment="bottom")
    sin_dato = col_b.checkbox("Sin dato", key=f"nd_{clave}")
    valor = col_a.number_input(nombre, min_value=float(lo), max_value=float(hi), value=float(defecto),
                               step=float(paso), format=formato, disabled=sin_dato, key=clave, help=ayuda)
    return np.nan if sin_dato else valor


def barra_escala(pred, inf, sup, lo=70.0, hi=92.0):
    p = lambda v: min(max((v - lo) / (hi - lo) * 100, 0), 100)
    partes = [
        '<div style="position:relative;margin:38px 6px 30px 6px;">',
        '<div style="display:flex;height:30px;border-radius:8px;overflow:hidden;">',
        f'<div style="width:{p(80)}%;background:#C0392B;"></div>',
        f'<div style="width:{p(85) - p(80)}%;background:#2E7D32;"></div>',
        f'<div style="width:{100 - p(85)}%;background:#1565C0;"></div>',
        '</div>',
        f'<div style="position:absolute;top:0;height:30px;left:{p(inf)}%;width:{p(sup) - p(inf)}%;'
        'background:rgba(255,255,255,0.35);border:2px solid #fff;border-radius:6px;box-sizing:border-box;"></div>',
        f'<div style="position:absolute;top:-8px;height:46px;left:calc({p(pred)}% - 2px);width:4px;'
        'background:#fff;border:1px solid #222;"></div>',
        f'<div style="position:absolute;top:-30px;left:calc({p(pred)}% - 30px);width:60px;text-align:center;'
        f'font-weight:700;">{pred:.1f}</div>',
        f'<div style="position:absolute;top:36px;left:0;font-size:12px;">{lo:.0f}</div>',
        f'<div style="position:absolute;top:36px;left:calc({p(80)}% - 8px);font-size:12px;">80</div>',
        f'<div style="position:absolute;top:36px;left:calc({p(85)}% - 8px);font-size:12px;">85</div>',
        f'<div style="position:absolute;top:36px;right:0;font-size:12px;">{hi:.0f}</div>',
        '</div>',
    ]
    st.markdown("".join(partes), unsafe_allow_html=True)
    st.caption("Rojo: bajo (< 80) · Verde: especialidad (80 a 84.99) · Azul: alto (≥ 85) · "
               "Marca blanca: puntaje estimado · Recuadro: rango de error típico")


st.title("☕ Predicción del puntaje de taza SCA")
st.write(
    "Estima el **puntaje total de catación (SCA)** de un lote de café **antes de catarlo**, a partir de su "
    "origen, variedad, proceso, altitud, humedad y defectos. Modelo entrenado con la *Coffee Quality Database* "
    "(CQI, Kaggle)."
)

tab1, tab2, tab3 = st.tabs(["Predicción", "¿Cómo leer el resultado?", "Acerca del modelo"])

# ------------------------------------------------------------------ PESTAÑA 1
with tab1:
    st.caption("Completa las características del lote. Si no conoces un dato, déjalo como «sin dato»: "
               "el modelo lo estima con valores típicos del entrenamiento.")

    with st.container(border=True):
        st.subheader("1. Origen y proceso")
        c1, c2 = st.columns(2)
        with c1:
            pais = lista("País de origen", "country_of_origin", "País donde se produjo el lote.")
            variedad = lista("Variedad", "variety", "Variedad de la planta de café (Caturra, Bourbon, etc.).")
        with c2:
            proceso = lista("Método de proceso", "processing_method",
                            "Cómo se benefició el grano: lavado, natural, honey, etc.")
            color = lista("Color del grano", "color", "Color del grano verde (antes de tostar).")
        altitud = numero("Altitud media (m)", "altitude_mean_meters", 1500, 50, "%.0f",
                         "Altitud de la finca en metros sobre el nivel del mar. A mayor altitud, en general, "
                         "mejor puntaje.")

    with st.container(border=True):
        st.subheader("2. Calidad física del grano")
        humedad = numero("Humedad del grano (fracción, 0.11 = 11 %)", "moisture", 0.11, 0.005, "%.3f",
                         "Humedad del grano verde. Lo habitual está entre 0.09 y 0.12.")
        d1 = numero("Defectos graves (categoría 1)", "category_one_defects", 0, 1, "%.0f",
                    "Defectos primarios de la muestra: grano negro, vinagre, hongos, etc.")
        d2 = numero("Defectos leves (categoría 2)", "category_two_defects", 2, 1, "%.0f",
                    "Defectos secundarios de la muestra: grano partido, flotador, cáscara, etc. "
                    "Es la variable numérica que más pesa en el modelo.")

    with st.container(border=True):
        st.subheader("3. Tamaño del lote")
        bolsas = numero("Número de sacos", "number_of_bags", 100, 1, "%.0f", "Cantidad de sacos del lote.")
        peso = numero("Peso del saco (kg)", "bag_weight_kg", 60, 1, "%.1f", "Peso de cada saco en kilogramos.")

    entrada = pd.DataFrame([{
        "country_of_origin": pais, "number_of_bags": bolsas, "variety": variedad,
        "processing_method": proceso, "moisture": humedad, "category_one_defects": d1,
        "color": color, "category_two_defects": d2, "altitude_mean_meters": altitud, "bag_weight_kg": peso,
    }])[op["columnas"]]
    for c in cats:
        entrada[c] = entrada[c].astype(object)

    faltantes = int(entrada.isna().sum(axis=1).iloc[0])

    with st.expander("Ver los datos que recibirá el modelo"):
        st.dataframe(entrada, use_container_width=True)

    if st.button("☕ Calcular puntaje estimado", type="primary", use_container_width=True):
        pred = float(modelo.predict(entrada)[0])
        inf, sup = pred - MAE, pred + MAE
        color_c, etiqueta, mensaje = info_categoria(pred)

        st.markdown(
            f'<div class="tarjeta" style="background:{color_c};">'
            '<div class="titulo">Puntaje SCA estimado</div>'
            f'<div class="puntaje">{pred:.2f}</div>'
            f'<div class="categoria">{etiqueta}</div></div>',
            unsafe_allow_html=True,
        )
        barra_escala(pred, inf, sup)

        st.write(mensaje)
        st.write(f"Rango de error típico: **{inf:.2f} a {sup:.2f}** puntos (± {MAE:.2f}, el error medio del "
                 "modelo en datos de prueba).")
        st.metric("Diferencia frente al promedio del dataset", f"{pred:.2f}", f"{pred - MEDIA:+.2f} puntos "
                  f"(promedio = {MEDIA:.2f})")

        if nombre_categoria(inf) != nombre_categoria(sup):
            st.warning("El rango de error cruza un límite de categoría: la clasificación de este lote es incierta.")
        else:
            st.success("La categoría se mantiene dentro de todo el rango de error.")

        if faltantes >= 4:
            st.warning(f"Dejaste {faltantes} de 10 datos sin llenar. Con tan poca información, el resultado se "
                       "parece al promedio del dataset y es poco informativo.")

        with st.expander("¿Qué opina cada modelo de la votación?"):
            indiv = {n: round(float(m.predict(entrada)[0]), 2) for n, m in modelo.named_estimators_.items()}
            st.dataframe(pd.DataFrame(indiv, index=["Puntaje"]), use_container_width=True)
            st.caption(f"Los modelos van de {min(indiv.values()):.2f} a {max(indiv.values()):.2f}. "
                       "Si coinciden, la predicción es más estable; si se separan mucho, es menos confiable. "
                       "El resultado final es el promedio de los cinco.")

# ------------------------------------------------------------------ PESTAÑA 2
with tab2:
    st.subheader("¿Cómo leer el resultado?")
    st.markdown(
        """
**Puntaje SCA.** Es la nota total de catación de un café, en una escala de 0 a 100. Aquí se estima
**antes de la catación**, usando solo datos del lote.

**Categorías usadas en este proyecto**
- **Bajo:** menos de 80 puntos.
- **Especialidad:** de 80 a 84.99 puntos.
- **Alto:** 85 puntos o más.

**Rango de error.** El modelo se equivoca en promedio ± `%.2f` puntos en datos que nunca vio. Si el puntaje
estimado está cerca de 80 o de 85, la categoría puede cambiar dentro de ese rango, y la app lo avisa.

**Datos sin llenar.** Cuando marcas «sin dato», el modelo usa el valor típico del entrenamiento
(mediana en numéricas, «Desconocido» en categóricas). Entre más datos reales des, más útil es el resultado.
"""
        % MAE
    )
    st.subheader("Qué significa cada dato")
    st.markdown(
        """
| Dato | Qué es |
|---|---|
| País, variedad, color, proceso | Origen y características del grano |
| Altitud media | Metros sobre el nivel del mar donde se cultivó |
| Humedad | Proporción de agua en el grano verde |
| Defectos graves (cat. 1) | Defectos primarios de la muestra |
| Defectos leves (cat. 2) | Defectos secundarios de la muestra |
| Sacos y peso del saco | Tamaño y presentación del lote |
"""
    )

# ------------------------------------------------------------------ PESTAÑA 3
with tab3:
    st.subheader("Acerca del modelo")
    st.markdown(
        f"""
- **Datos:** *Coffee Quality Database* (CQI, Kaggle), 1.338 lotes después de la limpieza.
- **Objetivo:** predecir `total_cup_points` (regresión).
- **Variables:** 10 predictoras disponibles antes de la catación. Se excluyeron las notas sensoriales
  (aroma, sabor, etc.) porque su suma compone el puntaje total (fuga de información).
- **Modelos comparados:** 5 clásicos (Ridge, KNN, SVR, Árbol, red neuronal) y 3 ensambles
  (votación, bagging con Random Forest y boosting con Gradient Boosting), con hiperparámetros ajustados por
  validación cruzada de 10 folds sobre el 70 % de los datos.
- **Modelo final:** ensamble de **votación**, que promedia los 5 modelos clásicos.
- **Desempeño en prueba (30 %):** error absoluto medio de **{MAE:.2f} puntos** y R² ≈ 0.24.

**Limitaciones.** El modelo explica cerca de una cuarta parte de la variabilidad del puntaje porque no
conoce los atributos sensoriales de la catación. Es una estimación orientativa y **no reemplaza la catación**.
"""
    )
