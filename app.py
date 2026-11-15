import io
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from skimage import color
import streamlit as st

st.set_page_config(page_title="Cobertura Cenital", layout="wide")

st.title("Cobertura Cenital — Suelo, Cultivo y Vegetación Espontánea")
st.write(
    "Cargá una foto cenital (a 1 m), indicá un punto de referencia para cada clase "
    "y obtené los porcentajes de cobertura."
)

# 1. Subir fotos
archivos = st.file_uploader(
    "Subí una o más fotos (JPG o PNG)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
)

if not archivos:
    st.info("Subí una foto para comenzar.")
    st.stop()

# 2. Tomar la primera foto para calibrar colores en espacio LAB
img_base = Image.open(archivos[0]).convert("RGB")
arr_base = np.array(img_base)
alto, ancho, _ = arr_base.shape

radio = st.slider("Tamaño de muestra alrededor de cada punto (píxeles)", 3, 25, 8)

st.subheader("Indicá las coordenadas (X, Y) de cada tipo de cobertura en la primera foto")
st.caption(f"Tamaño de la foto: ancho máximo {ancho - 1} px | alto máximo {alto - 1} px")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("**Suelo**")
    x_suelo = st.number_input("X suelo", 0, ancho - 1, ancho // 4)
    y_suelo = st.number_input("Y suelo", 0, alto - 1, alto // 4)

with col2:
    st.markdown("**Vegetación cultivada**")
    x_cult = st.number_input("X cultivo", 0, ancho - 1, ancho // 2)
    y_cult = st.number_input("Y cultivo", 0, alto - 1, alto // 2)

with col3:
    st.markdown("**Vegetación espontánea**")
    x_esp = st.number_input("X espontánea", 0, ancho - 1, (3 * ancho) // 4)
    y_esp = st.number_input("Y espontánea", 0, alto - 1, (3 * alto) // 4)

# Dibujar círculos sobre la foto para ver dónde cae cada muestra
vista = img_base.copy()
dibujo = ImageDraw.Draw(vista)
for etiqueta, (px, py), color_marca in [
    ("Suelo", (x_suelo, y_suelo), (220, 180, 120)),
    ("Cultivo", (x_cult, y_cult), (30, 160, 30)),
    ("Espontánea", (x_esp, y_esp), (230, 120, 0)),
]:
    r = max(8, radio)
    dibujo.ellipse((px - r, py - r, px + r, py + r), outline=color_marca, width=4)
    dibujo.text((min(px + r + 5, ancho - 80), max(py - 10, 5)), etiqueta, fill=color_marca)

st.image(vista, caption="Puntos de referencia seleccionados", use_container_width=True)

def promedio_lab(img_lab, x, y, r):
    x0, x1 = max(0, x - r), min(img_lab.shape[1], x + r + 1)
    y0, y1 = max(0, y - r), min(img_lab.shape[0], y + r + 1)
    return img_lab[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0)

# 3. Clasificar cada foto subida
resultados = []
st.subheader("Resultados por foto")

for archivo in archivos:
    img_actual = Image.open(archivo).convert("RGB")
    rgb = np.array(img_actual)
    lab = color.rgb2lab(rgb)

    h_act, w_act, _ = rgb.shape
    sx, sy = w_act / ancho, h_act / alto

    c_suelo = promedio_lab(lab, min(w_act - 1, int(x_suelo * sx)), min(h_act - 1, int(y_suelo * sy)), radio)
    c_cult = promedio_lab(lab, min(w_act - 1, int(x_cult * sx)), min(h_act - 1, int(y_cult * sy)), radio)
    c_esp = promedio_lab(lab, min(w_act - 1, int(x_esp * sx)), min(h_act - 1, int(y_esp * sy)), radio)

    centroides = np.stack([c_suelo, c_cult, c_esp], axis=0)
    pixeles = lab.reshape(-1, 3)
    distancias = np.linalg.norm(pixeles[None, :, :] - centroides[:, None, :], axis=2)

    # 1 = suelo, 2 = cultivo, 3 = espontanea
    mascara = (np.argmin(distancias, axis=0) + 1).reshape(h_act, w_act)
    total = mascara.size

    pct_suelo = np.sum(mascara == 1) / total * 100
    pct_cult = np.sum(mascara == 2) / total * 100
    pct_esp = np.sum(mascara == 3) / total * 100
    pct_cubierto = pct_cult + pct_esp

    # Imagen de control coloreada
    coloreada = np.zeros_like(rgb)
    coloreada[mascara == 1] = [220, 180, 120]  # Suelo
    coloreada[mascara == 2] = [30, 160, 30]     # Cultivo
    coloreada[mascara == 3] = [230, 120, 0]    # Vegetación espontánea

    mezcla = (0.55 * rgb.astype(np.float32) + 0.45 * coloreada.astype(np.float32)).astype(np.uint8)

    m1, m2, m3 = st.columns(3)
    m1.metric("% Suelo cubierto (vegetación)", f"{pct_cubierto:.2f}%")
    m2.metric("% Vegetación cultivada", f"{pct_cult:.2f}%")
    m3.metric("% Vegetación espontánea", f"{pct_esp:.2f}%")

    c_izq, c_der = st.columns(2)
    c_izq.image(img_actual, caption=f"Original — {archivo.name}", use_container_width=True)
    c_der.image(mezcla, caption="Clasificada (Verde = Cultivo | Naranja = Espontánea | Arena = Suelo)", use_container_width=True)

    resultados.append({
        "foto": archivo.name,
        "pct_suelo_cubierto": round(float(pct_cubierto), 2),
        "pct_vegetacion_cultivada": round(float(pct_cult), 2),
        "pct_vegetacion_espontanea": round(float(pct_esp), 2),
        "pct_suelo_desnudo": round(float(pct_suelo), 2),
    })

# 4. Tabla y descarga CSV
df = pd.DataFrame(resultados)
st.subheader("Tabla resumen")
st.dataframe(df, use_container_width=True, hide_index=True)

csv = io.StringIO()
df.to_csv(csv, index=False)
st.download_button(
    label="Descargar tabla en CSV",
    data=csv.getvalue(),
    file_name="cobertura_cenital.csv",
    mime="text/csv",
)
