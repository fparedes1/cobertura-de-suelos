import io
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from skimage import color
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(
    page_title="Medición de la cobertura de suelos",
    layout="wide",
)

st.title("Medición de la cobertura de suelos")

CATEGORIAS = [
    "Suelo",
    "Rastrojos o mantillo",
    "Vegetación arvense",
    "Vegetación cultivada",
]

# Colores de alto contraste solicitados
COLORES_RGB = {
    "Vegetación cultivada": (0, 255, 0),     # Verde brilloso
    "Vegetación arvense": (255, 255, 0),    # Amarillo
    "Suelo": (0, 0, 0),                     # Negro (suelo desnudo)
    "Rastrojos o mantillo": (255, 0, 0),    # Rojo brilloso
}

if "puntos_muestra" not in st.session_state:
    st.session_state.puntos_muestra = {}
if "ultimo_clic_id" not in st.session_state:
    st.session_state.ultimo_clic_id = None


def extraer_parche_lab(img_lab: np.ndarray, x: int, y: int, radio: int) -> np.ndarray:
    h, w, _ = img_lab.shape
    x0 = max(0, x - radio)
    x1 = min(w, x + radio + 1)
    y0 = max(0, y - radio)
    y1 = min(h, y + radio + 1)
    return img_lab[y0:y1, x0:x1].reshape(-1, 3)


def segmentar_con_puntos(
    rgb: np.ndarray,
    puntos_px: dict[str, tuple[int, int]],
    radio: int,
):
    """
    Clasifica cada píxel en espacio CIELAB según la distancia mínima
    a las categorías muestreadas por el operario.
    """
    img_lab = color.rgb2lab(rgb)
    h, w, _ = rgb.shape
    pixeles_lab = img_lab.reshape(-1, 3)

    cats_activas = [c for c in CATEGORIAS if c in puntos_px]
    centroides = []
    for c in cats_activas:
        px, py = puntos_px[c]
        px_c = min(max(0, int(px)), w - 1)
        py_c = min(max(0, int(py)), h - 1)
        parche = extraer_parche_lab(img_lab, px_c, py_c, radio)
        centroides.append(parche.mean(axis=0))

    centroides_arr = np.stack(centroides, axis=0)
    distancias = np.linalg.norm(pixeles_lab[None, :, :] - centroides_arr[:, None, :], axis=2)
    idx_min = np.argmin(distancias, axis=0)

    mascara_idx = idx_min.reshape(h, w)
    total = mascara_idx.size

    porcentajes = {}
    visual = np.zeros_like(rgb)

    for i, cat in enumerate(cats_activas):
        mascara_cat = mascara_idx == i
        porcentajes[cat] = float(np.sum(mascara_cat) / total * 100.0)
        visual[mascara_cat] = COLORES_RGB[cat]

    for cat in CATEGORIAS:
        if cat not in porcentajes:
            porcentajes[cat] = 0.0

    pct_suelo = porcentajes["Suelo"]
    pct_rastrojos = porcentajes["Rastrojos o mantillo"]
    pct_arvense = porcentajes["Vegetación arvense"]
    pct_cultivo = porcentajes["Vegetación cultivada"]
    pct_suelo_cubierto = pct_rastrojos + pct_arvense + pct_cultivo

    mezcla = (0.55 * rgb.astype(np.float32) + 0.45 * visual.astype(np.float32)).astype(np.uint8)

    metricas = {
        "pct_suelo_cubierto": round(pct_suelo_cubierto, 2),
        "pct_suelo": round(pct_suelo, 2),
        "pct_rastrojos_o_mantillo": round(pct_rastrojos, 2),
        "pct_vegetacion_arvense": round(pct_arvense, 2),
        "pct_vegetacion_cultivada": round(pct_cultivo, 2),
    }
    return mezcla, metricas


def construir_comparativa_png(img_orig: Image.Image, img_proc_arr: np.ndarray, nombre: str) -> bytes:
    """
    Compone una imagen lado a lado (original izquierda, procesada derecha)
    tal como se muestra en pantalla y la devuelve en bytes PNG.
    """
    orig_rgb = img_orig.convert("RGB")
    proc_pil = Image.fromarray(img_proc_arr).convert("RGB")

    w1, h1 = orig_rgb.size
    proc_resized = proc_pil.resize((w1, h1))

    margen_sup = 36
    separador = 12
    ancho_total = w1 * 2 + separador
    alto_total = h1 + margen_sup

    lienzo = Image.new("RGB", (ancho_total, alto_total), (255, 255, 255))
    dib = ImageDraw.Draw(lienzo)
    dib.text((10, 10), f"Original - {nombre}", fill=(0, 0, 0))
    dib.text((w1 + separador + 10, 10), f"Procesada - {nombre}", fill=(0, 0, 0))

    lienzo.paste(orig_rgb, (0, margen_sup))
    lienzo.paste(proc_resized, (w1 + separador, margen_sup))

    buf = io.BytesIO()
    lienzo.save(buf, format="PNG")
    return buf.getvalue()


def construir_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Cobertura_Suelos")
    return buf.getvalue()


# Orden y títulos exactos solicitados
tab_fundamentos, tab_instrucciones, tab_medicion = st.tabs(
    [
        "Fundamentos",
        "Instrucciones de uso",
        "Medición",
    ]
)

with tab_fundamentos:
    st.subheader("Fundamentos")
    st.write(
        "La medición de la cobertura del suelo mediante fotografías cenitales (perpendiculares "
        "al plano del suelo, habitualmente a 1 m de altura) estima la proporción de la "
        "superficie ocupada por suelo desnudo, rastrojos o mantillo, vegetación arvense y "
        "vegetación cultivada."
    )
    st.markdown(
        """
        ### Principio y aplicaciones
        * **Espacio de color CIELAB:** al evaluar diferencias cromáticas en el espacio CIELAB, se atenúa el efecto de variaciones moderadas de iluminación frente a umbrales fijos en RGB puro.
        * **Calibración operativa:** el operario marca puntos representativos de cada **Tipo de Cobertura** en la foto y el sistema asigna cada píxel a la muestra más cercana para calcular porcentajes de área.
        * **Aplicaciones:** evaluación de protección del suelo frente a la erosión hídrica, seguimiento de la cobertura del cultivo y los residuos/mantillo, y cuantificación objetiva de la presencia de vegetación arvense.

        ### Referencias bibliográficas
        * Campillo, C., Prieto, M. H., Daza, C., & Monino, M. J. (2008). Using digital images to characterize canopy coverage and light interception in processing tomato. *HortScience*, 43(6), 1780–1786.
        * Peña, J. M., et al. (2020). RGB image-derived indicators for spatial assessment of the weed pressure in maize and wheat fields. *Remote Sensing*, 12(18), 2982.
        * Rasmussen, J., Norremark, M., & Bibby, B. M. (2007). Assessment of leaf cover and crop soil cover in weed harrowing. *Proceedings of the 7th EWRS Workshop on Physical and Cultural Weed Control* (Orgprints 11007).
        """
    )

with tab_instrucciones:
    st.subheader("Instrucciones de uso")
    st.markdown(
        """
        1. **Abrí la pestaña Medición y cargá las fotos:** seleccioná una o más fotografías cenitales en formato JPG o PNG.
        2. **Elegí el Tipo de Cobertura:** seleccioná **Suelo**, **Rastrojos o mantillo**, **Vegetación arvense** o **Vegetación cultivada**.
        3. **Marcá el punto sobre la foto:** hacé clic sobre una zona clara y representativa de esa categoría en la imagen. Repetí el procedimiento para las demás categorías presentes.
        4. **Ajustá la escala del punto y el muestreo:** regulá los controles deslizantes para adaptar el tamaño del punto visible y el entorno de píxeles promediado.
        5. **Revisá y descargá:** verificá la fotografía original junto a la procesada, descargá la imagen comparativa en PNG y exportá la planilla completa en formato Excel (`.xlsx`).
        """
    )

with tab_medicion:
    archivos = st.file_uploader(
        "Cargar fotografías cenitales (JPG / PNG)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )

    if not archivos:
        st.info("Cargá al menos una fotografía cenital para comenzar.")
    else:
        c_cfg1, c_cfg2 = st.columns(2)
        with c_cfg1:
            escala_punto = st.slider(
                "Escala del punto marcador en la imagen (px)",
                min_value=2,
                max_value=20,
                value=6,
            )
        with c_cfg2:
            radio_muestreo = st.slider(
                "Radio de muestreo cromático alrededor del punto (px)",
                min_value=2,
                max_value=25,
                value=8,
            )

        st.subheader("Tipo de Cobertura")
        st.caption(
            "Colores de segmentación: Verde brilloso = Vegetación cultivada | "
            "Amarillo = Vegetación arvense | Negro = Suelo | Rojo brilloso = Rastrojos o mantillo"
        )
        tipo_cobertura = st.radio(
            "Seleccioná la categoría y hacé clic sobre la foto para ubicar su punto:",
            options=CATEGORIAS,
            horizontal=True,
        )

        img_base = Image.open(archivos[0]).convert("RGB")
        rgb_base = np.array(img_base)
        alto_orig, ancho_orig, _ = rgb_base.shape

        ancho_display = min(800, ancho_orig)
        escala_img = ancho_display / ancho_orig
        alto_display = max(1, int(alto_orig * escala_img))
        img_display = img_base.resize((ancho_display, alto_display))

        # Dibujar punto sólido (no círculo hueco) para cada categoría marcada
        img_marcada = img_display.copy()
        dibujo = ImageDraw.Draw(img_marcada)
        for cat, (dx, dy) in st.session_state.puntos_muestra.items():
            if 0 <= dx < ancho_display and 0 <= dy < alto_display:
                col = COLORES_RGB[cat]
                r = escala_punto
                dibujo.ellipse((dx - r, dy - r, dx + r, dy + r), fill=col, outline=col)
                dibujo.text(
                    (min(dx + r + 5, ancho_display - 140), max(dy - 8, 2)),
                    cat,
                    fill=col,
                )

        coords = streamlit_image_coordinates(
            img_marcada,
            key="selector_cobertura_cenital",
            width=ancho_display,
            height=alto_display,
        )

        if coords is not None:
            clic_id = (tipo_cobertura, coords["x"], coords["y"])
            if clic_id != st.session_state.ultimo_clic_id:
                st.session_state.ultimo_clic_id = clic_id
                st.session_state.puntos_muestra[tipo_cobertura] = (int(coords["x"]), int(coords["y"]))
                st.rerun()

        if st.button("Limpiar puntos"):
            st.session_state.puntos_muestra = {}
            st.session_state.ultimo_clic_id = None
            st.rerun()

        if len(st.session_state.puntos_muestra) < 2:
            st.warning(
                "Marcá al menos dos puntos de distintas categorías en **Tipo de Cobertura** "
                "sobre la imagen para calcular los porcentajes."
            )
        else:
            puntos_originales = {
                cat: (int(dx / escala_img), int(dy / escala_img))
                for cat, (dx, dy) in st.session_state.puntos_muestra.items()
            }

            st.subheader("Resultados por fotografía")
            filas = []

            for archivo in archivos:
                img_pil = Image.open(archivo).convert("RGB")
                rgb_arr = np.array(img_pil)
                mezcla, met = segmentar_con_puntos(rgb_arr, puntos_originales, radio_muestreo)

                with st.expander(
                    f"{archivo.name} — Suelo cubierto: {met['pct_suelo_cubierto']}%",
                    expanded=True,
                ):
                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("% Suelo cubierto", f"{met['pct_suelo_cubierto']}%")
                    m2.metric("% Suelo", f"{met['pct_suelo']}%")
                    m3.metric("% Rastrojos o mantillo", f"{met['pct_rastrojos_o_mantillo']}%")
                    m4.metric("% Vegetación arvense", f"{met['pct_vegetacion_arvense']}%")
                    m5.metric("% Vegetación cultivada", f"{met['pct_vegetacion_cultivada']}%")

                    c_izq, c_der = st.columns(2)
                    c_izq.image(img_pil, caption="Fotografía original", use_container_width=True)
                    c_der.image(
                        mezcla,
                        caption="Fotografía procesada (Verde brilloso = Cultivo | Amarillo = Arvense | Negro = Suelo | Rojo brilloso = Rastrojos/mantillo)",
                        use_container_width=True,
                    )

                    comp_png = construir_comparativa_png(img_pil, mezcla, archivo.name)
                    nombre_sin_ext = archivo.name.rsplit(".", 1)[0]
                    st.download_button(
                        label=f"Descargar imagen procesada ({nombre_sin_ext}_comparativa.png)",
                        data=comp_png,
                        file_name=f"{nombre_sin_ext}_comparativa.png",
                        mime="image/png",
                        key=f"dl_img_{archivo.name}",
                    )

                filas.append({"fotografia": archivo.name, **met})

            df_res = pd.DataFrame(filas)
            st.subheader("Planilla de resultados")
            st.dataframe(df_res, use_container_width=True, hide_index=True)

            excel_bytes = construir_excel_bytes(df_res)
            st.download_button(
                label="Descargar planilla en Excel (.xlsx)",
                data=excel_bytes,
                file_name="medicion_cobertura_suelos.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
