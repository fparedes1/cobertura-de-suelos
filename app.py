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

# Título exacto solicitado
st.title("Medición de la cobertura de suelos")

CATEGORIAS = [
    "Suelo",
    "Rastrojos o mantillo",
    "Vegetación arvense",
    "Vegetación cultivada",
]

COLORES_RGB = {
    "Suelo": (210, 175, 125),
    "Rastrojos o mantillo": (166, 124, 60),
    "Vegetación arvense": (230, 126, 34),
    "Vegetación cultivada": (34, 139, 34),
}

# Inicializar puntos de muestra en session_state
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

    centroides_arr = np.stack(centroides, axis=0)  # (K, 3)
    distancias = np.linalg.norm(pixeles_lab[None, :, :] - centroides_arr[:, None, :], axis=2)
    idx_min = np.argmin(distancias, axis=0)  # 0 .. K-1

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

# Pestañas principales solicitadas
tab_medicion, tab_fundamentos, tab_instructivo = st.tabs(
    [
        "Medición",
        "Cobertura de suelos - Fundamentos",
        "Instructivo de uso",
    ]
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
        radio = st.slider(
            "Radio de muestreo alrededor del punto marcado (píxeles)",
            min_value=3,
            max_value=25,
            value=8,
        )

        # Sección solicitada: Tipo de Cobertura
        st.subheader("Tipo de Cobertura")
        tipo_cobertura = st.radio(
            "Seleccioná la categoría y luego hacé clic sobre la foto para ubicar su muestra:",
            options=CATEGORIAS,
            horizontal=True,
        )

        img_base = Image.open(archivos[0]).convert("RGB")
        rgb_base = np.array(img_base)
        alto_orig, ancho_orig, _ = rgb_base.shape

        # Redimensionar para mostrar cómodamente manteniendo relación de aspecto
        ancho_display = min(800, ancho_orig)
        escala = ancho_display / ancho_orig
        alto_display = max(1, int(alto_orig * escala))
        img_display = img_base.resize((ancho_display, alto_display))

        # Dibujar marcadores ya colocados
        img_marcada = img_display.copy()
        dibujo = ImageDraw.Draw(img_marcada)
        for cat, (dx, dy) in st.session_state.puntos_muestra.items():
            if 0 <= dx < ancho_display and 0 <= dy < alto_display:
                col = COLORES_RGB[cat]
                r = 8
                dibujo.ellipse((dx - r, dy - r, dx + r, dy + r), outline=col, width=3)
                dibujo.text(
                    (min(dx + r + 4, ancho_display - 130), max(dy - 8, 2)),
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

        col_btn1, col_btn2 = st.columns([1, 4])
        with col_btn1:
            if st.button("Limpiar muestras"):
                st.session_state.puntos_muestra = {}
                st.session_state.ultimo_clic_id = None
                st.rerun()

        if not st.session_state.puntos_muestra:
            st.warning(
                "Hacé clic sobre la imagen en al menos dos categorías de **Tipo de Cobertura** "
                "(por ejemplo: Suelo y Vegetación cultivada) para calcular los porcentajes."
            )
        elif len(st.session_state.puntos_muestra) < 2:
            st.warning("Marcá al menos una categoría más sobre la imagen para comparar tonos.")
        else:
            # Convertir puntos de coordenadas de display a coordenadas originales
            puntos_originales = {
                cat: (int(dx / escala), int(dy / escala))
                for cat, (dx, dy) in st.session_state.puntos_muestra.items()
            }

            st.subheader("Resultados por fotografía")
            filas = []

            for archivo in archivos:
                img_pil = Image.open(archivo).convert("RGB")
                rgb_arr = np.array(img_pil)
                mezcla, met = segmentar_con_puntos(rgb_arr, puntos_originales, radio)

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
                        caption="Segmentación (Verde = Cultivo | Naranja = Arvense | Marrón = Rastrojos | Arena = Suelo)",
                        use_container_width=True,
                    )

                filas.append({"fotografia": archivo.name, **met})

            df_res = pd.DataFrame(filas)
            st.subheader("Resumen de resultados")
            st.dataframe(df_res, use_container_width=True, hide_index=True)

            csv_buf = io.StringIO()
            df_res.to_csv(csv_buf, index=False)
            st.download_button(
                label="Descargar resultados (CSV)",
                data=csv_buf.getvalue(),
                file_name="medicion_cobertura_suelos.csv",
                mime="text/csv",
            )

with tab_fundamentos:
    st.subheader("Cobertura de suelos - Fundamentos")
    st.write(
        "La medición de la cobertura del suelo mediante fotografías cenitales (perpendiculares "
        "al plano del suelo, habitualmente a 1 m de altura) estima la proporción del área "
        "superficial ocupada por distintos componentes: suelo desnudo, rastrojos o mantillo, "
        "vegetación arvense y vegetación cultivada."
    )
    st.markdown(
        """
        ### ¿Cómo funciona y para qué se usa?
        * **Principio de análisis:** cada fotografía digital está compuesta por píxeles con información cromática. Al transformar los valores RGB al espacio **CIELAB** (luminancia y ejes cromáticos), se reduce el impacto de variaciones moderadas de iluminación frente a umbrales fijos en RGB puro.
        * **Calibración operativa:** el operario selecciona puntos representativos de cada **Tipo de Cobertura** en la imagen y el algoritmo asigna cada píxel a la categoría más cercana en el espacio de color, expresando el resultado como porcentaje del área total analizada.
        * **Usos principales:**
          * Evaluación de protección del suelo frente al impacto de la gota de lluvia, escorrentía y erosión hídrica.
          * Seguimiento de la dinámica de cobertura del cultivo, rastrojos/mantillo y enmalezamiento (**vegetación arvense**) en lotes experimentales o productivos.
          * Reducción de la subjetividad de las estimaciones visuales a ojo desnudo y obtención de datos numéricos reproducibles.

        ### Referencias bibliográficas
        * Campillo, C., Prieto, M. H., Daza, C., & Monino, M. J. (2008). Using digital images to characterize canopy coverage and light interception in processing tomato. *HortScience*, 43(6), 1780–1786.
        * Peña, J. M., et al. (2020). RGB image-derived indicators for spatial assessment of the weed pressure in maize and wheat fields. *Remote Sensing*, 12(18), 2982.
        * Rasmussen, J., Norremark, M., & Bibby, B. M. (2007). Assessment of leaf cover and crop soil cover in weed harrowing. *Proceedings of the 7th EWRS Workshop on Physical and Cultural Weed Control* (Orgprints 11007).
        """
    )

with tab_instructivo:
    st.subheader("Instructivo de uso")
    st.markdown(
        """
        1. **Cargá las fotos:** en la pestaña **Medición**, subí una o más fotografías cenitales en formato JPG o PNG.
        2. **Elegí el `Tipo de Cobertura`:** seleccioná una categoría (**Suelo**, **Rastrojos o mantillo**, **Vegetación arvense** o **Vegetación cultivada**).
        3. **Marcá el punto sobre la imagen:** hacé clic directamente sobre una zona clara y representativa de esa categoría en la fotografía. Repetí el paso para las demás categorías presentes en la foto.
        4. **Ajustá el radio de muestreo:** si necesitás promediar un entorno un poco más amplio o más puntual alrededor de cada clic, mové el control deslizante del radio en píxeles.
        5. **Revisá los resultados y descargá el CSV:** comprobá los porcentajes y la imagen segmentada de control en cada foto, y descargá la tabla final en formato CSV.
        """
    )
