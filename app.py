import io
import json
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

CRITERIOS = [
    "Suelo",
    "Rastrojos o mantillo",
    "Vegetación arvense",
    "Vegetación cultivada",
]

NIVELES = [1, 2, 3]

COLORES_RGB = {
    "Vegetación cultivada": (0, 255, 0),     # Verde brilloso
    "Vegetación arvense": (255, 255, 0),    # Amarillo
    "Suelo": (0, 0, 0),                     # Negro
    "Rastrojos o mantillo": (255, 0, 0),    # Rojo brilloso
}

# Sombra/fondo suave por criterio para los recuadros de selección
SOMBRA_CRITERIO = {
    "Vegetación cultivada": "rgba(0, 255, 0, 0.14)",
    "Vegetación arvense": "rgba(255, 255, 0, 0.22)",
    "Suelo": "rgba(0, 0, 0, 0.12)",
    "Rastrojos o mantillo": "rgba(255, 0, 0, 0.14)",
}

BORDE_CRITERIO = {
    "Vegetación cultivada": "#16a34a",
    "Vegetación arvense": "#ca8a04",
    "Suelo": "#111827",
    "Rastrojos o mantillo": "#dc2626",
}

if "muestras_ref" not in st.session_state:
    st.session_state.muestras_ref = {}  # "Suelo_1": (dx, dy)
if "centroides_guardados" not in st.session_state:
    st.session_state.centroides_guardados = {}  # "Suelo_1": [L, a, b]
if "seleccion_activa" not in st.session_state:
    st.session_state.seleccion_activa = "Suelo_1"
if "ultimo_clic_id" not in st.session_state:
    st.session_state.ultimo_clic_id = None


def parsear_clave(clave: str) -> tuple[str, int]:
    criterio, nivel_str = clave.rsplit("_", 1)
    return criterio, int(nivel_str)


def extraer_parche_lab(img_lab: np.ndarray, x: int, y: int, radio: int) -> np.ndarray:
    h, w, _ = img_lab.shape
    x0 = max(0, x - radio)
    x1 = min(w, x + radio + 1)
    y0 = max(0, y - radio)
    y1 = min(h, y + radio + 1)
    return img_lab[y0:y1, x0:x1].reshape(-1, 3)


def calcular_centroides_desde_imagen(
    rgb: np.ndarray,
    puntos_px: dict[str, tuple[int, int]],
    radio: int,
) -> dict[str, list[float]]:
    img_lab = color.rgb2lab(rgb)
    h, w, _ = rgb.shape
    centroides = {}
    for clave, (px, py) in puntos_px.items():
        px_c = min(max(0, int(px)), w - 1)
        py_c = min(max(0, int(py)), h - 1)
        parche = extraer_parche_lab(img_lab, px_c, py_c, radio)
        centroides[clave] = parche.mean(axis=0).astype(float).tolist()
    return centroides


def segmentar_con_centroides(
    rgb: np.ndarray,
    centroides_dict: dict[str, list[float]],
):
    """
    Clasifica cada píxel en espacio CIELAB según la distancia mínima
    a los centroides guardados (hasta 3 niveles por criterio).
    Suma los niveles usados de cada criterio; si no hay ninguno, asigna 0.0.
    """
    activas = [
        (clave, np.array(lab_vec, dtype=np.float32))
        for clave, lab_vec in centroides_dict.items()
        if parsear_clave(clave)[0] in CRITERIOS
    ]

    if not activas:
        zeros = {
            "pct_suelo_cubierto": 0.0,
            "pct_suelo": 0.0,
            "pct_rastrojos_o_mantillo": 0.0,
            "pct_vegetacion_arvense": 0.0,
            "pct_vegetacion_cultivada": 0.0,
        }
        return rgb.copy(), zeros

    img_lab = color.rgb2lab(rgb)
    h, w, _ = rgb.shape
    pixeles_lab = img_lab.reshape(-1, 3).astype(np.float32)

    criterios_slot = [parsear_clave(clave)[0] for clave, _ in activas]
    centroides_arr = np.stack([vec for _, vec in activas], axis=0)  # (M, 3)

    distancias = np.linalg.norm(pixeles_lab[None, :, :] - centroides_arr[:, None, :], axis=2)
    idx_min = np.argmin(distancias, axis=0)
    mascara_slot = idx_min.reshape(h, w)

    total = mascara_slot.size
    porc_criterio = {crit: 0.0 for crit in CRITERIOS}
    visual = np.zeros_like(rgb)

    for slot_idx, crit in enumerate(criterios_slot):
        mascara_s = mascara_slot == slot_idx
        porc_criterio[crit] += float(np.sum(mascara_s) / total * 100.0)
        visual[mascara_s] = COLORES_RGB[crit]

    pct_suelo = porc_criterio["Suelo"]
    pct_rastrojos = porc_criterio["Rastrojos o mantillo"]
    pct_arvense = porc_criterio["Vegetación arvense"]
    pct_cultivo = porc_criterio["Vegetación cultivada"]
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
        "La medición de la cobertura del suelo mediante fotografías (perpendiculares "
        "al plano del suelo, habitualmente a 1 m de altura) estima la proporción de la "
        "superficie ocupada por suelo, rastrojos o mantillo, vegetación arvense y "
        "vegetación cultivada."
    )
    st.markdown(
        """
        ### Espacio CIELAB y relación con ImageJ
        * **Qué es CIELAB:** es un espacio colorimétrico perceptual (CIE $L^*a^*b^*$) que separa la luminancia ($L^*$, brillo/oscuridad) de los ejes cromáticos ($a^*$, verde-rojo; $b^*$, azul-amarillo). A diferencia de RGB, reduce la mezcla directa entre iluminación y tono.
        * **Vínculo con ImageJ:** CIELAB no es exclusivo de un solo programa; se utiliza en flujos de análisis de imágenes científicas (incluidos complementos y conversiones de color en ImageJ/Fiji) y aquí se aplica de forma reproducible en Python.

        ### Escalas de trabajo
        * **Escala del punto marcador (px):** controla únicamente el tamaño visual del punto dibujado sobre la imagen de referencia para facilitar su lectura.
        * **Radio de muestreo cromático (px):** define el tamaño de la ventana cuadrada alrededor del punto clicado cuyos píxeles se promedian en CIELAB para estimar el tono de referencia.

        ### Aplicaciones
        * Evaluación de protección del suelo frente a la erosión hídrica.
        * Seguimiento de la cobertura del cultivo y los residuos o mantillo.
        * Cuantificación de la presencia de vegetación arvense en parcelas o lotes.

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
        1. **Cargá las fotos en Medición:** seleccioná una o más fotografías en formato JPG o PNG.
        2. **Elegí el nivel dentro del recuadro del Criterio:** cada criterio (**Suelo**, **Rastrojos o mantillo**, **Vegetación arvense**, **Vegetación cultivada**) tiene tres niveles (`_1`, `_2`, `_3`) para matices distintos.
        3. **Hacé clic sobre la foto:** marcá el tono correspondiente. Si usás varios niveles de un mismo criterio, sus porcentajes se suman; si no usás ninguno, queda en `0.00%`.
        4. **Ajustá las escalas:** usá *Escala del punto marcador* para ver mejor el punto y *Radio de muestreo cromático* para ampliar o achicar el promedio de color.
        5. **Guardá o reutilizá referencias:** descargá el archivo JSON de referencias para analizar la misma tanda o futuras fotografías sin recalibrar desde cero.
        6. **Exportá resultados:** descargá la imagen comparativa en PNG y la planilla en Excel (`.xlsx`).
        """
    )

with tab_medicion:
    archivos = st.file_uploader(
        "Cargar fotografías (JPG / PNG)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )

    # Cargar referencias guardadas desde JSON (para esta tanda o futuras)
    with st.expander("Referencias de color guardadas (cargar / exportar)", expanded=False):
        archivo_refs = st.file_uploader(
            "Cargar archivo de referencias (.json)",
            type=["json"],
            key="uploader_refs_json",
        )
        if archivo_refs is not None:
            try:
                datos_json = json.load(archivo_refs)
                if isinstance(datos_json, dict) and "centroides_lab" in datos_json:
                    st.session_state.centroides_guardados = {
                        k: [float(x) for x in v]
                        for k, v in datos_json["centroides_lab"].items()
                        if "_" in k and parsear_clave(k)[0] in CRITERIOS
                    }
                    st.success("Referencias cargadas correctamente.")
                else:
                    st.error("El JSON no tiene el formato esperado.")
            except Exception as exc:
                st.error(f"No se pudo leer el archivo JSON: {exc}")

        if st.session_state.centroides_guardados:
            payload_json = json.dumps(
                {
                    "espacio_color": "CIELAB",
                    "centroides_lab": st.session_state.centroides_guardados,
                },
                indent=2,
                ensure_ascii=False,
            )
            st.download_button(
                label="Guardar referencias actuales (.json)",
                data=payload_json,
                file_name="referencias_cobertura_cielab.json",
                mime="application/json",
            )

    if not archivos and not st.session_state.centroides_guardados:
        st.info("Cargá al menos una fotografía o un archivo de referencias (.json) para comenzar.")
    else:
        c_cfg1, c_cfg2 = st.columns(2)
        with c_cfg1:
            escala_punto = st.slider(
                "Escala del punto marcador (px)",
                min_value=2,
                max_value=20,
                value=6,
                help="Tamaño visual del punto sólido dibujado sobre la imagen.",
            )
        with c_cfg2:
            radio_muestreo = st.slider(
                "Radio de muestreo cromático (px)",
                min_value=2,
                max_value=25,
                value=8,
                help="Mitad del ancho de la ventana de píxeles promediada en CIELAB para cada clic.",
            )

        st.subheader("Criterio")
        st.caption(
            "Colores: Verde brilloso = Vegetación cultivada | Amarillo = Vegetación arvense | "
            "Negro = Suelo | Rojo brilloso = Rastrojos o mantillo"
        )

        # Recuadros por criterio con sombra de color de referencia y 3 niveles (_1, _2, _3)
        cols_crit = st.columns(4)
        for idx_c, crit in enumerate(CRITERIOS):
            sombra = SOMBRA_CRITERIO[crit]
            borde = BORDE_CRITERIO[crit]
            with cols_crit[idx_c]:
                st.markdown(
                    f"""
                    <div style="
                        background-color: {sombra};
                        border-left: 5px solid {borde};
                        border-radius: 8px;
                        padding: 10px 12px 6px 12px;
                        margin-bottom: 8px;
                    ">
                        <div style="font-weight: 700; font-size: 1rem; margin-bottom: 4px;">{crit}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                niveles_labels = [f"{crit}_{n}" for n in NIVELES]
                elegido = st.radio(
                    f"Niveles de {crit}",
                    options=niveles_labels,
                    index=niveles_labels.index(st.session_state.seleccion_activa)
                    if st.session_state.seleccion_activa in niveles_labels
                    else 0,
                    key=f"radio_{crit}",
                    label_visibility="collapsed",
                )
                if st.button(f"Activar {elegido}", key=f"btn_act_{crit}", use_container_width=True):
                    st.session_state.seleccion_activa = elegido
                    st.rerun()

        st.markdown(f"**Nivel activo para el próximo clic:** `{st.session_state.seleccion_activa}`")

        # Si hay fotografías, mostrar selector interactivo y recalcular centroides
        if archivos:
            img_base = Image.open(archivos[0]).convert("RGB")
            rgb_base = np.array(img_base)
            alto_orig, ancho_orig, _ = rgb_base.shape

            ancho_display = min(800, ancho_orig)
            escala_img = ancho_display / ancho_orig
            alto_display = max(1, int(alto_orig * escala_img))
            img_display = img_base.resize((ancho_display, alto_display))

            img_marcada = img_display.copy()
            dibujo = ImageDraw.Draw(img_marcada)
            for clave, (dx, dy) in st.session_state.muestras_ref.items():
                crit, _nivel = parsear_clave(clave)
                if 0 <= dx < ancho_display and 0 <= dy < alto_display:
                    col = COLORES_RGB[crit]
                    r = escala_punto
                    dibujo.ellipse((dx - r, dy - r, dx + r, dy + r), fill=col, outline=col)
                    dibujo.text(
                        (min(dx + r + 4, ancho_display - 140), max(dy - 8, 2)),
                        clave,
                        fill=col,
                    )

            coords = streamlit_image_coordinates(
                img_marcada,
                key="selector_cobertura_cenital",
                width=ancho_display,
                height=alto_display,
            )

            if coords is not None:
                clave_act = st.session_state.seleccion_activa
                clic_id = (clave_act, coords["x"], coords["y"])
                if clic_id != st.session_state.ultimo_clic_id:
                    st.session_state.ultimo_clic_id = clic_id
                    st.session_state.muestras_ref[clave_act] = (int(coords["x"]), int(coords["y"]))

                    puntos_orig = {
                        k: (int(dx / escala_img), int(dy / escala_img))
                        for k, (dx, dy) in st.session_state.muestras_ref.items()
                    }
                    st.session_state.centroides_guardados.update(
                        calcular_centroides_desde_imagen(rgb_base, puntos_orig, radio_muestreo)
                    )
                    st.rerun()

            if st.button("Limpiar muestras y referencias"):
                st.session_state.muestras_ref = {}
                st.session_state.centroides_guardados = {}
                st.session_state.ultimo_clic_id = None
                st.rerun()

        centroides_activos = st.session_state.centroides_guardados
        if len(centroides_activos) < 2:
            st.warning(
                "Marcá al menos dos referencias en total sobre la foto (o cargá un archivo .json) "
                "para calcular los porcentajes."
            )
        elif archivos:
            st.subheader("Resultados por fotografía")
            filas = []

            for archivo in archivos:
                img_pil = Image.open(archivo).convert("RGB")
                rgb_arr = np.array(img_pil)
                mezcla, met = segmentar_con_centroides(rgb_arr, centroides_activos)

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
                        caption="Fotografía procesada (Verde = Cultivo | Amarillo = Arvense | Negro = Suelo | Rojo = Rastrojos/mantillo)",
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
