import io
import json
import math
import os
from pathlib import Path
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

BASE_DIR = Path(__file__).resolve().parent

CRITERIOS = [
    "Suelo",
    "Rastrojos o mantillo",
    "Vegetación arvense",
    "Vegetación cultivada",
]
NIVELES = [1, 2, 3]

COLORES_RGB = {
    "Vegetación cultivada": (0, 255, 0),
    "Vegetación arvense": (255, 255, 0),
    "Suelo": (0, 0, 0),
    "Rastrojos o mantillo": (255, 0, 0),
}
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

ESTILO_INTA = {
    "institucion": "Instituto Nacional de Tecnología Agropecuaria",
    "subtitulo": "Argentina",
    "titulo_app": "Medición de la cobertura de suelos",
    "azul_primario": "#466183",
    "azul_secundario": "#768BA6",
    "azul_palido": "#A3B3C6",
    "celeste_fondo": "#E6EDF4",
    "gris_borde": "#DCE2EA",
    "texto": "#404040",
    "texto_suave": "#5F6B7A",
    "logo_candidatos": [
        "assets/logo_inta_blanco.png",
        "assets/logo_inta.png",
        "assets/logo_inta.jpg",
        "assets/logo_inta.jpeg",
        "assets/inta_logo.png",
    ],
}


def resolver_logo_inta(cfg):
    for rel in cfg.get("logo_candidatos", []):
        ruta = BASE_DIR / rel
        if ruta.is_file():
            return str(ruta)

    assets_dir = BASE_DIR / "assets"
    if assets_dir.is_dir():
        for arch in sorted(assets_dir.iterdir()):
            if arch.is_file() and arch.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                return str(arch)
    return None


def aplicar_identidad_inta(cfg):
    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700&display=swap');

            html, body, [class*="css"] {{
                font-family: 'Roboto', 'Arial', sans-serif;
                color: {cfg["texto"]};
            }}
            [data-testid="stAppViewContainer"],
            [data-testid="stHeader"] {{
                background-color: {cfg["celeste_fondo"]} !important;
            }}
            .block-container {{
                padding-top: 1.25rem;
                padding-bottom: 2.5rem;
                max-width: 1260px;
            }}

            /* Bandas institucionales por key de st.container */
            .st-key-inta_banda_superior {{
                background: {cfg["azul_primario"]} !important;
                border-bottom: 4px solid {cfg["azul_palido"]} !important;
                border-radius: 6px !important;
                padding: 16px 24px !important;
                margin-bottom: 1.2rem !important;
                box-sizing: border-box !important;
            }}
            .st-key-inta_banda_inferior {{
                margin-top: 2.5rem !important;
                background: {cfg["azul_primario"]} !important;
                border-top: 3px solid {cfg["azul_palido"]} !important;
                border-radius: 6px !important;
                padding: 12px 24px !important;
                min-height: 56px !important;
                box-sizing: border-box !important;
            }}

            .inta-banner-left {{
                border-left: 2px solid #FFFFFF;
                padding-left: 16px;
            }}
            .inta-title {{
                margin: 0;
                font-size: 1.55rem;
                font-weight: 700;
                color: #FFFFFF !important;
                line-height: 1.2;
            }}
            .inta-subtitle {{
                margin: 3px 0 0 0;
                font-size: 0.9rem;
                font-weight: 300;
                color: #FFFFFF !important;
            }}
            .inta-footer-text {{
                font-size: 0.85rem;
                font-weight: 400;
                color: #FFFFFF !important;
                margin: 0 !important;
                padding: 2px 0 !important;
                line-height: 1.4 !important;
            }}
            .inta-footer-right-text {{
                font-size: 0.85rem;
                font-weight: 400;
                color: #FFFFFF !important;
                margin: 0 !important;
                padding: 2px 0 !important;
                line-height: 1.4 !important;
                text-align: right;
                white-space: nowrap;
            }}

            /* Imagenes dentro de las bandas INTA: preservar proporcion */
            .st-key-inta_banda_superior [data-testid="stImage"],
            .st-key-inta_banda_superior img {{
                max-height: 52px !important;
                height: auto !important;
                width: auto !important;
                object-fit: contain;
                margin-left: auto;
            }}
            .st-key-inta_banda_inferior [data-testid="stImage"],
            .st-key-inta_banda_inferior img {{
                max-height: 30px !important;
                height: auto !important;
                width: auto !important;
                object-fit: contain;
                margin: 0 0 0 auto !important;
            }}

            /* Pestanas sobrias */
            .stTabs [data-baseweb="tab-list"] {{
                gap: 6px;
                border-bottom: 1px solid {cfg["azul_palido"]};
                margin-bottom: 1rem;
            }}
            .stTabs [data-baseweb="tab"] {{
                font-weight: 500;
                color: {cfg["texto_suave"]};
                padding: 8px 16px;
            }}
            .stTabs [aria-selected="true"] {{
                color: {cfg["azul_primario"]} !important;
                font-weight: 700 !important;
                border-bottom: 3px solid {cfg["azul_primario"]} !important;
            }}

            /* Botones sobrios */
            .stDownloadButton > button,
            .stButton > button[kind="primary"] {{
                background-color: {cfg["azul_primario"]};
                color: #FFFFFF;
                border: none;
                border-radius: 4px;
                font-weight: 500;
            }}
            .stDownloadButton > button:hover,
            .stButton > button[kind="primary"]:hover {{
                background-color: {cfg["azul_secundario"]};
                color: #FFFFFF;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_cabecera_inta(cfg):
    logo_path = resolver_logo_inta(cfg)
    with st.container(key="inta_banda_superior"):
        col_txt, col_logo = st.columns([4, 1], vertical_alignment="center")
        with col_txt:
            st.markdown(
                f"""
                <div class="inta-banner-left">
                    <h1 class="inta-title">{cfg["titulo_app"]}</h1>
                    <p class="inta-subtitle">{cfg["institucion"]} · {cfg["subtitulo"]}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_logo:
            if logo_path:
                st.image(logo_path, use_container_width=False)


def render_pie_inta(cfg):
    logo_path = resolver_logo_inta(cfg)
    with st.container(key="inta_banda_inferior"):
        col_izq, col_der = st.columns([3, 2], vertical_alignment="center")
        with col_izq:
            st.markdown(
                f'<p class="inta-footer-text">{cfg["institucion"]} — {cfg["subtitulo"]}</p>',
                unsafe_allow_html=True,
            )
        with col_der:
            if logo_path:
                c_lbl, c_img = st.columns([3, 1], vertical_alignment="center")
                with c_lbl:
                    st.markdown(
                        f'<p class="inta-footer-right-text">{cfg["titulo_app"]}</p>',
                        unsafe_allow_html=True,
                    )
                with c_img:
                    st.image(logo_path, use_container_width=False)
            else:
                st.markdown(
                    f'<p class="inta-footer-right-text">{cfg["titulo_app"]}</p>',
                    unsafe_allow_html=True,
                )


aplicar_identidad_inta(ESTILO_INTA)
render_cabecera_inta(ESTILO_INTA)

st.session_state.setdefault("muestras_ref", {})
st.session_state.setdefault("centroides_guardados", {})
st.session_state.setdefault("seleccion_activa", "Suelo_1")
st.session_state.setdefault("modo_clic", "Criterio")
st.session_state.setdefault("regla_pts", {})
st.session_state.setdefault("ultimo_clic_id", None)
st.session_state.setdefault("centros_por_foto", {})


def parsear_clave(clave):
    if "_" not in clave:
        return None, None
    criterio, nivel_str = clave.rsplit("_", 1)
    if criterio not in CRITERIOS:
        return None, None
    try:
        return criterio, int(nivel_str)
    except ValueError:
        return None, None


def extraer_parche_lab(img_lab, x, y, radio):
    h, w, _ = img_lab.shape
    x0, x1 = max(0, x - radio), min(w, x + radio + 1)
    y0, y1 = max(0, y - radio), min(h, y + radio + 1)
    parche = img_lab[y0:y1, x0:x1]
    if parche.size == 0:
        return img_lab[min(max(0, y), h - 1), min(max(0, x), w - 1)].reshape(1, 3)
    return parche.reshape(-1, 3)


def calcular_centroides_desde_imagen(rgb, puntos_px, radio):
    img_lab = color.rgb2lab(rgb).astype(np.float32)
    h, w, _ = img_lab.shape
    centroides = {}
    for clave, (px, py) in puntos_px.items():
        crit, _ = parsear_clave(clave)
        if crit is None:
            continue
        px_c = min(max(0, int(px)), w - 1)
        py_c = min(max(0, int(py)), h - 1)
        vec = extraer_parche_lab(img_lab, px_c, py_c, radio).mean(axis=0)
        if np.all(np.isfinite(vec)):
            centroides[clave] = [float(vec[0]), float(vec[1]), float(vec[2])]
    return centroides


def construir_mascara_cuadrado(h, w, cx, cy, lado_px):
    mitad = max(1, int(lado_px) // 2)
    x0, x1 = max(0, cx - mitad), min(w, cx + mitad)
    y0, y1 = max(0, cy - mitad), min(h, cy + mitad)
    mask = np.zeros((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def segmentar_en_area(rgb, centroides_dict, roi_mask, chunk_size=250_000):
    total_roi = int(np.sum(roi_mask))
    if total_roi == 0:
        zeros = {
            "pct_suelo_cubierto": 0.0,
            "pct_suelo": 0.0,
            "pct_rastrojos_o_mantillo": 0.0,
            "pct_vegetacion_arvense": 0.0,
            "pct_vegetacion_cultivada": 0.0,
            "pixeles_analizados": 0,
        }
        return rgb.copy(), zeros

    activas = []
    for clave, lab_vec in centroides_dict.items():
        crit, _ = parsear_clave(clave)
        if crit and isinstance(lab_vec, (list, tuple)) and len(lab_vec) == 3:
            arr = np.asarray(lab_vec, dtype=np.float32)
            if np.all(np.isfinite(arr)):
                activas.append((crit, arr))

    if not activas:
        zeros = {
            "pct_suelo_cubierto": 0.0,
            "pct_suelo": 0.0,
            "pct_rastrojos_o_mantillo": 0.0,
            "pct_vegetacion_arvense": 0.0,
            "pct_vegetacion_cultivada": 0.0,
            "pixeles_analizados": total_roi,
        }
        return rgb.copy(), zeros

    img_lab = color.rgb2lab(rgb).astype(np.float32)
    h, w, _ = rgb.shape
    pixeles_lab = img_lab.reshape(-1, 3)
    idx_roi = np.flatnonzero(roi_mask.reshape(-1))
    px_roi = pixeles_lab[idx_roi]

    centroides_arr = np.stack([v for _, v in activas], axis=0)
    criterios_slot = [c for c, _ in activas]

    asignacion_roi = np.empty(idx_roi.size, dtype=np.int32)
    for ini in range(0, idx_roi.size, chunk_size):
        fin = min(ini + chunk_size, idx_roi.size)
        bloque = px_roi[ini:fin]
        diff = bloque[:, None, :] - centroides_arr[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        asignacion_roi[ini:fin] = np.argmin(dist2, axis=1)

    mascara_full = np.full(h * w, -1, dtype=np.int32)
    mascara_full[idx_roi] = asignacion_roi
    mascara_2d = mascara_full.reshape(h, w)

    porc_criterio = {crit: 0.0 for crit in CRITERIOS}
    visual = np.zeros_like(rgb, dtype=np.uint8)

    for slot_idx, crit in enumerate(criterios_slot):
        sel = mascara_2d == slot_idx
        cnt = int(np.sum(sel))
        if cnt > 0:
            porc_criterio[crit] += (cnt / total_roi) * 100.0
            visual[sel] = COLORES_RGB[crit]

    mezcla = np.clip(
        0.55 * rgb.astype(np.float32) + 0.45 * visual.astype(np.float32),
        0,
        255,
    ).astype(np.uint8)

    fuera = ~roi_mask
    if np.any(fuera):
        mezcla[fuera] = (rgb[fuera].astype(np.float32) * 0.35).astype(np.uint8)

    out_pil = Image.fromarray(mezcla)
    ys, xs = np.where(roi_mask)
    if ys.size > 0:
        draw = ImageDraw.Draw(out_pil)
        draw.rectangle(
            [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            outline=(255, 255, 255),
            width=3,
        )

    pct_suelo = porc_criterio["Suelo"]
    pct_rastrojos = porc_criterio["Rastrojos o mantillo"]
    pct_arvense = porc_criterio["Vegetación arvense"]
    pct_cultivo = porc_criterio["Vegetación cultivada"]
    pct_cubierto = pct_rastrojos + pct_arvense + pct_cultivo

    metricas = {
        "pct_suelo_cubierto": round(pct_cubierto, 2),
        "pct_suelo": round(pct_suelo, 2),
        "pct_rastrojos_o_mantillo": round(pct_rastrojos, 2),
        "pct_vegetacion_arvense": round(pct_arvense, 2),
        "pct_vegetacion_cultivada": round(pct_cultivo, 2),
        "pixeles_analizados": total_roi,
    }
    return np.array(out_pil), metricas


def construir_comparativa_png(img_orig, img_proc_arr, nombre):
    orig_rgb = img_orig.convert("RGB")
    proc_pil = Image.fromarray(img_proc_arr).convert("RGB")
    w1, h1 = orig_rgb.size
    proc_resized = proc_pil.resize((w1, h1))

    margen_sup, separador = 36, 12
    lienzo = Image.new("RGB", (w1 * 2 + separador, h1 + margen_sup), (255, 255, 255))
    dib = ImageDraw.Draw(lienzo)
    dib.text((10, 10), f"Original - {nombre}", fill=(0, 0, 0))
    dib.text((w1 + separador + 10, 10), f"Procesada - {nombre}", fill=(0, 0, 0))

    lienzo.paste(orig_rgb, (0, margen_sup))
    lienzo.paste(proc_resized, (w1 + separador, margen_sup))

    buf = io.BytesIO()
    lienzo.save(buf, format="PNG")
    return buf.getvalue()


def construir_excel_bytes(df):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Cobertura_Suelos")
    return buf.getvalue()


def activar_nivel(nivel_label):
    st.session_state.seleccion_activa = nivel_label
    st.session_state.modo_clic = "Criterio"


tab_fundamentos, tab_instrucciones, tab_medicion = st.tabs(
    ["Fundamentos", "Instrucciones de uso", "Medición"]
)

with tab_fundamentos:
    st.subheader("Fundamentos")
    st.write(
        "La medición de la cobertura del suelo mediante fotografías (perpendiculares "
        "al plano del suelo, habitualmente a 1 m de altura) estima la proporción ocupada "
        "por suelo, rastrojos o mantillo, vegetación arvense y vegetación cultivada."
    )
    st.markdown(
        """
        ### Espacio CIELAB y relación con ImageJ
        * **CIELAB (CIE L*a*b*):** separa luminancia (L*) de ejes cromáticos (a*, b*). Es un estándar colorimétrico usado en análisis científico (incluidos flujos y complementos de ImageJ/Fiji).

        ### Escala por regla y área cuadrada
        * **Escala del punto marcador (px):** tamaño visual del punto sobre la foto.
        * **Radio de muestreo cromático (px):** ventana promediada en CIELAB alrededor de cada clic.
        * **Cuadrado desde regla:** dos clics sobre los extremos de la regla física más su longitud en cm definen px/cm para construir un cuadrado de lado conocido en cm.

        ### Aplicaciones
        * Evaluación de protección del suelo frente a la erosión hídrica.
        * Seguimiento de la cobertura del cultivo y los residuos o mantillo.
        * Cuantificación de vegetación arvense en parcelas o lotes.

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
        ### 1. Cargar las fotografías
        * Andá a **Medición**, hacé clic en **Cargar fotografías (JPG / PNG)** y seleccioná las imágenes del lote. La primera foto actúa como referencia inicial de calibración.

        ### 2. Calibrar regla y criterios en la foto inicial
        * Si usás **Cuadrado desde regla**, ingresá el largo de la regla y el lado del cuadrado en cm, marcá **Regla_1** y **Regla_2** y ubicá el centro.
        * Seleccioná un nivel (_1, _2, _3) dentro del recuadro del criterio (**Suelo**, **Rastrojos o mantillo**, **Vegetación arvense**, **Vegetación cultivada**) y hacé clic sobre la foto. Varios niveles de un mismo criterio se suman; si no se marca ninguno, queda en 0.00%.

        ### 3. Reutilizar referencias y ajustar centros
        * Podés guardar o cargar centroides en formato .json.
        * En cada foto del lote podés ajustar las coordenadas Centro X y Centro Y para desplazar el cuadrado de análisis.

        ### 4. Exportar resultados
        * Descargá cada comparativa en **PNG** y la planilla completa en **Excel (.xlsx)**.
        """
    )

with tab_medicion:
    archivos = st.file_uploader(
        "Cargar fotografías (JPG / PNG)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )

    with st.expander("Referencias de color guardadas (cargar / exportar)", expanded=False):
        archivo_refs = st.file_uploader("Cargar archivo de referencias (.json)", type=["json"], key="uploader_refs_json")
        if archivo_refs is not None:
            try:
                datos_json = json.load(archivo_refs)
                if isinstance(datos_json, dict) and isinstance(datos_json.get("centroides_lab"), dict):
                    validos = {}
                    for k, v in datos_json["centroides_lab"].items():
                        crit, _ = parsear_clave(k)
                        if crit and isinstance(v, list) and len(v) == 3:
                            arr = np.asarray(v, dtype=np.float32)
                            if np.all(np.isfinite(arr)):
                                validos[k] = [float(x) for x in v]
                    st.session_state.centroides_guardados = validos
                    st.success("Referencias cargadas correctamente.")
            except Exception as exc:
                st.error(f"No se pudo leer el JSON: {exc}")

        if st.session_state.centroides_guardados:
            payload_json = json.dumps(
                {"espacio_color": "CIELAB", "centroides_lab": st.session_state.centroides_guardados},
                indent=2,
                ensure_ascii=False,
            )
            st.download_button(
                "Guardar referencias actuales (.json)",
                data=payload_json,
                file_name="referencias_cobertura_cielab.json",
                mime="application/json",
            )

    if not archivos and not st.session_state.centroides_guardados:
        st.info("Cargá al menos una fotografía o un archivo de referencias (.json) para comenzar.")
    else:
        c_cfg1, c_cfg2, c_cfg3 = st.columns(3)
        with c_cfg1:
            escala_punto = st.slider("Escala del punto marcador (px)", 2, 20, 6)
        with c_cfg2:
            radio_muestreo = st.slider("Radio de muestreo cromático (px)", 2, 25, 8)
        with c_cfg3:
            modo_area = st.radio("Área de cálculo", ["Imagen completa", "Cuadrado desde regla"], horizontal=True)

        px_por_cm = None
        lado_cuadrado_cm = None
        if modo_area == "Cuadrado desde regla":
            r1, r2, r3, r4 = st.columns(4)
            with r1:
                largo_regla_cm = st.number_input("Largo de la regla (cm)", min_value=1.0, max_value=300.0, value=30.0, step=1.0)
            with r2:
                lado_cuadrado_cm = st.number_input("Lado del cuadrado (cm)", min_value=5.0, max_value=300.0, value=40.0, step=5.0)
            with r3:
                if st.button("Marcar Regla_1", use_container_width=True):
                    st.session_state.modo_clic = "Regla_1"
                if st.button("Marcar Regla_2", use_container_width=True):
                    st.session_state.modo_clic = "Regla_2"
            with r4:
                if st.button("Marcar Centro (Foto Ref.)", use_container_width=True):
                    st.session_state.modo_clic = "Centro_cuadrado"
                if st.button("Volver a Criterio", use_container_width=True):
                    st.session_state.modo_clic = "Criterio"

        st.subheader("Criterio")
        cols_crit = st.columns(4)
        for idx_c, crit in enumerate(CRITERIOS):
            with cols_crit[idx_c]:
                st.markdown(
                    f"""
                    <div style="
                        background-color: {SOMBRA_CRITERIO[crit]};
                        border-left: 5px solid {BORDE_CRITERIO[crit]};
                        border-radius: 8px;
                        padding: 10px 12px 6px 12px;
                        margin-bottom: 8px;
                    ">
                        <div style="font-weight: 700; font-size: 1rem;">{crit}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                niveles_labels = [f"{crit}_{n}" for n in NIVELES]
                elegido = st.radio(
                    f"Niveles de {crit}",
                    options=niveles_labels,
                    key=f"radio_{crit}",
                    label_visibility="collapsed",
                )
                st.button(
                    f"Activar {elegido}",
                    key=f"btn_act_{crit}",
                    use_container_width=True,
                    on_click=activar_nivel,
                    args=(elegido,),
                )

        if st.session_state.modo_clic == "Criterio":
            st.markdown(f"**Modo de clic:** Criterio — `{st.session_state.seleccion_activa}`")
        else:
            st.markdown(f"**Modo de clic:** `{st.session_state.modo_clic}`")

        if archivos:
            foto_ref_nombre = archivos[0].name
            st.subheader(f"Fotografía de Referencia Inicial: {foto_ref_nombre}")
            st.caption("Marcá acá los puntos de referencia de color y la regla. Se aplicarán a las demás fotos.")

            archivos[0].seek(0)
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
                crit, _ = parsear_clave(clave)
                if crit and 0 <= dx < ancho_display and 0 <= dy < alto_display:
                    col = COLORES_RGB[crit]
                    r = escala_punto
                    dibujo.ellipse((dx - r, dy - r, dx + r, dy + r), fill=col, outline=col)
                    dibujo.text((min(dx + r + 4, ancho_display - 140), max(dy - 8, 2)), clave, fill=col)

            regla = st.session_state.regla_pts
            if "Regla_1" in regla:
                x1, y1 = regla["Regla_1"]
                dibujo.ellipse((x1 - 5, y1 - 5, x1 + 5, y1 + 5), fill=(0, 200, 255))
            if "Regla_2" in regla:
                x2, y2 = regla["Regla_2"]
                dibujo.ellipse((x2 - 5, y2 - 5, x2 + 5, y2 + 5), fill=(0, 200, 255))
            if "Regla_1" in regla and "Regla_2" in regla:
                x1, y1 = regla["Regla_1"]
                x2, y2 = regla["Regla_2"]
                dibujo.line((x1, y1, x2, y2), fill=(0, 200, 255), width=3)
                dist_orig = math.hypot((x2 - x1) / escala_img, (y2 - y1) / escala_img)
                if dist_orig > 0 and modo_area == "Cuadrado desde regla":
                    px_por_cm = dist_orig / float(largo_regla_cm)

            if foto_ref_nombre not in st.session_state.centros_por_foto:
                st.session_state.centros_por_foto[foto_ref_nombre] = (ancho_display // 2, alto_display // 2)

            centro_disp = st.session_state.centros_por_foto[foto_ref_nombre]
            if modo_area == "Cuadrado desde regla" and px_por_cm and centro_disp:
                lado_px_disp = lado_cuadrado_cm * px_por_cm * escala_img
                mitad_d = lado_px_disp / 2.0
                cx_d, cy_d = centro_disp
                dibujo.rectangle(
                    [cx_d - mitad_d, cy_d - mitad_d, cx_d + mitad_d, cy_d + mitad_d],
                    outline=(255, 255, 255),
                    width=3,
                )
                dibujo.ellipse((cx_d - 4, cy_d - 4, cx_d + 4, cy_d + 4), fill=(255, 255, 255))

            coords = streamlit_image_coordinates(
                img_marcada,
                key="selector_cobertura_cenital",
                width=ancho_display,
                height=alto_display,
            )

            if coords is not None:
                cx_click, cy_click = int(coords["x"]), int(coords["y"])
                clic_id = (st.session_state.modo_clic, st.session_state.seleccion_activa, cx_click, cy_click)
                if clic_id != st.session_state.ultimo_clic_id:
                    st.session_state.ultimo_clic_id = clic_id
                    modo_c = st.session_state.modo_clic
                    if modo_c in ("Regla_1", "Regla_2"):
                        st.session_state.regla_pts[modo_c] = (cx_click, cy_click)
                        st.session_state.modo_clic = "Criterio"
                    elif modo_c == "Centro_cuadrado":
                        st.session_state.centros_por_foto[foto_ref_nombre] = (cx_click, cy_click)
                        st.session_state.modo_clic = "Criterio"
                    else:
                        clave_act = st.session_state.seleccion_activa
                        st.session_state.muestras_ref[clave_act] = (cx_click, cy_click)
                        puntos_orig = {
                            k: (int(dx / escala_img), int(dy / escala_img))
                            for k, (dx, dy) in st.session_state.muestras_ref.items()
                        }
                        st.session_state.centroides_guardados.update(
                            calcular_centroides_desde_imagen(rgb_base, puntos_orig, radio_muestreo)
                        )
                    st.rerun()

            if st.button("Limpiar muestras, regla y cuadrado"):
                st.session_state.muestras_ref = {}
                st.session_state.centroides_guardados = {}
                st.session_state.regla_pts = {}
                st.session_state.centros_por_foto = {}
                st.session_state.ultimo_clic_id = None
                st.rerun()

        centroides_activos = st.session_state.centroides_guardados
        if len(centroides_activos) < 2:
            st.warning("Marcá al menos dos referencias de color en la foto de referencia inicial para calcular.")
        elif modo_area == "Cuadrado desde regla" and (px_por_cm is None or centro_disp is None):
            st.warning("Marcá Regla_1, Regla_2 y el Centro sobre la foto de referencia.")
        elif archivos:
            st.subheader("Análisis del lote de fotografías")
            filas = []

            for idx_f, archivo in enumerate(archivos):
                archivo.seek(0)
                img_pil = Image.open(archivo).convert("RGB")
                rgb_arr = np.array(img_pil)
                h_i, w_i, _ = rgb_arr.shape

                if archivo.name not in st.session_state.centros_por_foto:
                    st.session_state.centros_por_foto[archivo.name] = st.session_state.centros_por_foto.get(
                        foto_ref_nombre, (ancho_display // 2, alto_display // 2)
                    )

                c_f_disp = st.session_state.centros_por_foto[archivo.name]

                if modo_area == "Cuadrado desde regla" and px_por_cm:
                    cx_orig = int(c_f_disp[0] / escala_img)
                    cy_orig = int(c_f_disp[1] / escala_img)
                    lado_px_orig = int(round(lado_cuadrado_cm * px_por_cm))
                    roi_mask = construir_mascara_cuadrado(h_i, w_i, cx_orig, cy_orig, lado_px_orig)
                else:
                    roi_mask = np.ones((h_i, w_i), dtype=bool)

                mezcla, met = segmentar_en_area(rgb_arr, centroides_activos, roi_mask)

                es_ref = " (Referencia)" if idx_f == 0 else ""
                with st.expander(f"{archivo.name}{es_ref} — Suelo cubierto: {met['pct_suelo_cubierto']}%", expanded=True):
                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("% Suelo cubierto", f"{met['pct_suelo_cubierto']}%")
                    m2.metric("% Suelo", f"{met['pct_suelo']}%")
                    m3.metric("% Rastrojos o mantillo", f"{met['pct_rastrojos_o_mantillo']}%")
                    m4.metric("% Vegetación arvense", f"{met['pct_vegetacion_arvense']}%")
                    m5.metric("% Vegetación cultivada", f"{met['pct_vegetacion_cultivada']}%")

                    if modo_area == "Cuadrado desde regla":
                        c_ajust1, c_ajust2 = st.columns([1, 4])
                        with c_ajust1:
                            x_in = st.number_input(f"Centro X (px) - {archivo.name}", 0, ancho_display, int(c_f_disp[0]), key=f"x_in_{archivo.name}")
                            y_in = st.number_input(f"Centro Y (px) - {archivo.name}", 0, alto_display, int(c_f_disp[1]), key=f"y_in_{archivo.name}")
                            if (x_in, y_in) != c_f_disp:
                                st.session_state.centros_por_foto[archivo.name] = (x_in, y_in)
                                st.rerun()
                        with c_ajust2:
                            st.write("**Ajustar centro por coordenadas:**")
                            st.caption("El cuadrado de análisis se recalcula con la calibración cromática inicial.")

                    c_izq, c_der = st.columns(2)
                    c_izq.image(img_pil, caption="Fotografía original", use_container_width=True)
                    c_der.image(mezcla, caption="Fotografía procesada", use_container_width=True)

                    comp_png = construir_comparativa_png(img_pil, mezcla, archivo.name)
                    nombre_sin_ext = archivo.name.rsplit(".", 1)[0]
                    st.download_button(
                        f"Descargar comparativa ({nombre_sin_ext}_comparativa.png)",
                        data=comp_png,
                        file_name=f"{nombre_sin_ext}_comparativa.png",
                        mime="image/png",
                        key=f"dl_img_{archivo.name}",
                    )

                filas.append({
                    "fotografia": archivo.name,
                    "es_referencia": "Sí" if idx_f == 0 else "No",
                    "modo_area": modo_area,
                    "centro_x_disp": c_f_disp[0],
                    "centro_y_disp": c_f_disp[1],
                    "lado_cuadrado_cm": lado_cuadrado_cm if modo_area == "Cuadrado desde regla" else None,
                    "px_por_cm": round(px_por_cm, 2) if px_por_cm else None,
                    **met,
                })

            df_res = pd.DataFrame(filas)
            st.subheader("Planilla de resultados")
            st.dataframe(df_res, use_container_width=True, hide_index=True)

            st.download_button(
                "Descargar planilla en Excel (.xlsx)",
                data=construir_excel_bytes(df_res),
                file_name="medicion_cobertura_suelos.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

render_pie_inta(ESTILO_INTA)
