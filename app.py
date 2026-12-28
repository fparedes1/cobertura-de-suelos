import base64
import mimetypes


def _logo_data_uri(logo_path: str | None) -> str | None:
    if not logo_path or not os.path.exists(logo_path):
        return None
    mime, _ = mimetypes.guess_type(logo_path)
    mime = mime or "image/png"
    with open(logo_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def aplicar_identidad_inta(cfg: dict) -> None:
    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700&display=swap');

            html, body, [class*="css"] {{
                font-family: 'Roboto', 'Arial', sans-serif;
                color: {cfg["texto"]};
            }}
            .block-container {{
                padding-top: 1.25rem;
                padding-bottom: 2.5rem;
                max-width: 1260px;
            }}

            /* Banda superior */
            .inta-banner {{
                background: {cfg["azul_primario"]};
                border-bottom: 4px solid {cfg["azul_palido"]};
                border-radius: 6px;
                padding: 16px 24px;
                margin-bottom: 1.2rem;
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 20px;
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
                color: #FFFFFF;
            }}
            .inta-logo-top {{
                height: 46px;
                width: auto;
                max-width: 240px;
                object-fit: contain;
                display: block;
                flex-shrink: 0;
            }}

            /* Pestañas sobrias */
            .stTabs [data-baseweb="tab-list"] {{
                gap: 6px;
                border-bottom: 1px solid {cfg["gris_borde"]};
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

            /* Banda inferior más fina que la superior */
            .inta-footer {{
                margin-top: 2.5rem;
                background: {cfg["azul_primario"]};
                border-top: 3px solid {cfg["azul_palido"]};
                border-radius: 6px;
                padding: 8px 20px;
                min-height: 42px;
                font-size: 0.8rem;
                color: #FFFFFF;
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 16px;
            }}
            .inta-footer-right {{
                display: flex;
                align-items: center;
                gap: 12px;
                color: #FFFFFF;
            }}
            .inta-logo-footer {{
                height: 26px;
                width: auto;
                max-width: 150px;
                object-fit: contain;
                display: block;
                flex-shrink: 0;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_cabecera_inta(cfg: dict) -> None:
    logo_uri = _logo_data_uri(cfg.get("logo_path"))
    logo_html = (
        f'<img class="inta-logo-top" src="{logo_uri}" alt="Logo {cfg["institucion"]}">'
        if logo_uri
        else ""
    )
    st.markdown(
        f"""
        <div class="inta-banner">
            <div class="inta-banner-left">
                <div>
                    <h1 class="inta-title">{cfg["titulo_app"]}</h1>
                    <p class="inta-subtitle">{cfg["institucion"]} · {cfg["subtitulo"]}</p>
                </div>
            </div>
            {logo_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pie_inta(cfg: dict) -> None:
    logo_uri = _logo_data_uri(cfg.get("logo_path"))
    logo_html = (
        f'<img class="inta-logo-footer" src="{logo_uri}" alt="Logo {cfg["institucion"]}">'
        if logo_uri
        else ""
    )
    st.markdown(
        f"""
        <div class="inta-footer">
            <span>{cfg["institucion"]} — {cfg["subtitulo"]}</span>
            <div class="inta-footer-right">
                <span>{cfg["titulo_app"]}</span>
                {logo_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
