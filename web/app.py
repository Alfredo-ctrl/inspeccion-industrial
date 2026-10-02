import os
import sys
import numpy as np
import gradio as gr
from PIL import Image
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H5_PATH = os.path.join(BASE_DIR, "modelo_inspeccion_industrial.h5")
KERAS_PATH = os.path.join(BASE_DIR, "models", "final_model.keras")
HF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelo_inspeccion_industrial.h5")
MODEL_PATH = next((p for p in [H5_PATH, HF_PATH, KERAS_PATH] if os.path.exists(p)), H5_PATH)
IMG_SIZE = 128

model = None

def get_model():
    global model
    if model is None:
        if os.path.exists(H5_PATH):
            model = keras.models.load_model(H5_PATH)
        elif os.path.exists(KERAS_PATH):
            model = keras.models.load_model(KERAS_PATH)
        elif os.path.exists(HF_PATH):
            model = keras.models.load_model(HF_PATH)
        else:
            raise FileNotFoundError(f"No se encontró el modelo entrenado en {H5_PATH} ni {KERAS_PATH}")
    return model


def predict(image):
    if image is None:
        empty_html = """
        <div style="padding: 28px; border-radius: 8px; background: #0B0F17; border: 1px dashed #334155; text-align: center; color: #64748B; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
            <div style="font-size: 13px; letter-spacing: 0.08em; text-transform: uppercase;">Sin señal de imagen</div>
            <div style="font-size: 12px; margin-top: 6px; color: #475569;">Carga una fotografía de la pieza de fundición o selecciona un ejemplo de prueba.</div>
        </div>
        """
        detail_empty = """
        <div style="padding: 16px; background: #0B0F17; border-radius: 8px; border: 1px solid #1E293B; color: #64748B; font-size: 12px; line-height: 1.8;">
            <span style="color: #475569;">Esperando entrada para telemetría de inspección...</span>
        </div>
        """
        return empty_html, detail_empty

    m = get_model()

    if isinstance(image, np.ndarray):
        img = Image.fromarray(image).convert("RGB")
    else:
        img = image.convert("RGB")

    img_resized = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img_resized, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)

    pred = float(m.predict(img_array, verbose=0)[0][0])

    if pred > 0.5:
        label = "CORRECTA"
        confidence = pred
        status_color = "#10B981"
        bg_card = "#041B11"
        border_card = "#064E3B"
        badge_text = "CONFORME · CONTROL APROBADO"
        diagnostic_text = "La pieza no presenta defectos superficiales severos detectables. Apta para ensamble."
        risk_note = "Riesgo de falso positivo bajo. Inspección automática concluida con éxito."
    else:
        label = "DEFECTUOSA"
        confidence = 1.0 - pred
        status_color = "#EF4444"
        bg_card = "#1F0808"
        border_card = "#7F1D1D"
        badge_text = "NO CONFORME · PIEZA RECHAZADA"
        diagnostic_text = "Anomalía detectada en superficie de fundición (posible poro, rebaba, grieta o fisura)."
        risk_note = "ALERTA INDUSTRIAL: Clasificada como defectuosa para evitar que un defecto pase el filtro de calidad."

    confidence_pct = f"{confidence * 100:.2f}%"

    result_html = f"""
    <div style="
        padding: 24px;
        border-radius: 10px;
        background: {bg_card};
        border: 1px solid {border_card};
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
    ">
        <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px;">
            <div style="display: flex; align-items: center; gap: 8px;">
                <div style="width: 10px; height: 10px; border-radius: 50%; background: {status_color}; box-shadow: 0 0 10px {status_color};"></div>
                <span style="color: {status_color}; font-size: 11px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase;">{badge_text}</span>
            </div>
            <span style="color: #64748B; font-size: 11px; font-family: monospace;">ISO-9001 AI AUDIT</span>
        </div>

        <div style="color: {status_color}; font-size: 34px; font-weight: 800; letter-spacing: 0.04em; margin-bottom: 6px;">
            {label}
        </div>

        <div style="display: flex; justify-content: space-between; align-items: baseline; margin-top: 14px;">
            <span style="color: #94A3B8; font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600;">Nivel de Confianza</span>
            <span style="color: #F1F5F9; font-size: 26px; font-weight: 700; font-variant-numeric: tabular-nums;">{confidence_pct}</span>
        </div>

        <div style="margin-top: 10px; background: #0F172A; border-radius: 4px; height: 8px; overflow: hidden; border: 1px solid #1E293B;">
            <div style="
                height: 100%;
                width: {confidence * 100}%;
                background: {status_color};
                border-radius: 4px;
                transition: width 0.4s cubic-bezier(0.16, 1, 0.3, 1);
            "></div>
        </div>
    </div>
    """

    detail_html = f"""
    <div style="
        padding: 18px;
        background: #0B0F17;
        border-radius: 10px;
        border: 1px solid #1E293B;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        color: #94A3B8;
        font-size: 12px;
        line-height: 1.8;
    ">
        <div style="display: flex; justify-content: space-between; border-bottom: 1px solid #1E293B; padding-bottom: 6px; margin-bottom: 8px;">
            <span style="color: #64748B;">Arquitectura Activa</span>
            <span style="color: #E2E8F0; font-weight: 600; font-family: monospace;">MobileNetV2 + Fine-Tuning</span>
        </div>
        <div style="display: flex; justify-content: space-between; border-bottom: 1px solid #1E293B; padding-bottom: 6px; margin-bottom: 8px;">
            <span style="color: #64748B;">Resolución de Entrada</span>
            <span style="color: #E2E8F0; font-weight: 600; font-family: monospace;">128 × 128 × 3 px</span>
        </div>
        <div style="display: flex; justify-content: space-between; border-bottom: 1px solid #1E293B; padding-bottom: 6px; margin-bottom: 8px;">
            <span style="color: #64748B;">Probabilidad Sigmoid Raw</span>
            <span style="color: #E2E8F0; font-weight: 600; font-family: monospace;">{pred:.5f}</span>
        </div>
        <div style="margin-top: 8px;">
            <div style="color: #CBD5E1; font-weight: 600; margin-bottom: 2px;">Diagnóstico de Calidad:</div>
            <div style="color: {status_color};">{diagnostic_text}</div>
            <div style="margin-top: 6px; color: #64748B; font-size: 11px;">{risk_note}</div>
        </div>
    </div>
    """

    return result_html, detail_html


CUSTOM_CSS = """
:root {
    --bg-page: #05070B;
    --border-subtle: #1E293B;
}

body, .gradio-container {
    background-color: var(--bg-page) !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
    color: #E2E8F0 !important;
}

.gradio-container {
    max-width: 960px !important;
    margin: 0 auto !important;
    padding: 24px 16px !important;
}

.main-header {
    text-align: center;
    padding: 16px 0 24px;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 24px;
}

.main-header h1 {
    color: #F8FAFC !important;
    font-size: 24px !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em !important;
    margin: 6px 0 !important;
}

.main-header p {
    color: #64748B !important;
    font-size: 13px !important;
    margin: 0 !important;
}

.header-status {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 3px 10px;
    background: #0B132B;
    border: 1px solid #1E3A8A;
    border-radius: 9999px;
    margin-bottom: 6px;
}

.header-status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #3B82F6;
    box-shadow: 0 0 8px #3B82F6;
}

.header-status-text {
    color: #93C5FD;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

button.primary, .primary-button {
    background: #2563EB !important;
    border: 1px solid #1D4ED8 !important;
    border-radius: 6px !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em !important;
    padding: 10px 18px !important;
    transition: background 0.15s ease, transform 0.05s ease !important;
}

button.primary:hover {
    background: #1D4ED8 !important;
}

button.primary:active {
    transform: scale(0.99) !important;
}

footer { display: none !important; }
"""


HEADER_HTML = """
<div class="main-header">
    <div class="header-status">
        <div class="header-status-dot"></div>
        <span class="header-status-text">Sistema de Inspección Visual Activo · v1.0</span>
    </div>
    <h1>Inspección Industrial & Control de Calidad</h1>
    <p>Detección automática de defectos en piezas de fundición de bombas sumergibles mediante Deep Learning</p>
</div>
"""


def create_app():
    example_paths = []
    ex_ok = os.path.join(BASE_DIR, "assets", "examples", "ok_sample.jpeg")
    ex_def = os.path.join(BASE_DIR, "assets", "examples", "def_sample.jpeg")
    if os.path.exists(ex_ok):
        example_paths.append([ex_ok])
    if os.path.exists(ex_def):
        example_paths.append([ex_def])

    with gr.Blocks(css=CUSTOM_CSS, theme=gr.themes.Base(), title="AI Industrial Inspection") as app:
        gr.HTML(HEADER_HTML)

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    type="pil",
                    label="Fotografía de la Pieza (Vista Superior)",
                    height=280,
                )
                submit_btn = gr.Button(
                    "Ejecutar Inspección Visual",
                    variant="primary",
                    size="lg",
                )

                if example_paths:
                    gr.Examples(
                        examples=example_paths,
                        inputs=image_input,
                        label="Piezas de Prueba (Click para cargar)",
                    )

            with gr.Column(scale=1):
                result_output = gr.HTML(label="Veredicto de Calidad")
                detail_output = gr.HTML(label="Telemetría")

        submit_btn.click(
            fn=predict,
            inputs=[image_input],
            outputs=[result_output, detail_output],
        )

        image_input.change(
            fn=predict,
            inputs=[image_input],
            outputs=[result_output, detail_output],
        )

        gr.HTML("""
        <div style="
            text-align: center;
            padding: 20px 0 8px;
            color: #475569;
            font-size: 11px;
            border-top: 1px solid #1E293B;
            margin-top: 24px;
            letter-spacing: 0.04em;
        ">
            Proyecto Final: Inspección Industrial y Control · Universidad · Creado por Alfredo Ramos Olivo
        </div>
        """)

    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(share=False, server_name="127.0.0.1", server_port=7860)
