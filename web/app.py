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
            raise FileNotFoundError(f"No se encontró el modelo en {H5_PATH}")
    return model


def predict(image):
    if image is None:
        empty_html = """
        <div style="background: #ffffff; border: 1px dashed #cbd5e1; border-radius: 8px; padding: 40px 20px; text-align: center; color: #64748b;">
            <p style="font-size: 15px; font-weight: 500; margin: 0; color: #334155;">Sin imagen seleccionada</p>
            <p style="font-size: 13px; margin: 6px 0 0; color: #64748b;">Cargue una fotografía de la pieza o seleccione una muestra de prueba.</p>
        </div>
        """
        detail_empty = """
        <div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; color: #94a3b8; font-size: 13px;">
            Esperando datos de inspección...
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
        verdict = "APROBADA"
        status_text = "Pieza Conforme"
        confidence = pred
        bg_card = "#f0fdf4"
        border_card = "#bbf7d0"
        text_color = "#15803d"
        badge_bg = "#dcfce7"
        action = "Apta para continuar en la línea de ensamble."
    else:
        verdict = "RECHAZADA"
        status_text = "Pieza Defectuosa"
        confidence = 1.0 - pred
        bg_card = "#fef2f2"
        border_card = "#fecaca"
        text_color = "#b91c1c"
        badge_bg = "#fee2e2"
        action = "Retirar de línea. Enviar a revisión técnica o descarte."

    confidence_pct = f"{confidence * 100:.1f}%"

    result_html = f"""
    <div style="background: {bg_card}; border: 1px solid {border_card}; border-radius: 8px; padding: 20px;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <span style="background: {badge_bg}; color: {text_color}; font-size: 12px; font-weight: 600; padding: 3px 8px; border-radius: 4px; text-transform: uppercase;">
                {status_text}
            </span>
            <span style="font-size: 13px; color: #64748b; font-weight: 500;">
                Certeza: <strong style="color: #0f172a;">{confidence_pct}</strong>
            </span>
        </div>
        <div style="font-size: 26px; font-weight: 700; color: {text_color}; margin: 4px 0 12px 0;">
            {verdict}
        </div>
        <div style="background: #e2e8f0; border-radius: 4px; height: 8px; overflow: hidden;">
            <div style="background: {text_color}; width: {confidence * 100}%; height: 100%;"></div>
        </div>
        <p style="font-size: 13px; color: #334155; margin: 12px 0 0 0; line-height: 1.4;">
            <strong>Acción requerida:</strong> {action}
        </p>
    </div>
    """

    detail_html = f"""
    <div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; font-size: 13px; color: #334155;">
        <table style="width: 100%; border-collapse: collapse;">
            <tbody>
                <tr style="border-bottom: 1px solid #f1f5f9;">
                    <td style="padding: 6px 0; color: #64748b;">Parámetro</td>
                    <td style="padding: 6px 0; text-align: right; font-weight: 600;">Valor</td>
                </tr>
                <tr style="border-bottom: 1px solid #f1f5f9;">
                    <td style="padding: 6px 0; color: #64748b;">Modelo analítico</td>
                    <td style="padding: 6px 0; text-align: right; font-weight: 500;">MobileNetV2 (Fine-Tuning)</td>
                </tr>
                <tr style="border-bottom: 1px solid #f1f5f9;">
                    <td style="padding: 6px 0; color: #64748b;">Resolución de entrada</td>
                    <td style="padding: 6px 0; text-align: right; font-weight: 500;">128 × 128 px</td>
                </tr>
                <tr style="border-bottom: 1px solid #f1f5f9;">
                    <td style="padding: 6px 0; color: #64748b;">Umbral de decisión</td>
                    <td style="padding: 6px 0; text-align: right; font-weight: 500;">0.50</td>
                </tr>
                <tr>
                    <td style="padding: 6px 0; color: #64748b;">Score del clasificador</td>
                    <td style="padding: 6px 0; text-align: right; font-weight: 500; font-family: monospace;">{pred:.4f}</td>
                </tr>
            </tbody>
        </table>
    </div>
    """

    return result_html, detail_html


CUSTOM_CSS = """
/* Tema empresarial sobrio, limpio y moderno */
body, .gradio-container {
    background-color: #f8fafc !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif !important;
    color: #1e293b !important;
}

.gradio-container {
    max-width: 980px !important;
    margin: 0 auto !important;
    padding: 24px 16px !important;
}

.header-panel {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 20px 24px;
    margin-bottom: 20px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.header-panel h1 {
    font-size: 20px !important;
    font-weight: 600 !important;
    color: #0f172a !important;
    margin: 0 !important;
}

.header-panel p {
    font-size: 13px !important;
    color: #64748b !important;
    margin: 4px 0 0 0 !important;
}

.status-tag {
    background: #f1f5f9;
    color: #475569;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 500;
}

/* Botón sobrio y funcional */
button.primary, .primary-button {
    background-color: #0f172a !important;
    border: 1px solid #0f172a !important;
    border-radius: 6px !important;
    color: #ffffff !important;
    font-weight: 500 !important;
    font-size: 14px !important;
    padding: 10px 18px !important;
    transition: background-color 0.15s ease !important;
}

button.primary:hover {
    background-color: #334155 !important;
    border-color: #334155 !important;
}

.gr-box, .gr-panel, .block {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 8px !important;
}

footer { display: none !important; }
"""

HEADER_HTML = """
<div class="header-panel">
    <div>
        <h1>Control de Calidad de Piezas</h1>
        <p>Inspección visual automatizada en piezas de fundición de bombas sumergibles</p>
    </div>
    <div class="status-tag">
        Estación de Prueba · En línea
    </div>
</div>
"""


def create_app():
    examples_dir = os.path.join(BASE_DIR, "assets", "examples")
    example_paths = []
    if os.path.exists(examples_dir):
        files = sorted([f for f in os.listdir(examples_dir) if f.lower().endswith(('.jpeg', '.jpg', '.png'))])
        for f in files:
            example_paths.append([os.path.join(examples_dir, f)])

    with gr.Blocks(css=CUSTOM_CSS, theme=gr.themes.Base(), title="Control de Calidad Industrial") as app:
        gr.HTML(HEADER_HTML)

        with gr.Row():
            with gr.Column(scale=5):
                image_input = gr.Image(
                    type="pil",
                    label="Imagen de la pieza a evaluar",
                    height=280,
                )
                submit_btn = gr.Button(
                    "Evaluar pieza",
                    variant="primary",
                    size="lg",
                )
                if example_paths:
                    gr.Examples(
                        examples=example_paths,
                        inputs=image_input,
                        label="Muestras de referencia",
                    )

            with gr.Column(scale=5):
                result_output = gr.HTML(label="Dictamen de Inspección")
                detail_output = gr.HTML(label="Datos Técnicos")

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
        <div style="text-align: center; margin-top: 24px; padding: 12px 0; color: #94a3b8; font-size: 12px; border-top: 1px solid #e2e8f0;">
            Proyecto Final: Inspección Industrial y Control · Alumno: Alfredo Ramos Olivo
        </div>
        """)

    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(share=True, server_name="127.0.0.1", server_port=7860)
