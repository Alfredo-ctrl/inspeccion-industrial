import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from playwright.sync_api import sync_playwright
from web.app import create_app

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
OK_IMAGE = os.path.join(BASE_DIR, "assets", "examples", "ok_sample.jpeg")
DEF_IMAGE = os.path.join(BASE_DIR, "assets", "examples", "def_sample.jpeg")

def run_playwright_test():
    print("Iniciando servidor de Gradio para pruebas...")
    app = create_app()
    server, url, _ = app.launch(server_name="127.0.0.1", server_port=7865, prevent_thread_lock=True)
    print(f"Servidor de pruebas activo en: {url}")

    time.sleep(2)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 850})
        page = context.new_page()

        console_errors = []
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

        print("\n1. Probando carga inicial y renderizado desktop...")
        page.goto("http://127.0.0.1:7865/", wait_until="networkidle")

        title = page.title()
        print(f"   Título de página: {title}")
        assert "Control de Calidad" in title, f"Título inesperado: {title}"

        header_text = page.locator(".header-panel h1").inner_text()
        print(f"   Encabezado: {header_text}")
        assert "Control de Calidad" in header_text

        page.screenshot(path=os.path.join(RESULTS_DIR, "ui_initial_desktop.png"))
        print("   Captura guardada: results/ui_initial_desktop.png")

        print("\n2. Probando responsive móvil (375x812)...")
        mobile_context = browser.new_context(viewport={"width": 375, "height": 812})
        mobile_page = mobile_context.new_page()
        mobile_page.goto("http://127.0.0.1:7865/", wait_until="networkidle")
        mobile_page.screenshot(path=os.path.join(RESULTS_DIR, "ui_mobile_view.png"))
        print("   Captura guardada: results/ui_mobile_view.png")
        mobile_context.close()

        print("\n3. Probando inspección con pieza CONFORME (ok_sample.jpeg)...")
        file_input = page.locator("input[type='file']").first
        file_input.set_input_files(OK_IMAGE)
        time.sleep(1)

        submit_btn = page.locator("button:has-text('Evaluar pieza')").first
        submit_btn.click()

        page.wait_for_selector("text=APROBADA", timeout=15000)
        print("   Veredicto detectado: APROBADA (Pieza Conforme)")

        page.screenshot(path=os.path.join(RESULTS_DIR, "ui_prediction_ok.png"))
        print("   Captura guardada: results/ui_prediction_ok.png")

        print("\n4. Probando inspección con pieza DEFECTUOSA (def_sample.jpeg)...")
        file_input.set_input_files(DEF_IMAGE)
        time.sleep(1)
        submit_btn.click()

        page.wait_for_selector("text=RECHAZADA", timeout=15000)
        print("   Veredicto detectado: RECHAZADA (Pieza Defectuosa)")

        page.screenshot(path=os.path.join(RESULTS_DIR, "ui_prediction_defectuosa.png"))
        print("   Captura guardada: results/ui_prediction_defectuosa.png")

        print("\n5. Verificando errores en consola JS...")
        critical_errors = [e for e in console_errors if "favicon" not in e and "warn" not in e.lower()]
        print(f"   Errores críticos de JS en consola: {len(critical_errors)}")

        browser.close()

    app.close()
    print("\nTODAS LAS PRUEBAS DE PLAYWRIGHT FINALIZADAS CON ÉXITO.")

if __name__ == "__main__":
    run_playwright_test()
