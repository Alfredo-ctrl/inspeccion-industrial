#!/bin/bash
# ==============================================================================
# Script de inicio rápido: Sistema de Inspección Industrial y Control de Calidad
# ==============================================================================

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR"

echo "=================================================================="
echo "  Iniciando Sistema de Inspección Industrial (Deep Learning)"
echo "  Profesor: Guillermo R. Aragón Pacheco"
echo "  Alumno: Alfredo Ramos Olivo"
echo "=================================================================="
echo ""
echo "[1/2] Verificando entorno virtual y dependencias..."

if [ ! -d "venv" ]; then
    echo "Error: No se encontró la carpeta venv en $DIR"
    read -p "Presiona enter para salir..."
    exit 1
fi

echo "[2/2] Lanzando servidor Gradio y abriendo navegador..."
echo ""
echo "-> La aplicación estará disponible en: http://localhost:7860"
echo "-> Presiona Ctrl+C en esta ventana para apagar el servidor cuando termines."
echo ""

# Espera 3 segundos a que cargue el servidor e inicia el navegador
(sleep 3 && open "http://localhost:7860") &

./venv/bin/python web/app.py
