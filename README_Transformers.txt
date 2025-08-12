
# Detector de Videos IA - Transformers (Deep Fake Detector v2)

Este proyecto utiliza un modelo alojado en Hugging Face ("prithivMLmods/Deep-Fake-Detector-v2-Model") para clasificar fotogramas de video y detectar si el contenido es generado por IA.

-----------------------------------------------------------------------------

## Requisitos previos
- Tener instalado Python 3.8 superior
- PowerShell (Windows)

--------------------------------------------------------------------------

## Pasos de instalación y ejecución

### 1. Crear entorno virtual powershell (Esto solo se tiene que hacer 1 vez)
python -m venv env


### 2. Activar entorno virtual en powershell
.\env\Scripts ctivate


### 3. Instalar dependencias necesarias powershell
pip install fastapi uvicorn opencv-python pillow transformers torch torchvision python-multipart


### 4. Ejecutar el servidor en powershell
uvicorn main:app --reload


### 5. Acceder a la aplicación
Abrir el navegador en http://127.0.0.1:8000 o abre el index.html


---

## Notas
- El modelo de Hugging Face se descargará automáticamente la primera vez que se ejecute.
- El procesamiento puede tardar más dependiendo de la velocidad de tu internet y hardware.
- Se recomienda videos cortos para un análisis más rápido.
