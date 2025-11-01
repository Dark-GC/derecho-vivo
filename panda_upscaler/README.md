# Panda Upscaler

Panda Upscaler es una aplicación Flask para mejorar la resolución de imágenes de forma local utilizando los modelos de super-resolución de OpenCV contrib.

## Requisitos previos

- Python 3.12
- pip actualizado

## Configuración en Windows

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip wheel setuptools
pip install -r requirements.txt
```

## Ejecución

```powershell
python app.py
```

Abre el navegador en [http://127.0.0.1:7860](http://127.0.0.1:7860).

## Notas para macOS

```bash
python3.12 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip wheel setuptools
pip install -r requirements.txt
python app.py
```

## Errores comunes

- **"module 'cv2' has no attribute 'dnn_superres'"**
  ```bash
  pip uninstall -y opencv-python
  pip install --no-cache-dir --only-binary=:all: "opencv-contrib-python>=4.10"
  ```

- **"A module compiled with NumPy 1.x cannot run in NumPy 2.x"**
  ```bash
  pip install --upgrade "numpy>=2.0,<2.3"
  pip install --no-cache-dir --only-binary=:all: "opencv-contrib-python>=4.10"
  ```

## Privacidad

Toda la aplicación funciona de forma local sin enviar imágenes a servicios externos.
