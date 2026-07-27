# ![DNI Reader logo](./dni-reader-logo.png)

# DNI Reader

Python script to read the **front side of a Spanish DNI** from an image, extract text with OCR, and return structured data in JSON.

## What it does

- Preprocesses the image (denoise, contrast enhancement, sharpening).
- Runs OCR with **EasyOCR** (Spanish language model).
- Detects DNI labels in **Spanish, Basque, Galician, and Catalan/Valencian**
  (including bilingual variants) and maps values to:
  - document number
  - support number
  - holder name/surnames
  - sex
  - nationality
  - birth, issue, and validity dates
- Exports:
  - `your_image.txt` (raw OCR text)
  - `your_image.json` (structured data)

## Requirements

- Python 3.9+
- Windows/macOS/Linux
- Optional but recommended: NVIDIA GPU with CUDA for faster OCR

## Installation

### 1) Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
```

**Windows (PowerShell):**

```bash
.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
source .venv/bin/activate
```

### 2) Install dependencies

For CPU only:

```bash
pip install easyocr opencv-python-headless numpy torch
```

For NVIDIA CUDA, install the PyTorch build from https://pytorch.org/get-started/locally/ first, then:

```bash
pip install easyocr opencv-python-headless numpy
```

## Run

```bash
python ocr_dni_easyocr.py path_to_dni_image.jpg
```

Example:

```bash
python ocr_dni_easyocr.py .\samples\dni-front.jpg
```

## Output example

```json
{
  "documento": {
    "tipo": "DNI",
    "version": "4.0",
    "numero": "12345678Z",
    "numero_soporte": "ABC123456"
  },
  "titular": {
    "apellido_1": "PEREZ",
    "apellido_2": "GARCIA",
    "apellidos": "PEREZ GARCIA",
    "nombre": "MARIA",
    "sexo": "F",
    "nacionalidad": "ESP",
    "fecha_nacimiento": "01/02/1999"
  },
  "fechas": {
    "emision": "13/06/2023",
    "validez": "13/06/2033"
  },
  "lectura_pendiente_revision": {
    "fechas_sin_asignar": []
  }
}
```

## Notes

- The first run may take longer because EasyOCR downloads models.
- OCR is executed locally on your machine.
