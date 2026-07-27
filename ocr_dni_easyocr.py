"""
Script para extraer (transcribir) texto de fotos de documentos (ej. DNI)
usando EasyOCR, configurado para español, con aceleración por GPU (NVIDIA/CUDA)
si está disponible.

Instalación previa necesaria (Windows, con GPU NVIDIA):
    1. Instala PyTorch con soporte CUDA (más rápido que la versión CPU).
       Ve a https://pytorch.org/get-started/locally/ , selecciona:
       Windows / Pip / Python / CUDA (la versión que te indique la web)
       y copia el comando que te dé. Suele ser similar a:

           pip install torch --index-url https://download.pytorch.org/whl/cu121

    2. Instala el resto de dependencias:

           pip install easyocr opencv-python-headless numpy

Si no tienes GPU NVIDIA o prefieres no usarla, con
"pip install easyocr opencv-python-headless numpy" basta (usará CPU).

Nota: la primera vez que ejecutes el script, EasyOCR descargará
automáticamente los modelos de reconocimiento (puede tardar unos minutos
y requiere conexión a internet solo esa primera vez).

Nota de privacidad: aunque EasyOCR descarga modelos la primera vez,
el reconocimiento en sí se ejecuta localmente en tu ordenador; no se
sube ninguna imagen a internet.

Uso:
    python ocr_dni_easyocr.py ruta_de_la_imagen.jpg
"""

import sys
import re
import json
import unicodedata
from pathlib import Path
from difflib import get_close_matches
from datetime import datetime

import cv2
import numpy as np
import easyocr
import torch


def preprocesar_imagen(ruta_imagen: str):
    """
    Preprocesamiento afinado para fotos de DNI con ruido de fondo
    (patrón de seguridad, reflejos, poca definición):

    1. Redimensionado si la imagen es pequeña (más resolución = más precisión)
    2. Reducción de ruido de color conservando bordes
    3. CLAHE (contraste adaptativo por zonas) en el canal de luminancia,
       para que el texto resalte igual de bien tanto en zonas claras como
       oscuras de la foto, sin que el ruido de fondo se dispare
    4. Afilado suave (unsharp mask) para remarcar los bordes del texto
       frente al patrón de fondo, que suele quedar más difuso tras el
       suavizado del paso 2
    """
    imagen = cv2.imread(ruta_imagen)
    if imagen is None:
        raise ValueError(f"No se pudo leer la imagen: {ruta_imagen}")

    # 1. Redimensionar si es pequeña
    alto, ancho = imagen.shape[:2]
    if max(alto, ancho) < 1800:
        factor = 1800 / max(alto, ancho)
        imagen = cv2.resize(imagen, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)

    # 2. Reducción de ruido de color
    imagen = cv2.fastNlMeansDenoisingColored(imagen, h=8, hColor=8, templateWindowSize=7, searchWindowSize=21)

    # 3. CLAHE sobre el canal L (luminancia) en espacio LAB
    lab = cv2.cvtColor(imagen, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l = clahe.apply(l)
    imagen = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    # 4. Afilado suave (unsharp mask)
    difuminada = cv2.GaussianBlur(imagen, (0, 0), sigmaX=3)
    imagen = cv2.addWeighted(imagen, 1.5, difuminada, -0.5, 0)

    return imagen


def extraer_texto(ruta_imagen: str, umbral_confianza: float = 0.35):
    """
    Extrae el texto de una imagen usando EasyOCR en español.

    Parámetros:
        ruta_imagen: ruta a la imagen
        umbral_confianza: descarta detecciones con confianza menor a este
                          valor (0.0 a 1.0). Súbelo si sigues viendo ruido,
                          bájalo si se te está perdiendo texto real.

    Retorna:
        Lista de tuplas (texto_detectado, confianza)
    """
    # Usa la GPU (NVIDIA/CUDA) automáticamente si está disponible;
    # si no, cae de vuelta a CPU sin dar error.
    usar_gpu = torch.cuda.is_available()
    if usar_gpu:
        print(f"GPU detectada: {torch.cuda.get_device_name(0)} -> usando aceleración CUDA\n")
    else:
        print("No se detectó GPU compatible con CUDA -> usando CPU\n")

    lector = easyocr.Reader(['es'], gpu=usar_gpu)

    imagen = preprocesar_imagen(ruta_imagen)
    resultados = lector.readtext(imagen)

    detecciones = []
    for (caja, texto, confianza) in resultados:
        if confianza >= umbral_confianza:
            # caja = 4 puntos (x,y); usamos el punto superior-izquierdo
            # para poder ordenar por posición (arriba->abajo, izq->derecha)
            x = caja[0][0]
            y = caja[0][1]
            detecciones.append({"texto": texto, "confianza": confianza, "x": x, "y": y})

    return detecciones


# Etiquetas del DNI 4.0 y denominaciones anteriores compatibles. Los DNI
# bilingües pueden usar castellano junto con catalán/valenciano, euskera o
# gallego; las claves internas del JSON se mantienen en castellano.
ETIQUETAS_DNI = {
    "apellidos": ["APELLIDOS", "APELLIDO", "COGNOMS", "APELIDOS", "ABIZENAK"],
    "nombre": ["NOMBRE", "NOM", "NOME", "IZENA"],
    "sexo": ["SEXO", "SEXE", "SEXUA"],
    "nacionalidad": ["NACIONALIDAD", "NACIONALITAT", "NACIONALIDADE", "NAZIONALITATEA"],
    "fecha_nacimiento": [
        "NACIMIENTO", "FECHA NACIMIENTO", "NAIXEMENT", "NACEMENTO",
        "JAIOTZA", "JAIOTEGUNA", "JAIOTZA DATA",
    ],
    "fecha_emision": [
        "EMISION", "FECHA EMISION", "EXPEDICION", "EMISSIO", "EMISIOA",
        "EMATE", "EMATE DATA",
    ],
    "fecha_validez": [
        "VALIDEZ", "VALIDO HASTA", "VALIDESA", "VALIDADE", "BALIOZKOTASUNA",
        "IRAUNALDIA",
    ],
    "numero_soporte": [
        "NUM SOPORTE", "NUMERO SOPORTE", "NUM SUPORT", "NUMERO SUPORT",
        "NUMERO SOPORTEA", "IDESP",
    ],
}


def _normalizar_etiqueta(texto: str) -> str:
    """Quita acentos y signos para comparar etiquetas leídas por OCR."""
    texto = "".join(
        c for c in unicodedata.normalize("NFD", texto)
        if unicodedata.category(c) != "Mn"
    )
    return re.sub(r"[^A-Z ]", "", texto.upper()).strip()


def _detectar_etiqueta(texto: str, umbral: float = 0.7):
    """Devuelve el nombre del campo (ej. 'apellidos') si el texto coincide
    con alguna etiqueta conocida del DNI, o None si no coincide con ninguna."""
    limpio = _normalizar_etiqueta(texto)
    if len(limpio) < 3:
        return None

    # Primero se buscan coincidencias exactas en todos los campos. Si se
    # mezcla exacta y difusa en el mismo bucle, IZENA puede confundirse con
    # ABIZENAK antes de llegar a su propia variante exacta.
    for campo, variantes in ETIQUETAS_DNI.items():
        variantes = [_normalizar_etiqueta(variante) for variante in variantes]
        if limpio in variantes:
            return campo

    if len(limpio) < 4:
        return None

    for campo, variantes in ETIQUETAS_DNI.items():
        variantes = [_normalizar_etiqueta(variante) for variante in variantes]
        # Con palabras de tres letras una coincidencia difusa confunde con
        # facilidad valores reales como ESP (nacionalidad) o NOM (nombre).
        if get_close_matches(limpio, variantes, n=1, cutoff=umbral):
            return campo
    return None


def _normalizar_fecha(texto: str):
    """Convierte una lectura de fecha a DD/MM/AAAA cuando es válida."""
    partes = re.findall(r"\d+", texto)
    if len(partes) == 3:
        dia, mes, anio = partes
        if len(anio) == 4:
            try:
                fecha = datetime(int(anio), int(mes), int(dia))
                return fecha.strftime("%d/%m/%Y")
            except ValueError:
                pass
    compacto = re.sub(r"\D", "", texto)
    if len(compacto) == 8:
        dia, mes, anio = compacto[:2], compacto[2:4], compacto[4:]
        try:
            fecha = datetime(int(anio), int(mes), int(dia))
            return fecha.strftime("%d/%m/%Y")
        except ValueError:
            pass
    return None


def _parsear_fecha(texto: str):
    """Devuelve fecha datetime o None si no tiene formato DD/MM/AAAA válido."""
    try:
        return datetime.strptime(texto, "%d/%m/%Y")
    except (TypeError, ValueError):
        return None


def _reconciliar_fechas_documento(resultado: dict):
    """Asegura que emisión <= validez y reparte pendientes cuando sea posible."""
    fechas = resultado["fechas"]
    pendientes_originales = list(
        resultado["lectura_pendiente_revision"]["fechas_sin_asignar"]
    )
    pendientes_revision = []

    candidatos = {}

    def agregar_candidata(texto: str, origen: str):
        if not texto:
            return
        normalizada = _normalizar_fecha(texto)
        if not normalizada:
            pendientes_revision.append(texto)
            return
        fecha = _parsear_fecha(normalizada)
        if not fecha:
            pendientes_revision.append(texto)
            return
        if normalizada not in candidatos:
            candidatos[normalizada] = {
                "fecha": fecha,
                "origenes": {origen},
            }
        else:
            candidatos[normalizada]["origenes"].add(origen)

    agregar_candidata(fechas.get("emision"), "emision")
    agregar_candidata(fechas.get("validez"), "validez")
    for pendiente in pendientes_originales:
        agregar_candidata(pendiente, "pendiente")

    fechas["emision"] = None
    fechas["validez"] = None

    ordenadas = sorted(
        ((texto, data["fecha"], data["origenes"]) for texto, data in candidatos.items()),
        key=lambda item: item[1],
    )

    if len(ordenadas) >= 2:
        fechas["emision"] = ordenadas[0][0]
        fechas["validez"] = ordenadas[-1][0]
        for texto, _, _ in ordenadas[1:-1]:
            pendientes_revision.append(texto)
    elif len(ordenadas) == 1:
        texto, _, origenes = ordenadas[0]
        # Con una única fecha candidata se conserva el rol detectado cuando existe.
        if "emision" in origenes and "validez" not in origenes:
            fechas["emision"] = texto
        elif "validez" in origenes and "emision" not in origenes:
            fechas["validez"] = texto
        else:
            fechas["emision"] = texto

    resultado["lectura_pendiente_revision"]["fechas_sin_asignar"] = pendientes_revision


def _valor_campo(valores: list, campo: str):
    """Valida los fragmentos OCR asociados a una etiqueta."""
    texto = " ".join(valores).strip()
    if not texto:
        return None
    if campo.startswith("fecha_"):
        return _normalizar_fecha(texto)
    if campo == "sexo":
        coincidencia = re.search(r"\b([MF])\b", texto.upper())
        return coincidencia.group(1) if coincidencia else None
    if campo == "numero_soporte":
        coincidencia = re.search(r"\b([A-Z]{3}\s?\d{6})\b", texto.upper())
        return coincidencia.group(1).replace(" ", "") if coincidencia else None
    return texto


def construir_json(detecciones: list) -> dict:
    """Genera bloques documento, titular y fechas del DNI 4.0.

    EasyOCR suele leer primero varias etiquetas contiguas (SEXO,
    NACIONALIDAD, NACIMIENTO...) y después sus valores (M, ESP, día, mes,
    año). Por ello, para los datos cortos se usan sus patrones y el orden
    visual del DNI, no el último encabezado leído.
    """
    resultado = {
        "documento": {"tipo": "DNI", "version": "4.0", "numero": None,
                      "numero_soporte": None},
        "titular": {"apellido_1": None, "apellido_2": None, "apellidos": None,
                    "nombre": None, "sexo": None, "nacionalidad": None,
                    "fecha_nacimiento": None},
        "fechas": {"emision": None, "validez": None},
        "lectura_pendiente_revision": {"fechas_sin_asignar": []},
    }
    textos = [det["texto"].strip() for det in detecciones if det["texto"].strip()]
    etiquetas = [_detectar_etiqueta(texto) for texto in textos]
    posiciones_por_campo = {
        campo: [indice for indice, etiqueta in enumerate(etiquetas) if etiqueta == campo]
        for campo in ETIQUETAS_DNI
        if campo in etiquetas
    }
    posiciones = {campo: indices[0] for campo, indices in posiciones_por_campo.items()}

            


    def valores_entre(etiqueta):
        """Valores tras la última etiqueta bilingüe hasta otro campo."""
        indices = posiciones_por_campo.get(etiqueta)
        if not indices:
            return []
        # En un DNI bilingüe aparecen dos títulos consecutivos del mismo
        # campo (ej. APELLIDOS / ABIZENAK). Se empieza tras el último de ellos.
        inicio = indices[-1]
        finales = [
            posicion
            for otro_campo, indices_otro in posiciones_por_campo.items()
            if otro_campo != etiqueta
            for posicion in indices_otro
            if posicion > inicio
        ]
        fin = min(finales) if finales else len(textos)
        return [textos[i] for i in range(inicio + 1, fin)]

    # Apellidos y nombre sí suelen estar seguidos de su valor, antes de que
    # EasyOCR entre en el bloque de etiquetas cortas del centro del DNI.
    apellidos = _valor_campo(valores_entre("apellidos"), "apellidos")
    if apellidos:
        partes = apellidos.split()
        resultado["titular"]["apellido_1"] = partes[0]
        resultado["titular"]["apellido_2"] = " ".join(partes[1:]) or None
        resultado["titular"]["apellidos"] = apellidos
    resultado["titular"]["nombre"] = _valor_campo(valores_entre("nombre"), "nombre")

    # En algunos DNI bilingües EasyOCR agrupa NOMBRE / IZENA y NACIMIENTO /
    # JAIOTEGUNA antes de leer el nombre. Si no se obtuvo nombre por la vía
    # normal, se recogen las palabras en mayúsculas posteriores a NOMBRE hasta
    # la primera fecha, omitiendo las etiquetas intermedias.
    if not resultado["titular"]["nombre"] and "nombre" in posiciones_por_campo:
        inicio = posiciones_por_campo["nombre"][-1] + 1
        candidatos_nombre = []
        for indice in range(inicio, len(textos)):
            texto = textos[indice]
            normalizado = _normalizar_etiqueta(texto)
            if re.fullmatch(r"\d{1,2}", texto) or _normalizar_fecha(texto):
                break
            if etiquetas[indice]:
                if etiquetas[indice] in {
                    "nacionalidad", "sexo", "fecha_emision", "fecha_validez",
                    "numero_soporte",
                }:
                    break
                continue
            if (normalizado and texto == texto.upper()
                    and re.fullmatch(r"[A-Z ]{2,}", normalizado)):
                candidatos_nombre.append(texto.upper())
        if candidatos_nombre:
            resultado["titular"]["nombre"] = " ".join(candidatos_nombre)

    # Respaldo para fotos en las que el OCR lee el número y la palabra DNI,
    # pero pierde APELLIDOS/NOMBRE. En el anverso los datos de filiación van
    # justo después de DNI y antes del siguiente bloque de control (sexo,
    # nacionalidad, fechas, etc.). No sustituye datos ya obtenidos por etiqueta.
    if not resultado["titular"]["apellidos"] and not resultado["titular"]["nombre"]:
        anclas_dni = [
            indice for indice, texto in enumerate(textos)
            if _normalizar_etiqueta(texto) == "DNI"
        ]
        if anclas_dni:
            candidatos = []
            ignorar = {
                # ESP/ES son códigos o leyendas de país, no datos de filiación.
                "ESP", "ES", "ESPANA", "REINO", "DOCUMENTO",
                "NACIONAL", "IDENTIDAD", "NATIONAL", "IDENTITY", "CARD",
            }
            inicio = anclas_dni[-1] + 1
            for indice in range(inicio, len(textos)):
                texto = textos[indice]
                normalizado = _normalizar_etiqueta(texto)
                siguiente = textos[indice + 1] if indice + 1 < len(textos) else ""

                # Una etiqueta, el valor M/F o una fecha marca el fin de la
                # zona de nombre. También se corta ante una etiqueta de sexo
                # mal leída cuando va justo antes de M/F.
                if etiquetas[indice] or re.fullmatch(r"[MF]", texto.upper()):
                    break
                if re.fullmatch(r"\d{1,2}", texto) or _normalizar_fecha(texto):
                    break
                if re.fullmatch(r"[MF]", siguiente.upper()):
                    break

                # Los datos personales impresos en el DNI van en mayúsculas.
                # Esto descarta fragmentos de ruido como "ro" sin eliminar
                # apellidos legítimos como ESPAÑOLA.
                if (normalizado and normalizado not in ignorar
                        and texto == texto.upper()
                        and re.fullmatch(r"[A-Z ]{2,}", normalizado)):
                    candidatos.append(texto.upper())

            # El orden impreso es APELLIDOS y después NOMBRE. Si hay varios
            # fragmentos, el último se toma como nombre y los anteriores como
            # apellidos; con un único fragmento se guarda como nombre por ser
            # la opción menos destructiva.
            if len(candidatos) == 1:
                resultado["titular"]["nombre"] = candidatos[0]
            elif len(candidatos) >= 2:
                resultado["titular"]["apellidos"] = " ".join(candidatos[:-1])
                resultado["titular"]["apellido_1"] = candidatos[0]
                resultado["titular"]["apellido_2"] = " ".join(candidatos[1:-1]) or None
                resultado["titular"]["nombre"] = candidatos[-1]

    fechas = []
    for indice in range(len(textos)):
        # Una fecha puede llegar completa, en dos cajas ("13 06" + "2023")
        # o en tres. Probamos los tres tamaños sin atravesar una etiqueta.
        for cantidad in (1, 2, 3):
            fin = indice + cantidad
            if fin > len(textos) or any(etiquetas[pos] for pos in range(indice, fin)):
                continue
            fecha = _normalizar_fecha(" ".join(textos[indice:fin]))
            if fecha:
                if fecha not in [valor for _, valor in fechas]:
                    fechas.append((indice, fecha))
                break

    for texto in textos:
        limpio = texto.strip(".,;:|")
        dni = re.search(r"\b(\d{8})\s?([A-Za-z])\b", limpio)
        if dni and not resultado["documento"]["numero"]:
            resultado["documento"]["numero"] = dni.group(1) + dni.group(2).upper()
        soporte = re.search(r"\b([A-Z]{3}\s?\d{6})\b", limpio.upper())
        if soporte and not resultado["documento"]["numero_soporte"]:
            resultado["documento"]["numero_soporte"] = soporte.group(1).replace(" ", "")

    # Sexo y nacionalidad se leen como valores aislados; se toma su patrón,
    # siempre que exista su etiqueta en la imagen.
    if "sexo" in posiciones:
        resultado["titular"]["sexo"] = next(
            (texto.upper() for texto in textos if re.fullmatch(r"[MF]", texto.upper())), None
        )
    if "nacionalidad" in posiciones:
        excluidos = {"DNI", "NUM", "DEL", "DE", "ESPANA", "REINO"}
        resultado["titular"]["nacionalidad"] = next(
            (texto.upper() for indice, texto in enumerate(textos)
             if etiquetas[indice] is None
             and re.fullmatch(r"[A-Z]{3}", texto.upper())
             and texto.upper() not in excluidos),
            None,
        )

    # Se asigna cada fecha a la última etiqueta de fecha anterior. Es más
    # fiable que el orden fijo: en DNI bilingües el OCR puede leer VALIDEZ
    # antes que EMISIÓN aunque visualmente estén en otra columna.
    destinos_fecha = {
        "fecha_nacimiento": (resultado["titular"], "fecha_nacimiento"),
        "fecha_emision": (resultado["fechas"], "emision"),
        "fecha_validez": (resultado["fechas"], "validez"),
    }
    pendientes = []
    for indice_fecha, fecha in fechas:
        candidatas = [
            (posicion, campo)
            for campo, (destino, clave) in destinos_fecha.items()
            for posicion in posiciones_por_campo.get(campo, [])
            if posicion < indice_fecha
        ]
        if not candidatas:
            pendientes.append(fecha)
            continue
        _, campo = max(candidatas)
        destino, clave = destinos_fecha[campo]
        if destino[clave] is None:
            destino[clave] = fecha
        else:
            pendientes.append(fecha)
    resultado["lectura_pendiente_revision"]["fechas_sin_asignar"] = pendientes
    _reconciliar_fechas_documento(resultado)
    return resultado


def main():
    if len(sys.argv) < 2:
        print("Uso: python ocr_dni_easyocr.py <ruta_de_la_imagen>")
        sys.exit(1)

    ruta_imagen = sys.argv[1]

    if not Path(ruta_imagen).exists():
        print(f"Error: no se encontró el archivo '{ruta_imagen}'")
        sys.exit(1)

    print(f"Procesando imagen: {ruta_imagen}")
    print("(la primera vez puede tardar más, mientras descarga los modelos)\n")

    detecciones = extraer_texto(ruta_imagen)

    if detecciones:
        # Ordenar en orden de lectura: primero por altura (y), luego por
        # posición horizontal (x). Se agrupa por "franjas" de 15px para
        # que textos de una misma línea no se desordenen por pequeñas
        # diferencias de altura entre detecciones.
        detecciones_ordenadas = sorted(detecciones, key=lambda d: (round(d["y"] / 15), d["x"]))

        print("----- TEXTO DETECTADO -----")
        lineas = []
        for det in detecciones_ordenadas:
            print(f"[{det['confianza']:.2f}] {det['texto']}")
            lineas.append(det["texto"])
            if det["confianza"] < 0.5:
                detecciones_ordenadas.remove(det)
        print("----------------------------")

        # Guardar texto plano
        texto_final = "\n".join(lineas)
        salida_txt = Path(ruta_imagen).with_suffix(".txt")
        salida_txt.write_text(texto_final, encoding="utf-8")

        # Construir y guardar JSON estructurado
        datos_json = construir_json(detecciones_ordenadas)

        salida_json = Path(ruta_imagen).with_suffix(".json")
        salida_json.write_text(
            json.dumps(datos_json, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print("\n----- DATOS ESTRUCTURADOS (JSON) -----")
        print(json.dumps(datos_json, ensure_ascii=False, indent=2))
        print("----------------------------------------")

        print(f"\nTexto guardado en: {salida_txt}")
        print(f"JSON guardado en:  {salida_json}")
    else:
        print("No se detectó texto con suficiente confianza en la imagen.")
        print("Prueba a bajar el umbral_confianza en el script si crees que falta texto.")


if __name__ == "__main__":
    main()
