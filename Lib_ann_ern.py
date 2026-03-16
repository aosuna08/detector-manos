import cv2
import csv
import os
import time
import numpy as np

# =========================
# HEADERS Y CSV
# =========================
def crear_headers(timesteps, num_features):
    headers = []
    for t in range(timesteps):
        for i in range(num_features):
            headers.append(f"t{t}_f{i}")
    headers.append("label")
    headers.append("timestamp")
    return headers


def crear_csv_si_no_existe(path, headers):
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(headers)
        print("Archivo creado:", path)


def guardar_secuencia(csv_path, seq_features, label):
    flat = np.asarray(seq_features, dtype=np.float32).reshape(-1).tolist()
    row = flat + [int(label), time.time()]
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


# =========================
# EXTRACTOR DE FEATURES
# =========================
def _mantener_contorno_mayor(mask):
    """Elimina manchas pequeñas conservando solo el blob más grande (la mano)."""
    contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return mask
    
    # Quedarse solo con el contorno de mayor área
    mayor = max(contornos, key=cv2.contourArea)
    
    # Crear máscara limpia solo con ese contorno
    mask_limpia = np.zeros_like(mask)
    cv2.drawContours(mask_limpia, [mayor], -1, 255, thickness=cv2.FILLED)
    
    return mask_limpia

def _segmentar_piel(roi_bgr):

    # Normalizar iluminación
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    roi_norm = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # YCrCb — rangos amplios para cubrir distintas tez
    ycrcb = cv2.cvtColor(roi_norm, cv2.COLOR_BGR2YCrCb)
    lower_ycrcb = np.array([0,   125,  70], dtype=np.uint8)
    upper_ycrcb = np.array([255, 185, 140], dtype=np.uint8)
    mask_ycrcb = cv2.inRange(ycrcb, lower_ycrcb, upper_ycrcb)

    # HSV — rangos amplios para tonos oscuros y claros
    hsv = cv2.cvtColor(roi_norm, cv2.COLOR_BGR2HSV)
    lower_hsv = np.array([0,  15,  30], dtype=np.uint8)
    upper_hsv = np.array([30, 255, 255], dtype=np.uint8)
    mask_hsv = cv2.inRange(hsv, lower_hsv, upper_hsv)

    # ✅ Volver a AND pero con rangos amplios
    mask = cv2.bitwise_and(mask_ycrcb, mask_hsv)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)

    mask = _mantener_contorno_mayor(mask)

    return mask

def extraer_features(frame_bgr, roi_x, roi_y, roi_w, roi_h):
    """
    Devuelve 64 features (8x8) de la máscara de piel en la ROI.
    Retorna None si la ROI está vacía o no se detecta piel.
    """
    roi = frame_bgr[roi_y:roi_y + roi_h, roi_x:roi_x + roi_w]
    if roi.size == 0:
        return None

    mask = _segmentar_piel(roi)

    # Verificar que haya suficiente piel detectada (evita guardar
    # frames vacíos o con ruido cuando no hay mano en la ROI)
    piel_ratio = np.count_nonzero(mask) / mask.size
    if piel_ratio < 0.01: 
        return None

    # Comprimir a 8×8 = 64 features
    small = cv2.resize(mask, (8, 8), interpolation=cv2.INTER_AREA)
    feats = (small.flatten() / 255.0).astype(np.float32)

    return feats