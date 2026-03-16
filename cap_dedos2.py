# VERSION MAS RECIENTE
import cv2
import csv
import os
import time
import numpy as np
from collections import deque
import Lib_ann_ern

CSV_PATH = "dataset_rnn_manos.csv"
TIMESTEPS = 10        # frames por muestra (10–20 recomendado)
NUM_FEATURES = 64    # ajusta a lo que devuelva extraer_features()

# ROI (ajústalo a tu cámara)
ROI_X, ROI_Y, ROI_W, ROI_H = 5, 100, 250, 250
headers = Lib_ann_ern.crear_headers(TIMESTEPS, NUM_FEATURES)
Lib_ann_ern.crear_csv_si_no_existe(CSV_PATH, headers)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("No se pudo abrir la cámara")

buffer = deque(maxlen=TIMESTEPS)

# Variables para conteo de muestras
total_samples = 0
finger_counts = [0] * 5  # Para 5 dedos (índice 0-4)

print("CAPTURA DE FEATURES (RNN)")
print("Teclas: 1-5 = guardar secuencia | r = reset buffer | ESC = salir")
print(f"Muestras totales: {total_samples}")
print(f"Conteo por dedo: {finger_counts}")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Quitar modo espejo (horizontal flip)
    frame = cv2.flip(frame, 1)

    # Dibujar ROI
    cv2.rectangle(frame, (ROI_X, ROI_Y), (ROI_X+ROI_W, ROI_Y+ROI_H), (0, 255, 0), 2)

    feats = Lib_ann_ern.extraer_features(frame,ROI_X, ROI_Y, ROI_W, ROI_H)

    mask_debug = Lib_ann_ern._segmentar_piel(
        frame[ROI_Y:ROI_Y+ROI_H, ROI_X:ROI_X+ROI_W]
    )
    cv2.imshow("Mascara Piel", mask_debug)

    if feats is not None:
        feats = np.asarray(feats, dtype=np.float32).reshape(-1)
        if feats.shape[0] != NUM_FEATURES:
            raise ValueError(f"extraer_features devolvió {feats.shape[0]} features, pero NUM_FEATURES={NUM_FEATURES}")
        buffer.append(feats)

    # UI
    cv2.putText(frame, f"Buffer: {len(buffer)}/{TIMESTEPS} | 1-5 guarda | r reset | ESC salir",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Mostrar conteos en pantalla
    cv2.putText(frame, f"Total: {total_samples}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    # Mostrar conteo por dedo
    for i, count in enumerate(finger_counts):
        cv2.putText(frame, f"Dedo {i+1}: {count}", (10, 90 + i*20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    
    cv2.imshow("Camara", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 27:  # ESC
        break

    if key == ord('r'):
        buffer.clear()
        print("Buffer reiniciado.")
        # También reiniciar conteos
        total_samples = 0
        finger_counts = [0] * 5
        print("Conteos reiniciados.")
        continue

    # Guardar secuencia al presionar 1..5 (ajusta si tus clases son otras)
    if ord('1') <= key <= ord('5'):
        label = key - ord('0')  # '1'->1, ..., '5'->5

        if len(buffer) < TIMESTEPS:
            print(f"Faltan frames: {len(buffer)}/{TIMESTEPS}. Espera y vuelve a presionar {label}.")
            continue

        seq = np.stack(buffer, axis=0)  # (TIMESTEPS, NUM_FEATURES)
        Lib_ann_ern.guardar_secuencia(CSV_PATH, seq, label)
        print(f"✅ Guardada secuencia label={label} | frames={TIMESTEPS} | feats/frame={NUM_FEATURES}")

        # Actualizar conteos
        total_samples += 1
        finger_index = label - 1  # Convertir a índice 0-4
        if 0 <= finger_index < 5:
            finger_counts[finger_index] += 1

cap.release()
cv2.destroyAllWindows()
print("Listo.")
print(f"Estadísticas finales:")
print(f"Muestras totales: {total_samples}")
print(f"Conteo por dedo: {finger_counts}")