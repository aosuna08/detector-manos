import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import keras
import tensorflow as tf
from keras import layers

CSV_PATH = "dataset_rnn_manos.csv"

# 1) Cargar dataset
df = pd.read_csv(CSV_PATH)

# Detectar automáticamente la columna de etiqueta y la de timestamp
# (el dataset actual no tiene encabezados claros, las últimas columnas suelen ser la etiqueta y la marca de tiempo)
label_col = df.columns[-2]
timestamp_col = df.columns[-1]

X = df.drop(columns=[label_col, timestamp_col], errors="ignore").values.astype("float32")
y = df[label_col].values.astype("int32")  # 1..5

# Convertir labels de 1-5 a 0-4 para el modelo
y = y - 1  # Ahora: 0..4

# 2) Split (estratificado)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 3) Normalizar (clave para redes)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype("float32")
X_test  = scaler.transform(X_test).astype("float32")

# 4) Modelo MLP mejorado con más capas y regularización
print(f"Forma de datos: X={X.shape}, y={y.shape}")
print(f"Número de características (features): {X.shape[1]}")

model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],), name="input_layer"),  # X.shape[1] = 320
    layers.Dense(128, activation="relu", name="hidden1"),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    layers.Dense(64, activation="relu", name="hidden2"),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(32, activation="relu", name="hidden3"),
    layers.Dropout(0.2),
    layers.Dense(5, activation="softmax", name="output_layer")  # 5 clases (0-4)
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
    run_eagerly=True  # Mejora rendimiento
)

# 5) Callbacks mejorados
early = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=20,
    restore_best_weights=True,
    min_delta=0.001  # Mejora significativa
)

# Learning Rate Scheduler para adaptar tasa
lr_scheduler = keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=10,
    min_lr=1e-6
)

callbacks = [early, lr_scheduler]

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=500,  # Aumentado para mejor convergencia
    batch_size=64,  # Aumentado para mejor procesamiento
    callbacks=callbacks,
    verbose=1,
    shuffle=True  # Mejora generalización
)

# 6) Evaluación
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test accuracy: {test_acc:.4f}")

# 7) Guardar modelo + scaler
model.save("modelo_manos.keras")
import joblib
joblib.dump(scaler, "scaler_manos.joblib")

print("Guardado: modelo_manos.keras y scaler_manos.joblib")

# 8) Matriz de confusión
print("\n=== MATRIZ DE CONFUSIÓN ===")

# Predecir sobre el conjunto de prueba
y_pred_probs = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

# Calcular matriz de confusión
cm = confusion_matrix(y_test, y_pred)

# Obtener etiquetas únicas ordenadas
labels = sorted(np.unique(np.concatenate([y_test, y_pred])))

# Imprimir matriz de confusión en texto
print("Matriz de confusión:")
print(cm)

# Imprimir reporte de clasificación
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred, labels=labels))

# Visualizar matriz de confusión
plt.figure(figsize=(10, 8))
# Convertir labels de vuelta a 1-5 para visualización
display_labels = [i+1 for i in labels]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=[f'Dedo {i}' for i in display_labels],
            yticklabels=[f'Dedo {i}' for i in display_labels])
plt.title('Matriz de Confusión')
plt.xlabel('Predicho')
plt.ylabel('Verdadero')
plt.tight_layout()
plt.savefig('matriz_confusion.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nMatriz de confusión guardada como 'matriz_confusion.png'")