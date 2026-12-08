# handwritten-signature-recognition-dl
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

IMG_SIZE = (128, 256)  # (height, width) - suited for wide signatures


def preprocess_signature(image_path: str) -> np.ndarray:
    """Load a signature image, clean noise, crop to ink, and normalize."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # Denoise and binarize (signatures become white foreground on black background)
    denoised = cv2.GaussianBlur(img, (3, 3), 0)
    _, thresh = cv2.threshold(
        denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Crop tight bounding box around non-zero pixels
    coords = cv2.findNonZero(thresh)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        pad = 10
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(thresh.shape[1], x + w + pad)
        y1 = min(thresh.shape[0], y + h + pad)
        cropped = thresh[y0:y1, x0:x1]
    else:
        cropped = thresh

    resized = cv2.resize(cropped, (IMG_SIZE[1], IMG_SIZE[0]), interpolation=cv2.INTER_AREA)
    normalized = resized.astype("float32") / 255.0
    return np.expand_dims(normalized, axis=-1)


def build_embedding_network(input_shape=(128, 256, 1)) -> tf.keras.Model:
    """CNN backbone that maps a signature image into a compact feature vector."""
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Flatten()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    embeddings = layers.Dense(128, activation=None)(x)
    embeddings = layers.Lambda(lambda v: tf.math.l2_normalize(v, axis=1))(embeddings)

    return models.Model(inputs, embeddings, name="signature_encoder")


def build_siamese_network(input_shape=(128, 256, 1)) -> tf.keras.Model:
    """Siamese network taking two signatures and predicting similarity (0 to 1)."""
    encoder = build_embedding_network(input_shape)

    sig_a = layers.Input(shape=input_shape, name="reference_signature")
    sig_b = layers.Input(shape=input_shape, name="test_signature")

    feat_a = encoder(sig_a)
    feat_b = encoder(sig_b)

    # Element-wise L1 distance between normalized embeddings
    l1_distance = layers.Lambda(lambda pair: tf.abs(pair[0] - pair[1]))([feat_a, feat_b])
    similarity_score = layers.Dense(1, activation="sigmoid", name="similarity")(l1_distance)

    return models.Model(inputs=[sig_a, sig_b], outputs=similarity_score, name="siamese_signature_verifier")


def build_synthetic_pairs(num_pairs: int = 64):
    """Generates dummy signature-like stroke arrays so the script runs immediately."""
    rng = np.random.default_rng(42)
    pairs_a = np.zeros((num_pairs, IMG_SIZE[0], IMG_SIZE[1], 1), dtype="float32")
    pairs_b = np.zeros((num_pairs, IMG_SIZE[0], IMG_SIZE[1], 1), dtype="float32")
    labels = np.zeros((num_pairs, 1), dtype="float32")

    for i in range(num_pairs):
        y_center = rng.integers(30, IMG_SIZE[0] - 30)
        amp = rng.uniform(8, 22)
        freq = rng.uniform(0.03, 0.08)
        phase = rng.uniform(0, np.pi)

        def draw_stroke(phase_shift=0.0, y_shift=0.0):
            canvas = np.zeros((IMG_SIZE[0], IMG_SIZE[1]), dtype="float32")
            for x in range(15, IMG_SIZE[1] - 15):
                y = int(y_center + y_shift + amp * np.sin(freq * x + phase + phase_shift))
                if 2 <= y < IMG_SIZE[0] - 2:
                    canvas[y - 1 : y + 2, x - 1 : x + 2] = 1.0
            return np.expand_dims(canvas, axis=-1)

        is_genuine = i % 2 == 0
        pairs_a[i] = draw_stroke(0.0, 0.0)
        if is_genuine:
            pairs_b[i] = draw_stroke(rng.uniform(-0.1, 0.1), rng.uniform(-2.0, 2.0))
            labels[i] = 1.0
        else:
            pairs_b[i] = draw_stroke(rng.uniform(1.0, 2.5), rng.uniform(-15.0, 15.0))
            labels[i] = 0.0

    return (pairs_a, pairs_b), labels


def main():
    model = build_siamese_network()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    (x_a, x_b), y = build_synthetic_pairs(num_pairs=64)
    model.fit([x_a, x_b], y, batch_size=16, epochs=3, verbose=1)

    # Example prediction on the first pair
    score = model.predict([x_a[:1], x_b[:1]], verbose=0)[0][0]
    verdict = "GENUINE MATCH" if score >= 0.5 else "POSSIBLE FORGERY"
    print(f"Sample similarity score: {score:.4f} -> {verdict}")

    os.makedirs("artifacts", exist_ok=True)
    model.save("artifacts/siamese_signature_model.keras")
    print("Saved model to artifacts/siamese_signature_model.keras")


if __name__ == "__main__":
    main()
