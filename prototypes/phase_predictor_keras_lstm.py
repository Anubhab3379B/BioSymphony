"""
BioSymphony — LSTM Phase Predictor Prototype (TensorFlow/Keras)
================================================================
From ChatGPT conversation: TF/Keras LSTM trained on synthetic time-series.
Demonstrates the same Step 1 pipeline as the PyTorch version but using
the Keras Sequential API.

Architecture:
    LSTM(64) → Dropout(0.2) → Dense(32, relu) → Dense(4, softmax)

Run:
    uv run --extra keras python prototypes/phase_predictor_keras_lstm.py
Requires: tensorflow >= 2.14
"""

import numpy as np
import os
import json

# ── Disease phases ─────────────────────────────────────────────────────────
PHASES = ['incubation', 'escalation', 'plateau', 'decline']


def generate_time_series(phase: str, timesteps: int = 10, genes: int = 8) -> np.ndarray:
    """Generate synthetic gene-expression time-series with phase-specific signatures."""
    t = np.arange(timesteps)
    X = np.random.normal(scale=0.1, size=(timesteps, genes))

    if phase == 'incubation':
        for g in range(genes // 2):
            X[:, g] += 0.02 * t + np.random.normal(scale=0.02, size=timesteps)
    elif phase == 'escalation':
        for g in range(genes // 2):
            X[:, g] += 0.05 * (t > 6) * (t - 6) + np.random.normal(scale=0.03, size=timesteps)
    elif phase == 'plateau':
        for g in range(genes // 2):
            X[:, g] += 0.1 * np.sin(0.8 * t) + np.random.normal(scale=0.05, size=timesteps)
    elif phase == 'decline':
        for g in range(genes // 2):
            X[:, g] -= 0.03 * t + np.random.normal(scale=0.02, size=timesteps)

    X += 0.01 * np.random.normal(size=X.shape)
    return X


def build_dataset(samples_per_class: int = 400, timesteps: int = 10, genes: int = 8):
    """Build (X_train, y_train, X_test, y_test) as 3D arrays for LSTM input."""
    X_list, y_list = [], []
    for i, ph in enumerate(PHASES):
        for _ in range(samples_per_class):
            X_list.append(generate_time_series(ph, timesteps=timesteps, genes=genes))
            y_list.append(i)

    X = np.stack(X_list)       # [N, T, genes]
    y = np.array(y_list)

    idx = np.arange(len(X))
    np.random.shuffle(idx)
    X, y = X[idx], y[idx]

    split = int(0.8 * len(X))
    return X[:split], y[:split], X[split:], y[split:]


def main():
    np.random.seed(0)

    print("=" * 60)
    print("BioSymphony — Keras LSTM Phase Predictor (Step 1)")
    print("=" * 60)

    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.utils import to_categorical
    except ImportError:
        print("\n[ERROR] TensorFlow not installed.")
        print("  Install with:  uv pip install tensorflow>=2.14")
        print("  Or run with:   uv run --extra keras python prototypes/phase_predictor_keras_lstm.py")
        return

    X_train, y_train, X_test, y_test = build_dataset()
    timesteps, genes = X_train.shape[1], X_train.shape[2]

    y_train_cat = to_categorical(y_train, num_classes=len(PHASES))
    y_test_cat  = to_categorical(y_test, num_classes=len(PHASES))

    # Build LSTM model
    model = Sequential([
        LSTM(64, input_shape=(timesteps, genes)),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(len(PHASES), activation='softmax'),
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()

    print("\nTraining for 10 epochs...")
    history = model.fit(
        X_train, y_train_cat,
        validation_data=(X_test, y_test_cat),
        epochs=10,
        batch_size=64,
        verbose=2,
    )

    loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)

    # Save model and results
    os.makedirs('models', exist_ok=True)
    model.save('models/lstm_phase_predictor.h5')

    results = {
        'test_accuracy': float(acc),
        'test_loss': float(loss),
        'history': {k: [float(v) for v in vals] for k, vals in history.history.items()},
    }

    os.makedirs('results', exist_ok=True)
    with open('results/keras_lstm_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n  Test Accuracy: {acc:.4f}")
    print(f"  Model saved to: models/lstm_phase_predictor.h5")
    print(f"  Results saved to: results/keras_lstm_results.json")


if __name__ == '__main__':
    main()
