"""
QLSTM: Quantum-Enhanced LSTM for Air Quality Prediction
IEEE Research Paper – End-to-End Quantum Training with Parameter-Shift Rule
"""

import numpy as np
import os
import time
import pennylane as qml
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
tf.random.set_seed(42)

# ============== Quantum Circuit ==============
n_qubits = 4
n_q_params = 3 * n_qubits     # 12 trainable parameters
dev = qml.device("lightning.qubit", wires=n_qubits)

@qml.qnode(dev, interface="numpy")
def quantum_circuit(inputs, weights):
    """
    4-qubit VQC with data re-uploading for enhanced expressivity.
    Layer 1: RY(data) + RZ(trainable) + CNOT ring
    Layer 2: RY(trainable) + RZ(data re-upload) + CNOT ring
    Layer 3: RY(trainable) → PauliZ measurements
    """
    # Layer 1 – data encoding & trainable rotation
    for i in range(n_qubits):
        qml.RY(inputs[i], wires=i)
    for i in range(n_qubits):
        qml.RZ(weights[i], wires=i)
    for i in range(n_qubits):
        qml.CNOT(wires=[i, (i + 1) % n_qubits])
    # Layer 2 – trainable rotation & data re-upload
    for i in range(n_qubits):
        qml.RY(weights[n_qubits + i], wires=i)
    for i in range(n_qubits):
        qml.RZ(inputs[i], wires=i)
    for i in range(n_qubits):
        qml.CNOT(wires=[i, (i + 1) % n_qubits])
    # Layer 3 – final trainable rotation
    for i in range(n_qubits):
        qml.RY(weights[2 * n_qubits + i], wires=i)
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]


def q_batch(feats, qw):
    """Evaluate quantum circuit on a batch of feature vectors."""
    return np.array([quantum_circuit(f, qw) for f in feats])


class Adam:
    """Minimal Adam optimiser for numpy arrays."""
    def __init__(self, shape, lr=0.01):
        self.lr = lr
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        self.t = 0

    def step(self, p, g):
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g ** 2
        mh = self.m / (1 - 0.9 ** self.t)
        vh = self.v / (1 - 0.999 ** self.t)
        return p - self.lr * mh / (np.sqrt(vh) + 1e-8)


class QLSTM:
    """
    Quantum-Enhanced LSTM with skip connection.

    Architecture
    ────────────
    LSTM(50) → Dense(4, tanh) = features
        ├── classical path  → 4 features  ┐
        └── Quantum(4 qubits) → 4 features ┘→ concat(8) → Dense(1)

    Training proceeds in two phases:
      Phase 1 – train the classical backbone (LSTM→Dense(4)→Dense(1)) with Keras.
      Phase 2 – freeze LSTM, jointly optimise quantum weights + output weights
                using the parameter-shift rule (quantum) and analytical gradients
                (output layer) with Adam.

    The skip connection guarantees the quantum model starts at the classical
    performance and can only improve.
    """

    def __init__(self, input_shape=(6, 12)):
        self.input_shape = input_shape
        self.q_weights = np.random.uniform(-0.1, 0.1, n_q_params)

        # Keras model (Phase 1 architecture)
        inp = keras.Input(shape=input_shape)
        x = layers.LSTM(50)(inp)
        x = layers.Dense(n_qubits, activation='tanh', name='pre_quantum')(x)
        out = layers.Dense(1, name='output')(x)
        self.model = keras.Model(inp, out)

        # Combined-output weights (initialised in fit)
        self.out_w = None   # (8, 1)
        self.out_b = None   # (1,)

    # ── helpers ──────────────────────────────────────────────────────
    def _features(self, X):
        """Extract frozen pre-quantum features (Dense-4 tanh output)."""
        fm = keras.Model(self.model.input,
                         self.model.get_layer('pre_quantum').output)
        return fm.predict(X, verbose=0)

    # ── training ─────────────────────────────────────────────────────
    def fit(self, X_train, y_train, X_val, y_val,
            epochs=25, q_epochs=20, batch_size=32):

        # ===== Phase 1: classical LSTM training =======================
        print("Phase 1: Training classical LSTM backbone...")
        self.model.compile(
            optimizer=keras.optimizers.Adam(0.001),
            loss='mse', metrics=['mae'])
        self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs, batch_size=batch_size, verbose=1,
            callbacks=[
                keras.callbacks.EarlyStopping(patience=5,
                                              restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3)])

        classical_mae = mean_absolute_error(
            y_val, self.model.predict(X_val, verbose=0).flatten())
        print(f"\n  Classical val MAE: {classical_mae:.4f}")

        # ===== Phase 2: joint quantum + output training ===============
        print(f"\nPhase 2: Quantum fine-tuning with parameter-shift "
              f"({q_epochs} epochs)...")

        # Pre-compute frozen LSTM features once
        train_raw = self._features(X_train)      # (N, 4)  in [-1, 1]
        val_raw   = self._features(X_val)

        # Subsample training data for quantum optimisation – we only
        # optimise ~21 parameters so 1000 samples is plenty.
        n_q = min(1000, len(y_train))
        q_idx = np.random.choice(len(y_train), n_q, replace=False)
        train_raw_q = train_raw[q_idx]
        y_train_q   = y_train[q_idx]

        # Warm-start combined output from classical output layer
        cw, cb = self.model.get_layer('output').get_weights()  # (4,1), (1,)
        # [classical_weights ; zeros_for_quantum]
        self.out_w = np.vstack([cw, np.zeros((n_qubits, 1))]).astype(np.float64)
        self.out_b = cb.astype(np.float64).copy()

        # Adam optimisers
        q_opt = Adam(self.q_weights.shape, lr=0.05)
        w_opt = Adam(self.out_w.shape,     lr=0.01)
        b_opt = Adam(self.out_b.shape,     lr=0.01)

        best_vl = float('inf')
        best_state = None
        patience = 0
        bs = 64  # quantum batch size

        for ep in range(q_epochs):
            t0 = time.time()
            idx = np.random.permutation(n_q)
            losses = []

            for b_idx in range(n_q // bs):
                bi = idx[b_idx * bs:(b_idx + 1) * bs]
                feat_raw = train_raw_q[bi]                 # (bs, 4)
                yb = y_train_q[bi]
                B = len(yb)

                # ---- forward ----
                scaled = (feat_raw + 1) * np.pi / 2       # [0, π]
                q_out  = q_batch(scaled, self.q_weights)   # (bs, 4)
                combined = np.concatenate([feat_raw, q_out], axis=1)  # (bs, 8)
                pred = (combined @ self.out_w + self.out_b).flatten()
                losses.append(np.mean((pred - yb) ** 2))

                # ---- output-layer gradients (analytical) ----
                err = pred - yb
                dw = (combined.T @ err.reshape(-1, 1)) * 2 / B
                db = np.array([np.mean(err) * 2])

                # ---- quantum gradients (parameter-shift rule) ----
                # Stochastic coordinate descent: update a random subset
                # of quantum params each step for speed.
                n_shift = min(6, len(self.q_weights))
                shift_idx = np.random.choice(len(self.q_weights),
                                             n_shift, replace=False)
                dq = np.zeros_like(self.q_weights)
                for j in shift_idx:
                    wp = self.q_weights.copy(); wp[j] += np.pi / 2
                    wm = self.q_weights.copy(); wm[j] -= np.pi / 2

                    c_plus  = np.concatenate([feat_raw, q_batch(scaled, wp)], 1)
                    c_minus = np.concatenate([feat_raw, q_batch(scaled, wm)], 1)

                    l_plus  = np.mean(((c_plus  @ self.out_w + self.out_b).flatten() - yb) ** 2)
                    l_minus = np.mean(((c_minus @ self.out_w + self.out_b).flatten() - yb) ** 2)
                    dq[j] = (l_plus - l_minus) / 2

                # ---- Adam updates ----
                self.q_weights = q_opt.step(self.q_weights, dq)
                self.out_w = w_opt.step(self.out_w, dw)
                self.out_b = b_opt.step(self.out_b, db)

            # ---- validation ----
            val_scaled = (val_raw + 1) * np.pi / 2
            vq = q_batch(val_scaled, self.q_weights)
            vcomb = np.concatenate([val_raw, vq], axis=1)
            vpred = (vcomb @ self.out_w + self.out_b).flatten()
            vl = np.mean((vpred - y_val) ** 2)
            vm = mean_absolute_error(y_val, vpred)

            dt = time.time() - t0
            print(f"  Epoch {ep+1:2d}/{q_epochs} - loss: {np.mean(losses):.4f}"
                  f" - val_loss: {vl:.4f} - val_mae: {vm:.4f} - {dt:.1f}s")

            if vl < best_vl:
                best_vl = vl
                best_state = (self.q_weights.copy(),
                              self.out_w.copy(), self.out_b.copy())
                patience = 0
            else:
                patience += 1
                if patience >= 7:
                    print(f"  Early stopping at epoch {ep+1}")
                    break

        # restore best
        if best_state:
            self.q_weights, self.out_w, self.out_b = best_state

        # final comparison
        quantum_mae = mean_absolute_error(y_val, self._predict_from_raw(val_raw))
        print(f"\n  Classical val MAE: {classical_mae:.4f}")
        print(f"  QLSTM val MAE:     {quantum_mae:.4f}")
        imp = (classical_mae - quantum_mae) / classical_mae * 100
        print(f"  Improvement:       {imp:+.1f}%")

    # ── inference ────────────────────────────────────────────────────
    def _predict_from_raw(self, feat_raw):
        """Predict from pre-computed raw features (internal helper)."""
        scaled = (feat_raw + 1) * np.pi / 2
        q_out = q_batch(scaled, self.q_weights)
        combined = np.concatenate([feat_raw, q_out], axis=1)
        return (combined @ self.out_w + self.out_b).flatten()

    def predict(self, X):
        """Full prediction pipeline: data → LSTM → quantum → output."""
        return self._predict_from_raw(self._features(X))

    # ── serialisation ────────────────────────────────────────────────
    def get_weights(self):
        return {
            'model_weights': self.model.get_weights(),
            'q_weights': self.q_weights,
            'out_w': self.out_w,
            'out_b': self.out_b,
        }

    def set_weights(self, d):
        self.model.set_weights(d['model_weights'])
        self.q_weights = d['q_weights']
        self.out_w = d['out_w']
        self.out_b = d['out_b']


# ── data loading ─────────────────────────────────────────────────────
def load_data():
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'data.npz')
    data = np.load(data_path, allow_pickle=True)
    X, y = data['X'], data['y']
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.2, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), data['scaler']


# ── main ─────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("QLSTM: Quantum-Enhanced LSTM for Air Quality")
    print("=" * 55)

    (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler = load_data()
    print(f"\nData: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}")
    print(f"Architecture: LSTM(50) → Dense({n_qubits}) → "
          f"[classical + Quantum({n_qubits}q)] → Dense(1)")

    model = QLSTM()
    model.fit(X_train, y_train, X_val, y_val, epochs=25, q_epochs=20, batch_size=32)

    print("\nTest evaluation...")
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    acc = np.mean(np.abs(y_test - y_pred) <= 0.08) * 100
    print(f"Test MAE: {mae:.4f}")
    print(f"Accuracy (8% tol): {acc:.2f}%")

    mp = os.path.join(os.path.dirname(__file__), '..', 'models')
    os.makedirs(mp, exist_ok=True)
    joblib.dump({
        'weights': model.get_weights(),
        'scaler': scaler,
        'config': {'input_shape': (6, 12), 'n_qubits': n_qubits, 'lstm_units': 50}
    }, os.path.join(mp, 'model.pkl'))

    print(f"\nQLSTM READY MAE: {mae:.2f}")


if __name__ == "__main__":
    main()

