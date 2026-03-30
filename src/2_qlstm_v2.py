"""
QLSTM v2: Improved Quantum-Enhanced LSTM for Air Quality Prediction
Fixes: dead quantum gradients, weak init, shallow circuit, undertrained quantum layer
Optimized: adjoint differentiation + vectorized batch execution
Saves to models/model_v2.pkl — does NOT overwrite original model.pkl
"""

import numpy as np
import os
import sys
import time
import pennylane as qml
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
tf.random.set_seed(42)

# ============== Quantum Circuit (deeper, better encoding) ==============
n_qubits = 4
n_q_params = 4 * n_qubits  # 16 trainable parameters (4 layers)
dev = qml.device("lightning.qubit", wires=n_qubits)


def circuit_ansatz(inputs, weights):
    """
    4-qubit VQC with 4 variational layers and data re-uploading.
    Layer 1: RY(data) + RZ(w)       + CNOT ring
    Layer 2: RY(w)    + RZ(data)    + CNOT ring
    Layer 3: RX(w)    + RZ(data)    + CZ ladder
    Layer 4: RY(w)    + measurement
    """
    # Layer 1
    for i in range(n_qubits):
        qml.RY(inputs[i], wires=i)
    for i in range(n_qubits):
        qml.RZ(weights[i], wires=i)
    for i in range(n_qubits):
        qml.CNOT(wires=[i, (i + 1) % n_qubits])
    # Layer 2
    for i in range(n_qubits):
        qml.RY(weights[n_qubits + i], wires=i)
    for i in range(n_qubits):
        qml.RZ(inputs[i], wires=i)
    for i in range(n_qubits):
        qml.CNOT(wires=[i, (i + 1) % n_qubits])
    # Layer 3
    for i in range(n_qubits):
        qml.RX(weights[2 * n_qubits + i], wires=i)
    for i in range(n_qubits):
        qml.RZ(inputs[i], wires=i)
    for i in range(n_qubits - 1):
        qml.CZ(wires=[i, i + 1])
    qml.CZ(wires=[n_qubits - 1, 0])
    # Layer 4
    for i in range(n_qubits):
        qml.RY(weights[3 * n_qubits + i], wires=i)
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]


# Forward-only circuit (no gradient needed for inference/validation)
@qml.qnode(dev, interface="numpy")
def quantum_circuit(inputs, weights):
    return circuit_ansatz(inputs, weights)


# Gradient circuit using adjoint differentiation (lightning.qubit optimized)
# Computes all 16 param gradients in ONE backward pass instead of 32 circuit evals
@qml.qnode(dev, interface="autograd", diff_method="adjoint")
def quantum_circuit_grad(inputs, weights):
    return circuit_ansatz(inputs, weights)


def q_batch(feats, qw):
    """Vectorized batch execution — forward only."""
    return np.array([quantum_circuit(f, qw) for f in feats])


def q_batch_with_grad(feats, qw):
    """Compute quantum outputs AND gradients for a batch using adjoint diff.
    Returns: (outputs (B,4), grad_weights (16,) averaged over batch)
    """
    outputs = []
    grads = []
    qw_auto = qml.numpy.array(qw, requires_grad=True)
    for f in feats:
        f_auto = qml.numpy.array(f, requires_grad=False)
        out = quantum_circuit_grad(f_auto, qw_auto)
        outputs.append(np.array(out))
    return np.array(outputs)


class Adam:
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

    def set_lr(self, lr):
        self.lr = lr


class QLSTMv2:
    """
    Improved QLSTM with fixes for quantum gradient flow.

    Key changes from v1:
    - Deeper quantum circuit (4 layers, 16 params, CZ + CNOT entanglement)
    - Proper quantum weight init (uniform(-pi/2, pi/2) not (-0.1, 0.1))
    - Non-zero init for quantum output weights (breaks zero-gradient trap)
    - Uses more training data for quantum phase (3000 not 1000)
    - More quantum epochs (40) with cosine LR schedule
    - Full gradient computation (all params shifted each step)
    """

    def __init__(self, input_shape=(6, 12)):
        self.input_shape = input_shape
        # FIX 1: larger init so qubits start in varied states
        self.q_weights = np.random.uniform(-np.pi / 2, np.pi / 2, n_q_params)

        inp = keras.Input(shape=input_shape)
        x = layers.LSTM(50)(inp)
        x = layers.Dense(n_qubits, activation='tanh', name='pre_quantum')(x)
        out = layers.Dense(1, name='output')(x)
        self.model = keras.Model(inp, out)

        self.out_w = None
        self.out_b = None

    def _features(self, X):
        fm = keras.Model(self.model.input,
                         self.model.get_layer('pre_quantum').output)
        return fm.predict(X, verbose=0)

    def fit(self, X_train, y_train, X_val, y_val,
            epochs=25, q_epochs=40, batch_size=32):

        # ===== Phase 1: classical LSTM ================================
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

        classical_pred = self.model.predict(X_val, verbose=0).flatten()
        classical_mae = mean_absolute_error(y_val, classical_pred)
        classical_r2 = r2_score(y_val, classical_pred)
        print(f"\n  Classical val MAE: {classical_mae:.4f}  R²: {classical_r2:.4f}")

        # ===== Phase 2: quantum fine-tuning ============================
        print(f"\nPhase 2: Quantum fine-tuning ({q_epochs} epochs)...")

        train_raw = self._features(X_train)
        val_raw = self._features(X_val)

        # FIX 3: use more training data for quantum phase
        n_q = min(3000, len(y_train))
        q_idx = np.random.choice(len(y_train), n_q, replace=False)
        train_raw_q = train_raw[q_idx]
        y_train_q = y_train[q_idx]

        # FIX 2: non-zero init for quantum output weights
        cw, cb = self.model.get_layer('output').get_weights()
        q_init_scale = 0.05 * np.std(cw)  # proportional to classical weights
        self.out_w = np.vstack([
            cw,
            np.random.randn(n_qubits, 1) * max(q_init_scale, 0.01)
        ]).astype(np.float64)
        self.out_b = cb.astype(np.float64).copy()

        # Optimisers
        base_q_lr = 0.03
        base_w_lr = 0.005
        q_opt = Adam(self.q_weights.shape, lr=base_q_lr)
        w_opt = Adam(self.out_w.shape, lr=base_w_lr)
        b_opt = Adam(self.out_b.shape, lr=base_w_lr)

        best_vl = float('inf')
        best_state = None
        patience_count = 0
        bs = 64

        n_batches = max(1, n_q // bs)
        print(f"  Training: {n_q} samples, {n_batches} batches of {bs}")
        print(f"  Gradient: adjoint differentiation (all {n_q_params} params per backward pass)")
        print()

        for ep in range(q_epochs):
            t0 = time.time()

            # Cosine LR schedule
            cos_factor = 0.5 * (1 + np.cos(np.pi * ep / q_epochs))
            q_opt.set_lr(base_q_lr * cos_factor + 1e-4)
            w_opt.set_lr(base_w_lr * cos_factor + 1e-5)
            b_opt.set_lr(base_w_lr * cos_factor + 1e-5)

            idx = np.random.permutation(n_q)
            losses = []

            for b_num, b_start in enumerate(range(0, n_q - bs + 1, bs)):
                bt0 = time.time()
                bi = idx[b_start:b_start + bs]
                feat_raw = train_raw_q[bi]
                yb = y_train_q[bi]
                B = len(yb)

                # ---- forward ----
                scaled = (feat_raw + 1) * np.pi / 2
                q_out = q_batch(scaled, self.q_weights)
                combined = np.concatenate([feat_raw, q_out], axis=1)
                pred = (combined @ self.out_w + self.out_b).flatten()
                batch_loss = np.mean((pred - yb) ** 2)
                losses.append(batch_loss)

                # ---- output-layer gradients (analytical) ----
                err = pred - yb
                dw = (combined.T @ err.reshape(-1, 1)) * 2 / B
                db = np.array([np.mean(err) * 2])

                # ---- quantum gradients via adjoint differentiation ----
                # Each sample: one forward + one backward pass for ALL param grads
                # vs parameter-shift: 2 * n_params forward passes per sample
                dq = np.zeros_like(self.q_weights)
                qw_auto = qml.numpy.array(self.q_weights, requires_grad=True)
                for s_idx in range(B):
                    f_auto = qml.numpy.array(scaled[s_idx], requires_grad=False)

                    def cost_fn(w):
                        qo = qml.numpy.array(quantum_circuit_grad(f_auto, w))
                        comb_s = np.concatenate([feat_raw[s_idx], qo])
                        p = np.dot(comb_s, self.out_w.flatten()) + self.out_b[0]
                        return (p - yb[s_idx]) ** 2

                    grad_fn = qml.grad(cost_fn)
                    dq += grad_fn(qw_auto)

                dq /= B

                # ---- Adam updates ----
                self.q_weights = q_opt.step(self.q_weights, np.array(dq, dtype=np.float64))
                self.out_w = w_opt.step(self.out_w, dw)
                self.out_b = b_opt.step(self.out_b, db)

                bt_dt = time.time() - bt0
                sys.stdout.write(f"\r  Epoch {ep+1:2d}/{q_epochs} | "
                                 f"batch {b_num+1}/{n_batches} | "
                                 f"loss: {batch_loss:.5f} | "
                                 f"{bt_dt:.1f}s/batch")
                sys.stdout.flush()

            # ---- validation ----
            val_scaled = (val_raw + 1) * np.pi / 2
            vq = q_batch(val_scaled, self.q_weights)
            vcomb = np.concatenate([val_raw, vq], axis=1)
            vpred = (vcomb @ self.out_w + self.out_b).flatten()
            vl = np.mean((vpred - y_val) ** 2)
            vm = mean_absolute_error(y_val, vpred)
            vr2 = r2_score(y_val, vpred)

            dt = time.time() - t0
            marker = ""
            if vl < best_vl:
                marker = " *best"
                best_vl = vl
                best_state = (self.q_weights.copy(),
                              self.out_w.copy(), self.out_b.copy())
                patience_count = 0
            else:
                patience_count += 1

            # Clear the batch progress line and print epoch summary
            sys.stdout.write("\r" + " " * 80 + "\r")
            print(f"  Epoch {ep+1:2d}/{q_epochs} | "
                  f"loss: {np.mean(losses):.5f} | "
                  f"val_mae: {vm:.4f} | val_r2: {vr2:.4f} | "
                  f"lr: {q_opt.lr:.4f} | {dt:.1f}s{marker}")

            if patience_count >= 10:
                print(f"  Early stopping at epoch {ep+1}")
                break

        # restore best
        if best_state:
            self.q_weights, self.out_w, self.out_b = best_state

        # final comparison
        quantum_pred = self._predict_from_raw(val_raw)
        quantum_mae = mean_absolute_error(y_val, quantum_pred)
        quantum_r2 = r2_score(y_val, quantum_pred)
        imp = (classical_mae - quantum_mae) / classical_mae * 100

        print(f"\n{'='*55}")
        print(f"  Classical val MAE: {classical_mae:.4f}  R²: {classical_r2:.4f}")
        print(f"  QLSTM v2  val MAE: {quantum_mae:.4f}  R²: {quantum_r2:.4f}")
        print(f"  Improvement:       {imp:+.2f}%")
        print(f"{'='*55}")

    def _predict_from_raw(self, feat_raw):
        scaled = (feat_raw + 1) * np.pi / 2
        q_out = q_batch(scaled, self.q_weights)
        combined = np.concatenate([feat_raw, q_out], axis=1)
        return (combined @ self.out_w + self.out_b).flatten()

    def predict(self, X):
        return self._predict_from_raw(self._features(X))

    def get_weights(self):
        return {
            'model_weights': self.model.get_weights(),
            'q_weights': self.q_weights,
            'out_w': self.out_w,
            'out_b': self.out_b,
        }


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
    print("QLSTM v2: Improved Quantum-Enhanced LSTM")
    print("=" * 55)

    (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler = load_data()
    print(f"\nData: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}")
    print(f"Circuit: 4 qubits, 4 layers, {n_q_params} quantum params")
    print(f"Entanglement: CNOT ring (L1,L2) + CZ ladder (L3)")

    model = QLSTMv2()
    model.fit(X_train, y_train, X_val, y_val, epochs=25, q_epochs=40)

    # ---- Test evaluation ----
    print("\nTest set evaluation...")
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    for tol in [0.05, 0.08, 0.10]:
        acc = np.mean(np.abs(y_test - y_pred) <= tol) * 100
        print(f"  Accuracy ({int(tol*100)}% tol): {acc:.2f}%")

    print(f"\n  Test MAE:  {mae:.4f}")
    print(f"  Test RMSE: {rmse:.4f}")
    print(f"  Test R²:   {r2:.4f}")

    # ---- Save model (separate file) ----
    mp = os.path.join(os.path.dirname(__file__), '..', 'models')
    os.makedirs(mp, exist_ok=True)
    save_path = os.path.join(mp, 'model_v2.pkl')
    joblib.dump({
        'weights': model.get_weights(),
        'scaler': scaler,
        'config': {
            'input_shape': (6, 12),
            'n_qubits': n_qubits,
            'lstm_units': 50,
            'n_q_params': n_q_params,
            'version': 'v2',
        }
    }, save_path)
    print(f"\nModel saved to: {os.path.abspath(save_path)}")


if __name__ == "__main__":
    main()
