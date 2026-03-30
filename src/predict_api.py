"""
QLSTM Prediction API for Flask Backend
Provides predict_next_6h() function for air quality forecasting

Usage:
    from predict_api import QLSTMPredictor

    predictor = QLSTMPredictor()
    predictions = predictor.predict_next_6h(recent_data)
"""

import numpy as np
import os
import joblib
import pennylane as qml
from tensorflow import keras
from tensorflow.keras import layers

# ============== Quantum Circuit (must match training) ==============
n_qubits = 4
n_q_params = 16
dev = qml.device("lightning.qubit", wires=n_qubits)


def circuit_ansatz(inputs, weights):
    """4-layer VQC matching training architecture"""
    # Layer 1: RY(data) + RZ(w) + CNOT ring
    for i in range(n_qubits):
        qml.RY(inputs[i], wires=i)
    for i in range(n_qubits):
        qml.RZ(weights[i], wires=i)
    for i in range(n_qubits):
        qml.CNOT(wires=[i, (i + 1) % n_qubits])
    # Layer 2: RY(w) + RZ(data) + CNOT ring
    for i in range(n_qubits):
        qml.RY(weights[n_qubits + i], wires=i)
    for i in range(n_qubits):
        qml.RZ(inputs[i], wires=i)
    for i in range(n_qubits):
        qml.CNOT(wires=[i, (i + 1) % n_qubits])
    # Layer 3: RX(w) + RZ(data) + CZ ladder
    for i in range(n_qubits):
        qml.RX(weights[2 * n_qubits + i], wires=i)
    for i in range(n_qubits):
        qml.RZ(inputs[i], wires=i)
    for i in range(n_qubits - 1):
        qml.CZ(wires=[i, i + 1])
    qml.CZ(wires=[n_qubits - 1, 0])
    # Layer 4: RY(w) + measurement
    for i in range(n_qubits):
        qml.RY(weights[3 * n_qubits + i], wires=i)
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]


@qml.qnode(dev, interface="numpy")
def quantum_circuit(inputs, weights):
    return circuit_ansatz(inputs, weights)


class QLSTMPredictor:
    """
    QLSTM Predictor for Flask API integration.

    Attributes:
        model: Keras LSTM backbone
        q_weights: Trained quantum circuit parameters
        out_w, out_b: Output layer weights
        scaler: MinMaxScaler for input normalization
        feature_names: List of 12 input features
    """

    # Expected feature columns (must match training data)
    FEATURE_NAMES = [
        'CO(GT)', 'PT08.S1(CO)', 'NMHC(GT)', 'C6H6(GT)',
        'PT08.S2(NMHC)', 'NOx(GT)', 'PT08.S3(NOx)', 'NO2(GT)',
        'PT08.S4(NO2)', 'PT08.S5(O3)', 'T', 'RH'
    ]

    def __init__(self, model_path=None):
        """
        Initialize predictor with trained QLSTM v2 model.

        Args:
            model_path: Path to model_v2.pkl (default: models/model_v2.pkl)
        """
        if model_path is None:
            model_path = os.path.join(
                os.path.dirname(__file__), '..', 'models', 'model_v2.pkl'
            )

        model_data = joblib.load(model_path)
        weights = model_data['weights']
        config = model_data['config']

        # Rebuild LSTM backbone
        inputs = keras.Input(shape=config['input_shape'])
        x = layers.LSTM(config['lstm_units'])(inputs)
        x = layers.Dense(config['n_qubits'], activation='tanh', name='pre_quantum')(x)
        outputs = layers.Dense(1, name='output')(x)
        self.model = keras.Model(inputs=inputs, outputs=outputs)
        self.model.set_weights(weights['model_weights'])

        # Pre-quantum feature extractor
        self.feature_extractor = keras.Model(
            inputs=self.model.input,
            outputs=self.model.get_layer('pre_quantum').output
        )

        # Quantum and output layer weights
        self.q_weights = weights['q_weights']
        self.out_w = weights['out_w']
        self.out_b = weights['out_b']

        # Scaler for denormalization
        self.scaler = model_data['scaler']

        self._loaded = True

    def _predict_single_window(self, window):
        """
        Predict for a single 6-step window.

        Args:
            window: np.array of shape (6, 12) - normalized features

        Returns:
            float: Predicted CO(GT) value (normalized)
        """
        # Get classical features from LSTM
        feat_raw = self.feature_extractor.predict(
            window.reshape(1, 6, 12), verbose=0
        )[0]  # shape (4,)

        # Scale for quantum circuit
        scaled = (feat_raw + 1) * np.pi / 2

        # Quantum forward pass
        q_out = np.array(quantum_circuit(scaled, self.q_weights))

        # Skip connection combination
        combined = np.concatenate([feat_raw, q_out])  # shape (8,)

        # Final prediction
        pred = float(np.dot(combined, self.out_w.flatten()) + self.out_b[0])

        return pred

    def predict_next_6h(self, recent_data, return_raw=False):
        """
        Predict next 6 hours of CO(GT) concentrations.

        This function takes the 6 most recent hourly readings and
        iteratively predicts each of the next 6 hours.

        Args:
            recent_data: Input data in one of these formats:
                - np.array of shape (6, 12): Pre-normalized sliding window
                - np.array of shape (6, 12): Raw sensor readings (will be normalized)
                - dict with keys matching FEATURE_NAMES and 6 values each
                - list of 6 dicts, each containing the 12 features
            return_raw: If True, return raw normalized values.
                       If False (default), return denormalized CO(GT) values.

        Returns:
            dict: {
                'predictions': list of 6 predicted CO(GT) values,
                'hours': [1, 2, 3, 4, 5, 6],
                'unit': 'mg/m³' if denormalized, 'normalized' otherwise
            }

        Example:
            >>> predictor = QLSTMPredictor()
            >>> data = np.random.rand(6, 12)  # 6 hours x 12 features
            >>> result = predictor.predict_next_6h(data)
            >>> print(result['predictions'])
            [2.1, 2.3, 2.5, 2.4, 2.2, 2.0]
        """
        # Convert input to (6, 12) array
        window = self._prepare_input(recent_data)

        predictions = []
        current_window = window.copy()

        # Predict 6 steps ahead
        for step in range(6):
            pred = self._predict_single_window(current_window)
            predictions.append(pred)

            # Shift window and insert prediction for next iteration
            # Roll window: remove oldest, add newest with predicted CO(GT)
            new_row = current_window[-1].copy()  # Copy last row
            new_row[0] = pred  # Update CO(GT) with prediction
            current_window = np.vstack([current_window[1:], new_row])

        # Denormalize if requested
        if not return_raw:
            predictions = self._denormalize_co(predictions)
            unit = 'mg/m³'
        else:
            unit = 'normalized'

        return {
            'predictions': predictions,
            'hours': list(range(1, 7)),
            'unit': unit,
            'feature_names': self.FEATURE_NAMES
        }

    def _prepare_input(self, data):
        """Convert various input formats to normalized (6, 12) array"""
        if isinstance(data, np.ndarray):
            if data.shape == (6, 12):
                # Check if already normalized (values between 0 and 1)
                if data.min() >= 0 and data.max() <= 1:
                    return data
                else:
                    # Normalize using stored scaler
                    return self._normalize(data)
            else:
                raise ValueError(f"Expected shape (6, 12), got {data.shape}")

        elif isinstance(data, dict):
            # dict with feature names as keys, each containing 6 values
            arr = np.array([data[f] for f in self.FEATURE_NAMES]).T
            return self._normalize(arr)

        elif isinstance(data, list) and len(data) == 6:
            # List of 6 dicts
            arr = np.array([[d[f] for f in self.FEATURE_NAMES] for d in data])
            return self._normalize(arr)

        else:
            raise ValueError(
                "Input must be: np.array(6,12), dict with feature arrays, "
                "or list of 6 feature dicts"
            )

    def _normalize(self, data):
        """Normalize data using stored scaler"""
        # Reshape for scaler: (6, 12) -> (6, 12)
        return self.scaler.item().transform(data)

    def _denormalize_co(self, predictions):
        """Denormalize CO(GT) predictions"""
        scaler = self.scaler.item()
        # CO(GT) is at index 0
        result = []
        for p in predictions:
            # Create dummy array with prediction at index 0
            dummy = np.zeros((1, 12))
            dummy[0, 0] = p
            # Inverse transform and extract CO value
            denorm = scaler.inverse_transform(dummy)[0, 0]
            result.append(round(float(denorm), 3))
        return result

    def get_model_info(self):
        """Return model metadata for API health check"""
        return {
            'model': 'QLSTM v2',
            'qubits': n_qubits,
            'quantum_params': n_q_params,
            'architecture': 'LSTM(50) + VQC(4L,16p) + Skip Connection',
            'input_shape': '(6, 12)',
            'features': self.FEATURE_NAMES,
            'output': 'CO(GT) concentration',
            'status': 'loaded' if self._loaded else 'error'
        }


# ============== Flask-ready functions ==============

# Global predictor instance (lazy loaded)
_predictor = None


def get_predictor():
    """Get or create global predictor instance"""
    global _predictor
    if _predictor is None:
        _predictor = QLSTMPredictor()
    return _predictor


def predict_next_6h(recent_data, return_raw=False):
    """
    Convenience function for Flask routes.

    Usage in Flask:
        from predict_api import predict_next_6h

        @app.route('/predict', methods=['POST'])
        def predict():
            data = request.json['readings']  # 6 hours of sensor data
            result = predict_next_6h(data)
            return jsonify(result)
    """
    return get_predictor().predict_next_6h(recent_data, return_raw)


def model_info():
    """Health check endpoint data"""
    return get_predictor().get_model_info()


# ============== Example usage ==============
if __name__ == "__main__":
    print("Testing QLSTM Prediction API...")

    # Load predictor
    predictor = QLSTMPredictor()
    print(f"\nModel info: {predictor.get_model_info()}")

    # Load test data
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'data.npz')
    data = np.load(data_path, allow_pickle=True)
    X_test = data['X'][-10:]  # Last 10 samples

    # Test prediction
    print("\nTest prediction with sample data:")
    result = predictor.predict_next_6h(X_test[0])

    print(f"  Input: 6-hour sliding window of 12 features")
    print(f"  Predictions for next 6 hours:")
    for h, p in zip(result['hours'], result['predictions']):
        print(f"    Hour +{h}: {p:.3f} {result['unit']}")

    # Test raw output
    result_raw = predictor.predict_next_6h(X_test[0], return_raw=True)
    print(f"\n  Raw (normalized) predictions: {[f'{p:.4f}' for p in result_raw['predictions']]}")

    print("\nAPI ready for Flask integration!")
