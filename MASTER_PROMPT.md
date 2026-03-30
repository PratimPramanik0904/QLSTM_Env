# MASTER PROMPT: QML Research Paper Generator

This document contains the universal prompt skeleton for creating any Quantum Machine Learning research paper from scratch.

---

# PART 1: UNIVERSAL PROMPT SKELETON

Use these 9 prompts in order to build any QML research project.

---

## PROMPT 1: Project Initialization
```
Create a hybrid quantum-classical machine learning project for [TASK].

Dataset: [DATASET NAME/SOURCE]
Target variable: [WHAT TO PREDICT]
Input features: [LIST FEATURES]

Use PennyLane for quantum simulation and TensorFlow/PyTorch for classical components.
Set up folder structure: data/, models/, figs/, src/, paper/
```

---

## PROMPT 2: Model Architecture
```
Design the hybrid quantum-classical model architecture:

Classical component: [LAYER TYPES AND SIZES]
Quantum component: [N] qubits, [M] layers, [ENTANGLEMENT STRATEGY]
Connection method: [SKIP CONNECTION / DIRECT / OTHER]

Include:
- Data encoding strategy for quantum circuit
- Measurement strategy (Pauli-Z, etc.)
- Output layer design
```

---

## PROMPT 3: Training Strategy
```
Implement training methodology:

Training approach: [END-TO-END / TWO-PHASE / LAYERWISE / OTHER]
Optimizer: [ADAM / SGD / OTHER]
Learning rate schedule: [CONSTANT / COSINE / STEP DECAY]
Regularization: [DROPOUT / L2 / NONE]

Include callbacks: early stopping, learning rate reduction, checkpointing.
```

---

## PROMPT 4: Baseline Comparison
```
Create evaluation comparing our model against:

Baseline 1: [CLASSICAL ML MODEL]
Baseline 2: [CLASSICAL DL MODEL]
Baseline 3: [OTHER RELEVANT BASELINE] (optional)

Metrics: [LIST METRICS RELEVANT TO TASK]
- Regression: MAE, RMSE, R², MAPE
- Classification: Accuracy, F1, AUC-ROC, Precision, Recall

Split: [TRAIN/VAL/TEST PERCENTAGES]
```

---

## PROMPT 5: Figure Generation
```
Generate publication-ready figures:

1. Architecture diagram (system overview)
2. Quantum circuit visualization
3. Training convergence curves
4. Prediction vs actual comparison
5. Model comparison bar chart
6. Error/confusion analysis

Save as PNG in figs/ folder with LaTeX tables.
```

---

## PROMPT 6: Paper Title
```
Based on my project, suggest IEEE paper titles that highlight:
- The novel contribution
- The methodology used
- The application domain

What makes this work publishable and new?
```

---

## PROMPT 7: Ablation Study
```
Create ablation study to validate the main contribution:

Compare: [PROPOSED METHOD] vs [BASELINE METHOD]

This proves that [SPECIFIC COMPONENT/TECHNIQUE] improves performance.
Generate comparison figure and LaTeX table.
```

---

## PROMPT 8: IEEE Paper
```
Write complete IEEE format LaTeX paper using all project materials.

Include:
- Abstract, Introduction, Related Work
- Methodology (architecture, training, equations)
- Experiments (dataset, baselines, setup)
- Results (tables, figures, analysis)
- Ablation study
- Conclusion
- References

Use all generated figures and tables.
```

---

## PROMPT 9: Master Prompt (Optional)
```
Create a master prompt file documenting the entire workflow so this
project can be recreated from scratch on another device.
```

---

# PART 2: PLACEHOLDER REFERENCE TABLE

| Placeholder | Example Values |
|-------------|----------------|
| `[TASK]` | time-series forecasting, image classification, regression, anomaly detection, NLP |
| `[DATASET]` | UCI repository, Kaggle dataset, custom CSV, MNIST, CIFAR |
| `[WHAT TO PREDICT]` | CO concentration, stock price, tumor class, sentiment |
| `[N] qubits` | 2, 4, 6, 8 (keep ≤8 for simulation) |
| `[M] layers` | 2, 3, 4, 6 (shallow for NISQ compatibility) |
| `[CLASSICAL COMPONENT]` | LSTM, CNN, MLP, GRU, Transformer, ResNet |
| `[ENTANGLEMENT STRATEGY]` | CNOT chain, CZ ladder, ring topology, full entanglement |
| `[CONNECTION METHOD]` | skip connection, residual, direct feed, attention |
| `[TRAINING APPROACH]` | two-phase, end-to-end, transfer learning, layerwise |
| `[BASELINES]` | Random Forest, SVM, XGBoost, vanilla NN, classical LSTM/CNN |
| `[METRICS]` | MAE, RMSE, R², Accuracy, F1, AUC-ROC, Precision, Recall |

---

# PART 3: QUICK START (3-PROMPT VERSION)

For faster execution, use these 3 comprehensive prompts:

## PROMPT A: Build Everything
```
Build a complete hybrid quantum-classical [MODEL TYPE] for [TASK].

Dataset: [DATASET SOURCE]
Architecture: [CLASSICAL LAYERS] → [N]-qubit VQC with [FEATURES] → Output
Training: [TRAINING METHODOLOGY]
Baselines: [BASELINE 1], [BASELINE 2]

Create data preprocessing, model training, and evaluation scripts.
```

## PROMPT B: Figures & Ablation
```
Generate all publication figures:
- Architecture diagram
- Quantum circuit visualization
- Training curves
- Results comparison
- Error analysis

Run ablation study comparing [MAIN CONTRIBUTION] vs [NAIVE APPROACH].
Save everything to figs/ folder with LaTeX tables.
```

## PROMPT C: Write Paper
```
Write complete IEEE format LaTeX paper using all project materials,
figures, and results. Include proper citations and mathematical notation.
```

---

# PART 4: EXAMPLE - AIR QUALITY QLSTM PROJECT

Below is a filled-in example showing how the skeleton was used:

## Project Specifics

| Parameter | Value |
|-----------|-------|
| Task | Time-series forecasting (CO concentration prediction) |
| Dataset | UCI Air Quality Dataset |
| Classical | LSTM(50 units) → Dense(4, tanh) |
| Quantum | 4 qubits, 4 layers, 16 parameters |
| Entanglement | CNOT chain + CZ gates |
| Connection | Skip connection (classical + quantum concatenated) |
| Training | Two-phase (classical first, then quantum) |
| Baselines | Random Forest, Classical LSTM |
| Metrics | MAE, RMSE, R², Accuracy |

## Filled Prompts Used

**Prompt 1:**
```
Create a hybrid quantum-classical machine learning project for time-series forecasting.

Dataset: UCI Air Quality Dataset (https://archive.ics.uci.edu/static/public/360/air+quality.zip)
Target variable: CO(GT) - Carbon Monoxide concentration
Input features: 12 features (CO, PT08.S1-S5, C6H6, NOx, NO2, T, RH, AH)

Use PennyLane for quantum simulation and TensorFlow for classical components.
Set up folder structure: data/, models/, figs/, src/, paper/
```

**Prompt 2:**
```
Design the hybrid quantum-classical model architecture:

Classical component: LSTM(50 units) → Dense(4 units, tanh activation)
Quantum component: 4 qubits, 4 layers, CNOT chain + CZ entanglement
Connection method: Skip connection (concatenate classical 4-dim + quantum 4-dim)

Include:
- Data encoding: RY gates with scaled classical features
- Data re-uploading in layers 1, 2, 3
- Measurement: Pauli-Z expectation on all 4 qubits
- Output: Dense(1) linear regression
```

**Prompt 3:**
```
Implement training methodology:

Training approach: Two-phase training
  - Phase 1: Train classical LSTM (25 epochs), quantum frozen
  - Phase 2: Freeze LSTM, train quantum (40 epochs)
Optimizer: Adam (Phase 1), custom gradient descent (Phase 2)
Learning rate: 0.001 (Phase 1), 0.03 cosine decay (Phase 2)

Include: early stopping, learning rate reduction, model checkpointing.
Use adjoint differentiation for quantum gradients.
```

**Prompt 4:**
```
Create evaluation comparing our model against:

Baseline 1: Random Forest (100 estimators)
Baseline 2: Classical LSTM (same architecture, no quantum)

Metrics: MAE, RMSE, R², Accuracy (within 5% tolerance)
Split: 80% train, 10% validation, 10% test
```

**Prompt 5:**
```
Generate publication-ready figures:

1. fig1_architecture.png - QLSTM system overview with skip connections
2. fig2_circuit.png - 4-layer VQC with data re-uploading
3. fig3_training.png - Two-phase training convergence
4. fig4_forecast.png - 24-hour CO prediction vs actual
5. fig5_comparison.png - R² bar chart (RF vs LSTM vs QLSTM)
6. fig6_errors.png - Error distribution histograms

Save as PNG in figs/ folder with LaTeX tables.
```

**Prompt 6:**
```
Based on my project, suggest IEEE paper titles that highlight the novel contribution.
```
→ Selected: "Two-Phase Training of Variational Quantum Circuit Enhanced LSTM for Air Pollution Prediction"

**Prompt 7:**
```
Create ablation study to validate the main contribution:

Compare: Two-Phase Training vs One-Phase (End-to-End) Training

This proves that two-phase training avoids barren plateaus and improves quantum gradient flow.
Generate fig7_ablation.png and table_ablation.tex.
```

**Prompt 8:**
```
Write complete IEEE format LaTeX paper using all project materials.
Include all 7 figures and 2 tables. Save to paper/main.tex.
```

---

# PART 5: EXPECTED PROJECT STRUCTURE

```
PROJECT_NAME/
├── data/
│   └── data.npz                 # Preprocessed dataset
├── models/
│   ├── model_weights.h5         # Trained model
│   └── ablation_results.pkl     # Ablation study data
├── figs/
│   ├── fig1_architecture.png
│   ├── fig2_circuit.png
│   ├── fig3_training.png
│   ├── fig4_forecast.png        # or fig4_results.png
│   ├── fig5_comparison.png
│   ├── fig6_errors.png          # or fig6_confusion.png
│   ├── fig7_ablation.png
│   ├── table_results.tex
│   └── table_ablation.tex
├── src/
│   ├── 1_data_prep.py
│   ├── 2_model.py               # Main QML model
│   ├── 3_evaluate.py
│   └── 4_ablation_study.py
├── paper/
│   └── main.tex                 # IEEE format paper
└── MASTER_PROMPT.md             # This file
```

---

# PART 6: DEPENDENCIES

```
# Core
tensorflow>=2.10
torch>=2.0  # alternative to tensorflow
pennylane>=0.30
pennylane-lightning

# Data & ML
scikit-learn
pandas
numpy

# Visualization
matplotlib
seaborn

# LaTeX (for paper compilation)
# Install MiKTeX (Windows) or TeX Live (Linux/Mac)
```

---

# PART 7: COMMON QML PAPER CONTRIBUTIONS

When writing your paper, highlight one or more of these novel aspects:

| Contribution Type | Example Claim |
|-------------------|---------------|
| Training methodology | "Two-phase training mitigates barren plateaus" |
| Architecture design | "Skip connections enable gradient flow through quantum layers" |
| Data encoding | "Data re-uploading increases model expressivity" |
| Application domain | "First application of VQC to [specific task]" |
| Efficiency | "Achieves comparable accuracy with fewer parameters" |
| NISQ compatibility | "Shallow circuit depth suitable for near-term devices" |
| Hybrid design | "Classical preprocessing enables effective quantum encoding" |

---

# PART 8: CHECKLIST BEFORE SUBMISSION

- [ ] All 7 figures generated and high resolution
- [ ] Results table with 3+ baselines
- [ ] Ablation study validates main contribution
- [ ] LaTeX compiles without errors
- [ ] References are complete (10-15 citations)
- [ ] Abstract within word limit (~150 words for IEEE)
- [ ] Author information filled in
- [ ] Figures referenced correctly in text

---

**Total prompts needed:** 8-9 (or 3 using quick start version)

**Estimated time:** 2-4 hours for complete project
