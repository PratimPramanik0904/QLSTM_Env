"""
Regenerate Figure 5 (comparison) and Figure 7 (ablation) with updated formats
"""
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib

# Paths
FIGS_PATH = 'figs'
MODELS_PATH = 'models'

print("=" * 60)
print("Regenerating Figures 5 and 7")
print("=" * 60)

# ============== Figure 5: R² Line Plot ==============
print("\n[1/2] Regenerating Figure 5: R² comparison...")

# Load results (assuming they exist from previous runs)
try:
    results_path = os.path.join(MODELS_PATH, 'eval_results.pkl')
    results = joblib.load(results_path)
    
    fig5, ax5 = plt.subplots(figsize=(8, 5))

    models = ['RandomForest', 'LSTM', 'QLSTM']
    r2_scores = [results[m]['R2'] for m in models]
    colors = ['#3498db', '#2ecc71', '#8e44ad']
    markers = ['o', 's', 'D']
    
    # Plot as line plot with markers
    x_pos = np.arange(len(models))
    for i, (model, r2, color, marker) in enumerate(zip(models, r2_scores, colors, markers)):
        ax5.plot(x_pos[i], r2, marker=marker, markersize=14, color=color, 
                linestyle='', markeredgewidth=2, markeredgecolor='black', label=model)
        ax5.text(x_pos[i], r2 + 0.001, f'{r2:.4f}', ha='center', va='bottom', 
                fontsize=11, fontweight='bold')
    
    # Connect with line
    ax5.plot(x_pos, r2_scores, linestyle='--', color='gray', alpha=0.5, linewidth=1.5, zorder=0)

    ax5.set_ylabel('R² Score (Coefficient of Determination)', fontsize=12)
    ax5.set_xlabel('Model', fontsize=12)
    ax5.set_title('Figure 5: Model Performance Comparison (Higher is Better)', fontsize=13, fontweight='bold')
    ax5.set_ylim(0.75, 0.82)  # Focus on the relevant range
    ax5.set_xticks(x_pos)
    ax5.set_xticklabels(models)
    ax5.legend(loc='lower right', fontsize=10)
    ax5.grid(True, alpha=0.3, axis='y')

    fig5.tight_layout()
    fig5.savefig(os.path.join(FIGS_PATH, 'fig5_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close(fig5)
    print(f"  ✓ Saved: fig5_comparison.png")
except Exception as e:
    print(f"  ✗ Could not regenerate Figure 5: {e}")
    print(f"    Run 'python src/3_eval.py' first to generate the results.")

# ============== Figure 7: Ablation Study (Line Graph Only) ==============
print("\n[2/2] Regenerating Figure 7: Ablation study...")

try:
    ablation_path = os.path.join(MODELS_PATH, 'ablation_results.pkl')
    ablation_data = joblib.load(ablation_path)
    
    results = ablation_data['results']
    history_1phase = ablation_data['history_1phase']
    history_2phase = ablation_data['history_2phase']
    
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.size'] = 11

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # ===== Training Convergence =====
    # One-phase validation loss
    val_loss_1phase = history_1phase['val_loss']
    epochs_1phase = np.arange(1, len(val_loss_1phase) + 1)
    ax1.plot(epochs_1phase, val_loss_1phase, 'r-', label='One-Phase (E2E)',
             linewidth=2.5, marker='o', markersize=4)

    # Two-phase: combine phase1 and phase2
    phase1_val = history_2phase['phase1_val_loss']
    phase2_val = history_2phase['phase2_val_loss']
    total_epochs_2phase = len(phase1_val) + len(phase2_val)
    epochs_phase1 = np.arange(1, len(phase1_val) + 1)
    epochs_phase2 = np.arange(len(phase1_val) + 1, total_epochs_2phase + 1)

    ax1.plot(epochs_phase1, phase1_val, 'b-', label='Two-Phase: Classical',
             linewidth=2.5, marker='s', markersize=4)
    ax1.plot(epochs_phase2, phase2_val, 'g-', label='Two-Phase: Quantum',
             linewidth=2.5, marker='^', markersize=4)

    # Phase boundary
    ax1.axvline(x=len(phase1_val), color='gray', linestyle='--', alpha=0.7,
                linewidth=2, label='Phase boundary')

    ax1.set_xlabel('Epoch', fontsize=13)
    ax1.set_ylabel('Validation Loss (MSE)', fontsize=13)
    ax1.set_title('Figure 7: Ablation Study - One-Phase vs Two-Phase Training',
                  fontsize=14, fontweight='bold', pad=15)
    ax1.legend(loc='upper right', fontsize=11, framealpha=0.95)
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')

    fig.tight_layout()
    fig_path = os.path.join(FIGS_PATH, 'fig7_ablation.png')
    fig.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"  ✓ Saved: fig7_ablation.png")
except Exception as e:
    print(f"  ✗ Could not regenerate Figure 7: {e}")
    print(f"    Run 'python src/4_ablation_study.py' first to generate the results.")

print("\n" + "=" * 60)
print("Done! Check the 'figs/' folder for updated figures.")
print("=" * 60)
