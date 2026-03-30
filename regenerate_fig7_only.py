"""
Regenerate Figure 7 (ablation) - Line graph only (no bar charts)
"""
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib

# Paths
FIGS_PATH = 'figs'
MODELS_PATH = 'models'

print("=" * 60)
print("Regenerating Figure 7: Ablation Study (Line Graph Only)")
print("=" * 60)

try:
    ablation_path = os.path.join(MODELS_PATH, 'ablation_results.pkl')
    print(f"\nLoading ablation results from: {ablation_path}")
    ablation_data = joblib.load(ablation_path)
    
    results = ablation_data['results']
    history_1phase = ablation_data['history_1phase']
    history_2phase = ablation_data['history_2phase']
    
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.size'] = 11

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # ===== Training Convergence (Line Graph) =====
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
    fig.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    print(f"\n✓ Successfully saved: {fig_path}")
    print("\nThe figure now contains:")
    print("  - Training convergence line graph (One-Phase vs Two-Phase)")
    print("  - NO bar charts (removed)")
    
except FileNotFoundError:
    print(f"\n✗ Error: Could not find '{ablation_path}'")
    print("\nPlease run the ablation study first:")
    print("  python src/4_ablation_study.py")
except Exception as e:
    print(f"\n✗ Error: {e}")
    print("\nMake sure the ablation study has been run successfully.")

print("\n" + "=" * 60)
