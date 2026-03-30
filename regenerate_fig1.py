import matplotlib.pyplot as plt
import os

FIGS_PATH = 'figs'

# Generate Figure 1
print('Generating Figure 1: System architecture diagram...')
fig1, ax1 = plt.subplots(figsize=(14, 7))

# Architecture diagram as text blocks (removed leading spaces for proper centering)
arch_text = """┌─────────────────────────────────────────────────────────────────────────────┐
│                        QLSTM ARCHITECTURE                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   Input (6×12)    LSTM(50)     Dense(4,tanh)     VQC(4q,16p)    Dense(1)   │
│   ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────────┐   ┌─────┐   │
│   │ Sliding │ →  │ Temporal│ →  │  Pre-   │ →  │  4-Layer    │ → │ Out │   │
│   │ Window  │    │ Pattern │    │ Quantum │    │  Quantum    │   │     │   │
│   │ 6 steps │    │ Extract │    │ Encoder │    │  Circuit    │   │ CO  │   │
│   └─────────┘    └─────────┘    └────┬────┘    └──────┬──────┘   └──┬──┘   │
│                                      │                │             │       │
│                                      └────────────────┼─────────────┘       │
│                                       Skip Connection │                     │
│                                      (Classical feat + Quantum out = 8-dim) │
└─────────────────────────────────────────────────────────────────────────────┘"""

ax1.text(0.5, 0.5, arch_text, transform=ax1.transAxes,
         fontsize=9.5, verticalalignment='center', horizontalalignment='center',
         fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='#f8f9fa', edgecolor='#2c3e50', linewidth=2.5, pad=1.5))
ax1.axis('off')
ax1.set_title('Figure 1: QLSTM Hybrid Classical-Quantum Architecture',
              fontsize=14, fontweight='bold', pad=25)

fig1.tight_layout()
fig1.savefig(os.path.join(FIGS_PATH, 'fig1_architecture.png'), dpi=300, bbox_inches='tight',
             facecolor='white')
plt.close(fig1)
print('✓ Saved: fig1_architecture.png')
