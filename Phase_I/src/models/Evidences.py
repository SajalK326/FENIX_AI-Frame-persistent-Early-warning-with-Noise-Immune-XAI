import sys
from pathlib import Path

PROJECT_ROOT = Path("..").resolve() if (Path("..") / "Phase_I").exists() else Path(".").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from Phase_I.src.models import get_model

RESULTS_DIR = Path("Phase_I/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def extract_tensor_shapes(model: nn.Module, model_name: str, input_shape=(1, 3, 224, 224)):
    """Run forward hooks on top-level modules to trace intermediate tensor shapes."""
    hook_records = []

    def make_hook(name):
        def hook(m, inp, outp):
            if isinstance(outp, torch.Tensor):
                shape_str = str(list(outp.shape))
                num_params = sum(p.numel() for p in m.parameters(recurse=False))
                trainable = any(p.requires_grad for p in m.parameters(recurse=False))
                hook_records.append({
                    "name": name,
                    "type": m.__class__.__name__,
                    "output_shape": shape_str,
                    "local_params": num_params,
                    "trainable": trainable
                })
        return hook

    hooks = []
    # Register hooks on named submodules
    for name, module in model.named_modules():
        # Hook on significant layers
        if len(list(module.children())) == 0 or name in ['conv1', 'bn1', 'relu', 'maxpool', 'layer1', 'layer2', 'layer3', 'layer4', 'fc', 'features', 'classifier']:
            hooks.append(module.register_forward_hook(make_hook(name)))

    x = torch.zeros(input_shape)
    model.eval()
    with torch.no_grad():
        out = model(x)

    for h in hooks:
        h.remove()

    # Generate Markdown Table
    tr, fr, tot = model.get_parameter_counts()
    md_lines = [
        f"# Tensor Shape Tracing: `{model_name}`\n",
        f"**Input Dimension:** `{list(input_shape)}`  ",
        f"**Output Dimension:** `{list(out.shape)}`  ",
        f"**Trainable Parameters:** `{tr:,}`  ",
        f"**Frozen Parameters:** `{fr:,}`  ",
        f"**Total Parameters:** `{tot:,}`  \n",
        "## Intermediate Layer Executions (Forward Pass)\n",
        "| Layer / Block Name | Module Type | Output Tensor Shape | Local Parameters | Trainable? |",
        "| :--- | :--- | :--- | :---: | :---: |"
    ]

    for rec in hook_records:
        t_str = "Trainable" if rec["trainable"] else "Frozen"
        md_lines.append(f"| `{rec['name']}` | `{rec['type']}` | `{rec['output_shape']}` | {rec['local_params']:,} | {t_str} |")

    out_file = RESULTS_DIR / f"tensor_shapes_{model_name}.md"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Generated {out_file}")


def generate_architecture_diagram():
    """Generates visual architecture diagram for PYROS_Adapted_ResNet18."""
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8)
    ax.axis('off')

    # Draw Title
    ax.text(7.5, 7.5, "PYROS Adapted ResNet-18 Architecture (Domain Transfer Learning)",
            fontsize=15, fontweight='bold', ha='center', va='center')
    ax.text(7.5, 7.1, "Multi-Label Classification [Smoke, Fire] with Frozen Early Feature Extractors & Custom Head",
            fontsize=10, ha='center', va='center', color='gray')

    # Blocks definition: (name, x, y, width, height, color, text_top, text_sub, border_color)
    blocks = [
        ("Input", 0.5, 3.5, 1.4, 2.0, "#E8F8F5", "Input Frame\n(3, 224, 224)", "RGB ImageNet Norm", "#1ABC9C"),
        ("Stem", 2.3, 3.5, 1.7, 2.0, "#EAEDED", "Stem\n(conv1, bn1)\n7x7 Conv, s=2", "Output: (64, 112, 112)\n[FROZEN: 9.5K p]", "#95A5A6"),
        ("Layer1", 4.4, 3.5, 1.8, 2.0, "#EAEDED", "ResNet Layer 1\n(2 BasicBlocks)", "Output: (64, 56, 56)\n[FROZEN: 148K p]", "#95A5A6"),
        ("Layer2", 6.6, 3.5, 1.8, 2.0, "#EAEDED", "ResNet Layer 2\n(2 BasicBlocks)", "Output: (128, 28, 28)\n[FROZEN: 526K p]", "#95A5A6"),
        ("Layer3", 8.8, 3.5, 1.8, 2.0, "#EAEDED", "ResNet Layer 3\n(2 BasicBlocks)", "Output: (256, 14, 14)\n[FROZEN: 2.10M p]", "#95A5A6"),
        ("Layer4", 11.0, 3.5, 1.8, 2.0, "#FDEDEC", "ResNet Layer 4\n(2 BasicBlocks)", "Output: (512, 7, 7)\n[FINE-TUNED: 8.39M p]", "#E74C3C"),
        ("Head", 13.2, 3.5, 1.5, 2.0, "#FEF9E7", "Custom Head\nGAP -> FC(128)\nReLU, Drop(0.3)\nFC(2)", "Output: (2,)\n[FINE-TUNED: 66K p]", "#F39C12")
    ]

    for b in blocks:
        rect = patches.FancyBboxPatch(
            (b[1], b[2]), b[3], b[4],
            boxstyle="round,pad=0.1",
            edgecolor=b[8],
            facecolor=b[5],
            linewidth=2
        )
        ax.add_patch(rect)
        ax.text(b[1] + b[3]/2, b[2] + b[4]*0.65, b[6], ha='center', va='center', fontsize=9, fontweight='bold')
        ax.text(b[1] + b[3]/2, b[2] + b[4]*0.25, b[7], ha='center', va='center', fontsize=7.5, color='#333333')

    # Draw arrows between blocks
    for i in range(len(blocks) - 1):
        x_start = blocks[i][1] + blocks[i][3] + 0.05
        x_end = blocks[i+1][1] - 0.05
        y_pos = 4.5
        ax.annotate("", xy=(x_end, y_pos), xytext=(x_start, y_pos),
                    arrowprops=dict(arrowstyle="->", lw=2, color="#2C3E50"))

    # Legend & Annotations below
    legend_y = 1.6
    # Frozen box
    rect_fr = patches.Rectangle((2.3, legend_y), 0.4, 0.4, facecolor="#EAEDED", edgecolor="#95A5A6", linewidth=1.5)
    ax.add_patch(rect_fr)
    ax.text(2.9, legend_y + 0.2, "Frozen Parameters (conv1..layer3): 2,782,784 params | BatchNorm in permanent eval mode",
            fontsize=9, va='center')

    # Trainable box
    rect_tr = patches.Rectangle((2.3, legend_y - 0.7), 0.4, 0.4, facecolor="#FDEDEC", edgecolor="#E74C3C", linewidth=1.5)
    ax.add_patch(rect_tr)
    ax.text(2.9, legend_y - 0.5, "Trainable Parameters (layer4 + custom head): 8,459,650 params | AdamW LR=0.0005, Cosine Decay",
            fontsize=9, va='center')

    out_diag = RESULTS_DIR / "architecture_PYROS_Adapted_ResNet18.png"
    plt.tight_layout()
    plt.savefig(out_diag, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Generated {out_diag}")


def generate_model_justifications_md():
    """Generate Phase_I/results/model_justifications.md."""
    content = """# PYROS Model Architectures & Design Justifications

**Project:** PYROS (Predictive YOLO Risk and Outbreak Surveillance Engine)  
**Deliverable:** Phase I — Wildfire & Smoke Classification Benchmark  
**Student:** Sajal Kapoor (SAP ID: 590011842)  
**Target Output:** Multi-Label Binary Indicators $[\\text{smoke}, \\text{fire}] \\in \\{0, 1\\}^2$  

---

## 1. Architectural Triad & Ablation Framework

In accordance with strict Deep Learning evaluation standards, PYROS implements a three-arm comparative study:

| Model Identifier | Architecture Family | Weight Initialization | Total Parameters | Trainable Parameters | Frozen Parameters | Computational Footprint (RTX 3050 Laptop) |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`Reference_ResNet18_Baseline`** | ResNet-18 (He et al., 2016) | ImageNet-1K (`IMAGENET1K_V1`) | 11,177,538 | 11,177,538 (100.0%) | 0 (0.0%) | Full gradient propagation through all 18 layers |
| **`PYROS_Adapted_ResNet18`** | ResNet-18 + Custom Head | ImageNet-1K (`IMAGENET1K_V1`) | 11,242,434 | 8,459,650 (75.2%) | 2,782,784 (24.8%) | Early layers cached; memory & compute efficient |
| **`Scratch_CNN`** | 4-Stage Conv-BN-ReLU | Random He/Kaiming Normal | 405,474 | 405,474 (100.0%) | 0 (0.0%) | Lightweight control baseline (~28x fewer parameters) |

---

## 2. Model 1: `Reference_ResNet18_Baseline`
* **Purpose:** Establishes the standard unconstrained fine-tuning reference benchmark.
* **Mechanism:** All 18 residual layers are initialized with ImageNet-1K weights (`torchvision.models.ResNet18_Weights.IMAGENET1K_V1`). The final 1000-way linear layer is replaced with a single linear projection $\\mathbb{R}^{512} \\to \\mathbb{R}^2$.
* **Ablation Role:** Determines whether updating all low-level convolutional filters yields higher accuracy or results in catastrophic forgetting / overfitting on small wildfire patches.

---

## 3. Model 2: `PYROS_Adapted_ResNet18` (Primary Innovation)
* **Purpose:** Production-grade domain adaptation engineered specifically for wildfire surveillance on resource-constrained edge/laptop hardware (NVIDIA RTX 3050 Laptop GPU, 6 GB VRAM).
* **Layer Freezing Rationale:**
  * **Low-Level Filter Reusability:** Layers `conv1`, `bn1`, `layer1`, `layer2`, and `layer3` (2,782,784 parameters) capture generic spatial features (Gabor-like edge detectors, chromatic textures, diagonal boundaries, and surface corners). These primitives are invariant across ImageNet natural images and aerial wildfire scenes.
  * **Prevention of Catastrophic Forgetting:** Freezing early representations preserves robust discriminative features against low-altitude fog and mountain lookalikes.
  * **High-Level Domain Specialization:** `layer4` (8,393,728 parameters) contains large receptive-field filters capable of synthesizing complex contextual geometry (diffuse smoke plumes, expanding ash clouds, and localized flame thermal blooms).
* **Frozen BatchNorm Discipline (Critical Faculty Requirement):**
  * When training with small batch sizes (e.g., $B=32$ on laptop GPUs), conventional BatchNorm running mean and variance estimates fluctuate erratically.
  * `PYROS_Adapted_ResNet18` explicitly overrides `.train()` to force frozen BatchNorm modules (`conv1`, `bn1`, `layer1..3`) to remain in permanent evaluation mode (`module.eval()`). Running statistics $\\mu$ and $\\sigma^2$ are frozen to their ImageNet population values, preventing statistical drift and feature corruption.
* **Custom Classification Head:**
  $$\\text{Features} \\in \\mathbb{R}^{512} \\xrightarrow{\\text{Linear}} \\mathbb{R}^{128} \\xrightarrow{\\text{ReLU}} \\xrightarrow{\\text{Dropout}(p=0.3)} \\xrightarrow{\\text{Linear}} \\mathbb{R}^2$$
  * Dropout ($p=0.3$) injects regularizing noise to prevent co-adaptation.
  * Intermediate dimension ($128$) smooths feature manifold projection before the two sigmoid logit outputs.

---

## 4. Model 3: `Scratch_CNN` (Architectural Control)
* **Purpose:** Rigorous empirical control to isolate and quantify the exact value contributed by ImageNet pretraining versus random initialization.
* **Architecture:**
  * **Stage 1:** $\\text{Conv}(3 \\to 32, 3 \\times 3, p=1) \\to \\text{BN} \\to \\text{ReLU} \\to \\text{MaxPool}(2, 2) \\implies (32, 112, 112)$
  * **Stage 2:** $\\text{Conv}(32 \\to 64, 3 \\times 3, p=1) \\to \\text{BN} \\to \\text{ReLU} \\to \\text{MaxPool}(2, 2) \\implies (64, 56, 56)$
  * **Stage 3:** $\\text{Conv}(64 \\to 128, 3 \\times 3, p=1) \\to \\text{BN} \\to \\text{ReLU} \\to \\text{MaxPool}(2, 2) \\implies (128, 28, 28)$
  * **Stage 4:** $\\text{Conv}(128 \\to 256, 3 \\times 3, p=1) \\to \\text{BN} \\to \\text{ReLU} \\to \\text{AdaptiveAvgPool}(1, 1) \\implies (256, 1, 1)$
  * **Classifier:** $\\text{Dropout}(p=0.3) \\to \\text{Linear}(256 \\to 64) \\to \\text{ReLU} \\to \\text{Linear}(64 \\to 2)$
* **Initialization:** Kaiming (He) normal initialization (`mode='fan_out', nonlinearity='relu'`) to ensure stable initial gradient propagation without vanishing/exploding activations.
"""
    out_path = RESULTS_DIR / "model_justifications.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content.strip() + "\n")
    print(f"Generated {out_path}")


if __name__ == '__main__':
    for name in ['Reference_ResNet18_Baseline', 'PYROS_Adapted_ResNet18', 'Scratch_CNN']:
        m = get_model(name, num_classes=2, pretrained=False)
        extract_tensor_shapes(m, name)

    generate_architecture_diagram()
    generate_model_justifications_md()

