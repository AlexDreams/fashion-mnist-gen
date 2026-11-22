"""Draw the architecture diagram of the report: rapport/figures/schema_architecture.png."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INPUT = "#e8eef8"
MODEL = "#2a78d6"
SHARED = "#f1f0ec"
OUTPUT = "#ffffff"
TEXT = "#0b0b0b"


def box(ax, x, y, w, h, text, face, color=TEXT, bold=False, size=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=face, edgecolor="#8a8a85", linewidth=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=color, fontweight="bold" if bold else "normal")


def arrow(ax, x0, x1, y, label=None):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>", color="#555", linewidth=1))
    if label:
        ax.text((x0 + x1) / 2, y + 0.13, label, ha="center", va="bottom", fontsize=7, color="#444")


def main() -> None:
    fig, ax = plt.subplots(figsize=(11, 4.1))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    rows = [
        ("0 · VAE", "classe + z ~ N(0, I)\n(16 nombres)", "Décodeur MLP", None, "1 passe"),
        ("1 · GAN", "classe + bruit\n(64 nombres)", "Générateur DCGAN\n(+ discriminateur à l'entraînement)", None, "1 passe"),
        ("2 · DDPM", "classe + bruit\n28 × 28", "U-Net prédit le bruit à chaque pas\nguidance sans classifieur", None, "1 000, 50 ou\n10 pas"),
        ("3 · Latente", "classe + bruit\n(16 nombres)", "MLP résiduel débruite\nle code (même boucle)", "Décodeur du\nVAE (figé)", "10 à 1 000 pas\n+ 1 décodage"),
    ]
    for index, (name, source, model, decoder, cost) in enumerate(rows):
        y = 3.65 - index * 1.0
        ax.text(0.05, y + 0.32, name, ha="left", va="center", fontsize=9.5, fontweight="bold")
        box(ax, 1.25, y, 1.75, 0.64, source, INPUT)
        arrow(ax, 3.0, 3.35, y + 0.32)
        width = 2.6 if decoder else 4.05
        box(ax, 3.35, y, width, 0.64, model, MODEL, color="white", bold=True)
        if decoder:
            arrow(ax, 5.95, 6.25, y + 0.32)
            box(ax, 6.25, y, 1.15, 0.64, decoder, MODEL, color="white", bold=True, size=8)
        arrow(ax, 7.4, 7.75, y + 0.32)
        box(ax, 7.75, y, 1.05, 0.64, "image\n28 × 28", OUTPUT)
        ax.text(8.95, y + 0.32, cost, ha="left", va="center", fontsize=7.5, color="#444")

    box(ax, 1.25, -0.05, 9.6, 0.5,
        "Même protocole pour les 4 niveaux : images de test jamais vues · classifieur figé\n"
        "(précision, Fashion-KID, couverture) · KID Inception · diversité · test humain",
        SHARED, size=8)
    ax.set_ylim(-0.1, 4.6)
    out = Path(__file__).parent / "figures" / "schema_architecture.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
