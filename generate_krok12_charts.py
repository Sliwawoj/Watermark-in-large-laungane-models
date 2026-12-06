"""
Krok 12: Generuje 3 wykresy porównawcze (w stylistyce dark-mode #262626 zgodnej z prezentacją)
zestawiające autorską metodę MGSW z metodą bazową Kirchenbauera na pełnym zbiorze N = 100 pytań:
1. charts/chart_krok12_pareto.png — Krzywa Pareto: Wykrywalność (z-score / TPR) vs Jakość (Perplexity PPL),
2. charts/chart_krok12_ppl_categories.png — Porównanie Perplexity w 4 kategoriach entropii (Baza vs KGW vs MGSW),
3. charts/chart_krok12_mgsw_zones.png — Diagnostyka 3 stref decyzyjnych MGSW w zależności od entropii zadania.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"]
plt.rcParams["axes.edgecolor"] = "#404040"
plt.rcParams["axes.linewidth"] = 0.8

BG_CARD = "#262626"
TEXT_WHITE = "#FFFFFF"
TEXT_BODY = "#D4D4D4"
GRID_COLOR = "#333333"

BLUE = "#3B82F6"
CYAN = "#38BDF8"
GREEN = "#10B981"
AMBER = "#F59E0B"
RED = "#EF4444"
PURPLE = "#A855F7"
GREY = "#737373"


def generate_krok12_charts():
    os.makedirs("charts", exist_ok=True)

    df_comb = pd.read_csv("results/eksperyment_krok12_porownanie_pelne.csv")
    df_mgsw = pd.read_csv("results/eksperyment_krok12_mgsw.csv")

    cats = ["very_low_entropy", "low_entropy", "medium_high_entropy", "high_entropy"]
    cat_labels = [
        "Very Low\n(Kod / MBPP)",
        "Low\n(Fakty / QA)",
        "Medium-High\n(ELI5 / Wyjaśnienia)",
        "High\n(Kreatywne)",
    ]

    # -------------------------------------------------------------------------
    # WYKRES 1: Krzywa Pareto (Perplexity PPL vs Średni z-score, N = 100)
    # -------------------------------------------------------------------------
    agg = df_comb.groupby("method").agg(
        ppl=("perplexity", "mean"),
        z=("z_score", "mean"),
        tpr=("is_watermarked", lambda s: np.mean(s) * 100.0),
    )

    kgw_order = ["Baseline_d0.0", "KGW_d1.5", "KGW_d2.5", "KGW_d4.0"]
    mgsw_order = ["Baseline_d0.0", "MGSW_gap1.6", "MGSW_gap2.2", "MGSW_gap2.6"]

    fig, ax = plt.subplots(figsize=(5.6, 3.65), dpi=300)
    fig.patch.set_facecolor(BG_CARD)
    ax.set_facecolor(BG_CARD)

    # Krzywa Kirchenbauera
    ax.plot(
        agg.loc[kgw_order, "ppl"],
        agg.loc[kgw_order, "z"],
        marker="o",
        linewidth=2.3,
        markersize=7,
        color=AMBER,
        linestyle="--",
        label="Kirchenbauer et al. (δ = 0, 1.5, 2.5, 4.0)",
        zorder=3,
    )

    # Krzywa MGSW (Autorska)
    ax.plot(
        agg.loc[mgsw_order, "ppl"],
        agg.loc[mgsw_order, "z"],
        marker="D",
        linewidth=2.6,
        markersize=7.5,
        color=GREEN,
        label="Autorski MGSW (gap ≤ 1.6, 2.2, 2.6)",
        zorder=4,
    )

    ax.axhline(4.0, color=RED, linestyle=":", linewidth=1.3, label="Próg detekcji z = 4.0 (p ≈ 3.17e-5)")

    # Etykiety punktów KGW
    kgw_short = {
        "Baseline_d0.0": ("Brak (δ=0)", (8, -8)),
        "KGW_d1.5": ("KGW δ=1.5", (9, -18)),
        "KGW_d2.5": ("KGW δ=2.5", (9, -15)),
        "KGW_d4.0": ("KGW δ=4.0", (-55, -24)),
    }
    for m, (lbl, offset) in kgw_short.items():
        px, py = agg.loc[m, "ppl"], agg.loc[m, "z"]
        ax.annotate(
            f"{lbl}\n(PPL={px:.2f}, z={py:.2f})",
            xy=(px, py),
            xytext=offset,
            textcoords="offset points",
            color="#FDE68A",
            fontsize=6.9,
            fontweight="bold",
        )

    # Etykiety punktów MGSW
    mgsw_short = {
        "MGSW_gap1.6": ("MGSW gap≤1.6", (-58, 6)),
        "MGSW_gap2.2": ("MGSW gap≤2.2", (-32, 16)),
        "MGSW_gap2.6": ("MGSW gap≤2.6", (-6, 12)),
    }
    for m, (lbl, offset) in mgsw_short.items():
        px, py = agg.loc[m, "ppl"], agg.loc[m, "z"]
        ax.annotate(
            f"{lbl}\n(PPL={px:.2f}, z={py:.2f})",
            xy=(px, py),
            xytext=offset,
            textcoords="offset points",
            color="#6EE7B7",
            fontsize=7.0,
            fontweight="bold",
        )

    ax.set_xlabel("Średnie Perplexity PPL (mniej = wyższa jakość tekstu)", color=TEXT_WHITE, fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Średni statystyczny z-score", color=TEXT_WHITE, fontsize=9.2, fontweight="bold")
    ax.set_title("Krok 12: Front Pareto — Jakość (PPL) vs Wykrywalność (N = 100)", color=TEXT_WHITE, fontsize=10.2, fontweight="bold", pad=12)
    ax.tick_params(colors=TEXT_BODY, labelsize=8.5)
    ax.set_ylim(-0.9, 11.4)
    ax.set_xlim(2.35, max(agg["ppl"]) + 0.45)
    ax.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=False, fontsize=7.6)
    for t in leg.get_texts():
        t.set_color(TEXT_BODY)

    plt.tight_layout()
    fig.savefig("charts/chart_krok12_pareto.png", dpi=300, facecolor=BG_CARD, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # WYKRES 2: Porównanie Perplexity w 4 kategoriach entropii (N = 100)
    # -------------------------------------------------------------------------
    piv_ppl = df_comb.pivot_table(index="category", columns="method", values="perplexity", aggfunc="mean").reindex(cats)

    fig, ax = plt.subplots(figsize=(5.6, 3.65), dpi=300)
    fig.patch.set_facecolor(BG_CARD)
    ax.set_facecolor(BG_CARD)

    methods_cmp = [
        ("Baseline_d0.0", GREY, "Brak znaku (δ=0)"),
        ("MGSW_gap2.2", GREEN, "Autorski MGSW (gap≤2.2)"),
        ("KGW_d2.5", BLUE, "Kirchenbauer (δ=2.5)"),
    ]

    x = np.arange(len(cats))
    w = 0.25
    for idx, (m_key, col, m_lbl) in enumerate(methods_cmp):
        vals = piv_ppl[m_key].values
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, color=col, label=m_lbl, zorder=3)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=TEXT_WHITE,
                fontsize=7.2,
                fontweight="bold",
            )

    ax.set_ylabel("Średnie Perplexity PPL (niższe = lepsze)", color=TEXT_WHITE, fontsize=9.2, fontweight="bold")
    ax.set_title("Krok 12: Ochrona jakości tekstu (PPL) wg kategorii (N = 100)", color=TEXT_WHITE, fontsize=10.2, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels, color=TEXT_WHITE, fontsize=8.2, fontweight="bold")
    ax.tick_params(axis="y", colors=TEXT_BODY, labelsize=8.5)
    ax.set_ylim(0, max(piv_ppl["KGW_d2.5"]) + 1.1)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=7.6)
    for t in leg.get_texts():
        t.set_color(TEXT_BODY)

    plt.tight_layout()
    fig.savefig("charts/chart_krok12_ppl_categories.png", dpi=300, facecolor=BG_CARD, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # WYKRES 3: Udział 3 stref decyzyjnych MGSW (gap <= 2.2) w 4 kategoriach
    # -------------------------------------------------------------------------
    sub_m = df_mgsw[df_mgsw["method"] == "MGSW_gap2.2"]
    g_zones = sub_m.groupby("category")[["protected_red_ratio", "free_green_ratio", "competitive_duel_ratio"]].mean().reindex(cats) * 100.0

    fig, ax = plt.subplots(figsize=(5.6, 3.65), dpi=300)
    fig.patch.set_facecolor(BG_CARD)
    ax.set_facecolor(BG_CARD)

    x = np.arange(len(cats))
    w = 0.52

    p1 = g_zones["protected_red_ratio"].values
    p2 = g_zones["free_green_ratio"].values
    p3 = g_zones["competitive_duel_ratio"].values

    ax.bar(x, p1, width=w, color=RED, label="Protected Red (δ=0: ochrona kodu/faktów)", zorder=3)
    ax.bar(x, p2, width=w, bottom=p1, color=CYAN, label="Free Green (δ=0: naturalny zielony lider)", zorder=3)
    ax.bar(x, p3, width=w, bottom=p1 + p2, color=GREEN, label="Competitive Duel (selektywny impuls synonimów)", zorder=3)

    for i in range(len(cats)):
        if p1[i] > 8:
            ax.text(x[i], p1[i] / 2, f"{p1[i]:.0f}%", ha="center", va="center", color=TEXT_WHITE, fontsize=8, fontweight="bold")
        if p2[i] > 8:
            ax.text(x[i], p1[i] + p2[i] / 2, f"{p2[i]:.0f}%", ha="center", va="center", color="#0F172A", fontsize=8, fontweight="bold")
        if p3[i] > 8:
            ax.text(x[i], p1[i] + p2[i] + p3[i] / 2, f"{p3[i]:.0f}%", ha="center", va="center", color="#052E16", fontsize=8, fontweight="bold")

    ax.set_ylabel("Udział kroków generacji (%)", color=TEXT_WHITE, fontsize=9.2, fontweight="bold")
    ax.set_title("Krok 12: Zachowanie 3 stref decyzyjnych MGSW (N = 100)", color=TEXT_WHITE, fontsize=10.2, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels, color=TEXT_WHITE, fontsize=8.2, fontweight="bold")
    ax.tick_params(axis="y", colors=TEXT_BODY, labelsize=8.5)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=False, fontsize=7.6)
    for t in leg.get_texts():
        t.set_color(TEXT_BODY)

    plt.tight_layout()
    fig.savefig("charts/chart_krok12_mgsw_zones.png", dpi=300, facecolor=BG_CARD, bbox_inches="tight")
    plt.close(fig)
    print("Wykresy Kroku 12 zapisane pomyślnie w katalogu charts/!")


if __name__ == "__main__":
    generate_krok12_charts()
