"""
Generuje 4 wektorowe wykresy naukowe (PDF + PNG) w klasycznej, jasnej stylistyce akademickiej
(przeznaczone do druku i składu w LaTeX / Overleaf) na podstawie pełnych danych eksperymentalnych N = 100.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

C_BLUE = "#1D4ED8"
C_LIGHT_BLUE = "#3B82F6"
C_AMBER = "#D97706"
C_GREEN = "#059669"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_GREY = "#64748B"
C_GRID = "#E2E8F0"


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "figures")
    os.makedirs(out_dir, exist_ok=True)

    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    df4 = pd.read_csv(os.path.join(root_dir, "results/analiza_entropii_krok4.csv"))
    df_comb = pd.read_csv(os.path.join(root_dir, "results/eksperyment_krok12_porownanie_pelne.csv"))
    df_mgsw = pd.read_csv(os.path.join(root_dir, "results/eksperyment_krok12_mgsw.csv"))
    df_atk_k = pd.read_csv(os.path.join(root_dir, "results/eksperyment_krok9_ataki.csv"))
    df_atk_m = pd.read_csv(os.path.join(root_dir, "results/eksperyment_krok12_ataki_mgsw.csv"))

    cats = ["very_low_entropy", "low_entropy", "medium_high_entropy", "high_entropy"]
    cat_labels = [
        "Very Low\n(Kod Python)",
        "Low\n(Fakty / QA)",
        "Medium-High\n(Wyjaśnienia ELI5)",
        "High\n(Twórcze pisanie)",
    ]

    # -------------------------------------------------------------------------
    # RYSUNEK 1: Entropia Shannona H vs średnie max p_t (N = 100)
    # -------------------------------------------------------------------------
    g4 = df4.groupby("category").mean(numeric_only=True).reindex(cats)
    fig, ax1 = plt.subplots(figsize=(6.2, 3.4), dpi=300)
    x = np.arange(len(cats))
    w = 0.35

    b1 = ax1.bar(x - w / 2, g4["mean_shannon_entropy"], width=w, color=C_BLUE, label="Entropia Shannona H(p_t) [nat]", zorder=3)
    ax1.set_ylabel("Entropia Shannona H [nat]", color=C_BLUE, fontsize=9.5, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=C_BLUE, labelsize=8.5)
    ax1.set_ylim(0, 2.15)
    ax1.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)

    ax2 = ax1.twinx()
    b2 = ax2.bar(x + w / 2, g4["mean_max_prob"] * 100.0, width=w, color=C_AMBER, label="Średnie prawd. faworyta max p_t [%]", zorder=3)
    ax2.set_ylabel("Średnie max p_t [%]", color=C_AMBER, fontsize=9.5, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=C_AMBER, labelsize=8.5)
    ax2.set_ylim(0, 105)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cat_labels, fontsize=8.5)
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    for bar in b1:
        h = bar.get_height()
        ax1.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, fontweight="bold", color=C_BLUE)
    for bar in b2:
        h = bar.get_height()
        ax2.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, fontweight="bold", color=C_AMBER)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=8.3)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_entropia_kategorie.pdf"), bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # RYSUNEK 2: Z-score wg kategorii i delta w metodzie bazowej Kirchenbauera
    # -------------------------------------------------------------------------
    kgw_sub = df_comb[df_comb["method"].isin(["Baseline_d0.0", "KGW_d1.5", "KGW_d2.5", "KGW_d4.0"])]
    p_z = kgw_sub.pivot_table(index="category", columns="method", values="z_score", aggfunc="mean").reindex(cats)

    fig, ax = plt.subplots(figsize=(6.2, 3.4), dpi=300)
    m_keys = ["Baseline_d0.0", "KGW_d1.5", "KGW_d2.5", "KGW_d4.0"]
    m_cols = ["#94A3B8", "#38BDF8", C_BLUE, "#0F766E"]
    m_lbls = ["δ = 0.0 (Brak)", "δ = 1.5", "δ = 2.5", "δ = 4.0"]
    w = 0.19

    for i, (mk, mc, ml) in enumerate(zip(m_keys, m_cols, m_lbls)):
        vals = p_z[mk].values
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, color=mc, label=ml, zorder=3)
        for bar in bars:
            h = bar.get_height()
            if h > 0.5:
                ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7.0, fontweight="bold", color="#1E293B")

    ax.axhline(4.0, color=C_RED, linestyle="--", linewidth=1.2, zorder=4, label="Próg detekcji z = 4.0 (p ≈ 3.17e-5)")
    ax.set_ylabel("Średni statystyczny z-score", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels, fontsize=8.5)
    ax.set_ylim(-0.8, 12.0)
    ax.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=8.0)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_kirchenbauer_zscore.pdf"), bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # RYSUNEK 3: Dwupanelowy wykres Kroku 12 — (a) Front Pareto, (b) Strefy MGSW
    # -------------------------------------------------------------------------
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=300)

    agg = df_comb.groupby("method").agg(ppl=("perplexity", "mean"), z=("z_score", "mean"))
    kgw_ord = ["Baseline_d0.0", "KGW_d1.5", "KGW_d2.5", "KGW_d4.0"]
    mgsw_ord = ["Baseline_d0.0", "MGSW_gap1.6", "MGSW_gap2.2", "MGSW_gap2.6"]

    ax_l.plot(agg.loc[kgw_ord, "ppl"], agg.loc[kgw_ord, "z"], marker="o", linestyle="--", linewidth=2.0, markersize=6.5, color=C_AMBER, label="Kirchenbauer et al. (δ = 0, 1.5, 2.5, 4.0)", zorder=3)
    ax_l.plot(agg.loc[mgsw_ord, "ppl"], agg.loc[mgsw_ord, "z"], marker="D", linestyle="-", linewidth=2.3, markersize=7.0, color=C_GREEN, label="Autorski MGSW (gap ≤ 1.6, 2.2, 2.6)", zorder=4)
    ax_l.axhline(4.0, color=C_RED, linestyle=":", linewidth=1.2, label="Próg detekcji z = 4.0")

    ann_kgw = {
        "Baseline_d0.0": ("δ=0.0", (7, -6)),
        "KGW_d1.5": ("KGW δ=1.5\n(3.24, 4.44)", (8, -18)),
        "KGW_d2.5": ("KGW δ=2.5\n(4.12, 6.74)", (8, -14)),
        "KGW_d4.0": ("KGW δ=4.0\n(5.90, 9.42)", (-58, -22)),
    }
    for m, (txt, off) in ann_kgw.items():
        ax_l.annotate(txt, xy=(agg.loc[m, "ppl"], agg.loc[m, "z"]), xytext=off, textcoords="offset points", fontsize=7.2, color="#92400E", fontweight="bold")

    ann_mgsw = {
        "MGSW_gap1.6": ("MGSW ≤1.6\n(2.90, 4.72)", (-18, 12)),
        "MGSW_gap2.2": ("MGSW ≤2.2\n(3.28, 5.74)", (-26, 15)),
        "MGSW_gap2.6": ("MGSW ≤2.6\n(3.66, 6.56)", (-4, 11)),
    }
    for m, (txt, off) in ann_mgsw.items():
        ax_l.annotate(txt, xy=(agg.loc[m, "ppl"], agg.loc[m, "z"]), xytext=off, textcoords="offset points", fontsize=7.2, color="#065F46", fontweight="bold")

    ax_l.set_title("(a) Front Pareto: Perplexity vs z-score (N = 100)", fontsize=9.8, fontweight="bold", pad=8)
    ax_l.set_xlabel("Średnie Perplexity PPL (mniej = wyższa jakość)", fontsize=8.8, fontweight="bold")
    ax_l.set_ylabel("Średni z-score", fontsize=8.8, fontweight="bold")
    ax_l.set_xlim(2.35, 6.35)
    ax_l.set_ylim(-0.8, 11.2)
    ax_l.grid(True, color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_l.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.4)

    # Panel prawy: Strefy MGSW
    sub_m = df_mgsw[df_mgsw["method"] == "MGSW_gap2.2"]
    gz = sub_m.groupby("category")[["protected_red_ratio", "free_green_ratio", "competitive_duel_ratio"]].mean().reindex(cats) * 100.0
    p1 = gz["protected_red_ratio"].values
    p2 = gz["free_green_ratio"].values
    p3 = gz["competitive_duel_ratio"].values

    short_cats = ["Very Low\n(Kod)", "Low\n(Fakty)", "Med-High\n(ELI5)", "High\n(Kreatywne)"]
    ax_r.bar(x, p1, width=0.50, color="#EF4444", label="Protected Red (δ=0: ochrona kodu/faktów)", zorder=3)
    ax_r.bar(x, p2, width=0.50, bottom=p1, color="#38BDF8", label="Free Green (δ=0: naturalny zielony lider)", zorder=3)
    ax_r.bar(x, p3, width=0.50, bottom=p1 + p2, color="#10B981", label="Competitive Duel (selektywny impuls)", zorder=3)

    for i in range(len(cats)):
        ax_r.text(x[i], p1[i] / 2, f"{p1[i]:.0f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        ax_r.text(x[i], p1[i] + p2[i] / 2, f"{p2[i]:.0f}%", ha="center", va="center", color="#0F172A", fontsize=8, fontweight="bold")
        ax_r.text(x[i], p1[i] + p2[i] + p3[i] / 2, f"{p3[i]:.0f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")

    ax_r.set_title("(b) Rozkład stref decyzyjnych MGSW (gap ≤ 2.2)", fontsize=9.8, fontweight="bold", pad=8)
    ax_r.set_ylabel("Udział kroków generacji [%]", fontsize=8.8, fontweight="bold")
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(short_cats, fontsize=8.3)
    ax_r.set_ylim(0, 106)
    ax_r.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.2)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_mgsw_pareto_i_strefy.pdf"), bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # RYSUNEK 4: Odporność na ataki (KGW d=2.5 vs MGSW gap<=2.6 i gap<=2.2)
    # -------------------------------------------------------------------------
    k25 = df_atk_k[np.isclose(df_atk_k["delta"], 2.5)].groupby(["attack_type", "attack_ratio"])["z_score"].mean()
    m26 = df_atk_m[df_atk_m["method"] == "MGSW_gap2.6"].groupby(["attack_type", "attack_ratio"])["z_score"].mean()
    m22 = df_atk_m[df_atk_m["method"] == "MGSW_gap2.2"].groupby(["attack_type", "attack_ratio"])["z_score"].mean()

    pcts = [0, 10, 20, 30, 50]
    ratios = [0.1, 0.2, 0.3, 0.5]

    def curve(ser, atk):
        return [ser[("none (original)", 0.0)]] + [ser[(atk, r)] for r in ratios]

    fig, ax = plt.subplots(figsize=(6.4, 3.5), dpi=300)
    ax.plot(pcts, curve(k25, "word_deletion"), marker="o", linestyle="--", color=C_BLUE, linewidth=1.9, label="KGW δ=2.5 — Usuwanie słów")
    ax.plot(pcts, curve(k25, "word_substitution"), marker="s", linestyle="--", color=C_PURPLE, linewidth=1.9, label="KGW δ=2.5 — Podmiana synonimów")
    ax.plot(pcts, curve(m26, "word_deletion"), marker="o", linestyle="-", color=C_GREEN, linewidth=2.1, label="MGSW gap≤2.6 — Usuwanie słów")
    ax.plot(pcts, curve(m26, "word_substitution"), marker="s", linestyle="-", color=C_AMBER, linewidth=2.1, label="MGSW gap≤2.6 — Podmiana synonimów")

    para_kgw = k25[("llm_paraphrase", 1.0)]
    para_mgsw = m22[("llm_paraphrase", 1.0)]
    ax.axhline(4.0, color=C_RED, linestyle=":", linewidth=1.3, label="Próg detekcji z = 4.0")
    ax.axhline(para_kgw, color=C_GREY, linestyle="-.", linewidth=1.3, label=f"Parafraza LLM (KGW z={para_kgw:.2f}, MGSW z={para_mgsw:.2f})")

    ax.set_xlabel("Intensywność ataku leksykalnego [% zmodyfikowanych słów]", fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Średni z-score po ataku", fontsize=9.0, fontweight="bold")
    ax.set_xticks(pcts)
    ax.set_xticklabels([f"{p}%" for p in pcts], fontsize=8.5)
    ax.set_ylim(0, 7.6)
    ax.grid(True, color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False, fontsize=7.6)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_odpornosc_ataki.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Wygenerowano 4 wektorowe wykresy PDF w artykul_latex/figures/!")


if __name__ == "__main__":
    main()
