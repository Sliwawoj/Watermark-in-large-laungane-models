"""
Generuje 4 wykresy w stylistyce dark-mode (#262626, #3B82F6, #10B981, #F59E0B, #EF4444)
na bazie pelnych wynikow dla wszystkich 100 pytan (N=100) oraz buduje prezentacje
Prezentacja_Etap_2_Watermark_LLM.pptx bezposrednio na bazie szablonu etap1_wzor.pptx.
"""

import copy
import json
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

# Ustawienia wykresow dopasowane do prezentacji etap1_wzor.pptx
plt.rcParams['font.sans-serif'] = ['Inter', 'Helvetica Neue', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.edgecolor'] = '#404040'
plt.rcParams['axes.linewidth'] = 0.8

BG_CARD = '#262626'
BG_DARK = '#171717'
TEXT_WHITE = '#FFFFFF'
TEXT_BODY = '#D4D4D4'
TEXT_MUTED = '#A3A3A3'
GRID_COLOR = '#333333'

BLUE = '#3B82F6'
CYAN = '#38BDF8'
GREEN = '#10B981'
AMBER = '#F59E0B'
RED = '#EF4444'
PURPLE = '#A855F7'


def generate_all_charts():
    os.makedirs('charts', exist_ok=True)

    # ---------------------------------------------------------
    # WYKRES 1: Krok 4 - Entropia empiryczna w 4 kategoriach (N=100)
    # ---------------------------------------------------------
    df4 = pd.read_csv('results/analiza_entropii_krok4.csv')
    cats = ['very_low_entropy', 'low_entropy', 'medium_high_entropy', 'high_entropy']
    cat_labels = ['Very Low\n(Kod / MBPP)', 'Low\n(Fakty / QA)', 'Medium-High\n(ELI5 / Wyjaśnienia)', 'High\n(Kreatywne)']
    g4 = df4.groupby('category').mean(numeric_only=True).reindex(cats)

    fig, ax1 = plt.subplots(figsize=(5.4, 3.55), dpi=300)
    fig.patch.set_facecolor(BG_CARD)
    ax1.set_facecolor(BG_CARD)

    x = np.arange(len(cats))
    w = 0.36

    b1 = ax1.bar(x - w/2, g4['mean_shannon_entropy'], width=w, color=BLUE, label='Entropia Shannona H (naty)', zorder=3, edgecolor='none', alpha=0.95)
    ax1.set_ylabel('Entropia Shannona H [nat]', color=TEXT_WHITE, fontsize=9.5, fontweight='bold')
    ax1.tick_params(axis='y', colors=TEXT_BODY, labelsize=8.5)
    ax1.set_ylim(0, 2.15)
    ax1.grid(axis='y', color=GRID_COLOR, linestyle='--', linewidth=0.6, zorder=0)

    ax2 = ax1.twinx()
    b2 = ax2.bar(x + w/2, g4['mean_max_prob'] * 100.0, width=w, color=AMBER, label='Średnie prawd. faworyta max p_t (%)', zorder=3, edgecolor='none', alpha=0.90)
    ax2.set_ylabel('Średnie max p_t (%)', color=TEXT_WHITE, fontsize=9.5, fontweight='bold')
    ax2.tick_params(axis='y', colors=TEXT_BODY, labelsize=8.5)
    ax2.set_ylim(0, 105)
    ax2.spines['top'].set_visible(False)
    ax1.spines['top'].set_visible(False)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cat_labels, color=TEXT_WHITE, fontsize=8.2, fontweight='bold')

    for bar in b1:
        h = bar.get_height()
        ax1.annotate(f'{h:.2f}', xy=(bar.get_x() + bar.get_width()/2, h),
                     xytext=(0, 3), textcoords='offset points', ha='center', va='bottom',
                     color=BLUE, fontsize=8, fontweight='bold')

    for bar in b2:
        h = bar.get_height()
        ax2.annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width()/2, h),
                     xytext=(0, 3), textcoords='offset points', ha='center', va='bottom',
                     color='#FDE68A', fontsize=8, fontweight='bold')

    ax1.set_title('Krok 4: Entropia Shannona H vs dominacja faworyta (N = 100)',
                  color=TEXT_WHITE, fontsize=10.2, fontweight='bold', pad=12)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    leg = ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper center',
                     bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8)
    for text in leg.get_texts():
        text.set_color(TEXT_BODY)

    plt.tight_layout()
    fig.savefig('charts/chart_krok4_entropy.png', dpi=300, facecolor=BG_CARD, bbox_inches='tight')
    plt.close(fig)

    # ---------------------------------------------------------
    # WYKRES 2A: Krok 5 - Frakcja zielonych tokenow vs delta i kategoria (N=100)
    # ---------------------------------------------------------
    df78 = pd.read_csv('results/eksperyment_krok7_8_kompromis.csv')
    p_g = df78.pivot_table(index='category', columns='delta', values='green_fraction', aggfunc='mean').reindex(cats) * 100.0

    fig, ax = plt.subplots(figsize=(5.4, 3.55), dpi=300)
    fig.patch.set_facecolor(BG_CARD)
    ax.set_facecolor(BG_CARD)

    deltas = [0.0, 1.5, 2.5, 4.0]
    colors_d = ['#737373', CYAN, BLUE, GREEN]
    labels_d = ['δ = 0.0 (Brak)', 'δ = 1.5 (Łagodny)', 'δ = 2.5 (Optymalny)', 'δ = 4.0 (Agresywny)']

    x = np.arange(len(cats))
    w = 0.19

    for i, (d, col, lab) in enumerate(zip(deltas, colors_d, labels_d)):
        vals = p_g[d].values
        offset = (i - 1.5) * w
        bars = ax.bar(x + offset, vals, width=w, color=col, label=lab, zorder=3)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f'{h:.0f}%', xy=(bar.get_x() + bar.get_width()/2, h),
                        xytext=(0, 2), textcoords='offset points', ha='center', va='bottom',
                        color=TEXT_WHITE, fontsize=6.5, fontweight='bold')

    ax.axhline(50.0, color=RED, linestyle='--', linewidth=1.3, zorder=4, label='Losowy podział γ = 50% (Brak znaku)')
    ax.set_ylabel('Udział zielonych tokenów (%)', color=TEXT_WHITE, fontsize=9.5, fontweight='bold')
    ax.set_title('Krok 5: Udział zielonych tokenów vs bias δ (N = 100)',
                 color=TEXT_WHITE, fontsize=10.2, fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels, color=TEXT_WHITE, fontsize=8.2, fontweight='bold')
    ax.tick_params(axis='y', colors=TEXT_BODY, labelsize=8.5)
    ax.set_ylim(35, 103)
    ax.grid(axis='y', color=GRID_COLOR, linestyle='--', linewidth=0.6, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    leg = ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=7.5)
    for text in leg.get_texts():
        text.set_color(TEXT_BODY)

    plt.tight_layout()
    fig.savefig('charts/chart_krok5_green.png', dpi=300, facecolor=BG_CARD, bbox_inches='tight')
    plt.close(fig)

    # ---------------------------------------------------------
    # WYKRES 2B: Krok 6 - Z-score w zaleznosci od delta i kategorii (N=100)
    # ---------------------------------------------------------
    p_z = df78.pivot_table(index='category', columns='delta', values='z_score', aggfunc='mean').reindex(cats)

    fig, ax = plt.subplots(figsize=(5.4, 3.55), dpi=300)
    fig.patch.set_facecolor(BG_CARD)
    ax.set_facecolor(BG_CARD)

    deltas = [0.0, 1.5, 2.5, 4.0]
    colors_d = ['#737373', CYAN, BLUE, GREEN]
    labels_d = ['δ = 0.0 (Brak)', 'δ = 1.5 (Łagodny)', 'δ = 2.5 (Optymalny)', 'δ = 4.0 (Agresywny)']

    x = np.arange(len(cats))
    w = 0.19

    for i, (d, col, lab) in enumerate(zip(deltas, colors_d, labels_d)):
        vals = p_z[d].values
        offset = (i - 1.5) * w
        bars = ax.bar(x + offset, vals, width=w, color=col, label=lab, zorder=3)
        for bar in bars:
            h = bar.get_height()
            if h > 0.5:
                ax.annotate(f'{h:.1f}', xy=(bar.get_x() + bar.get_width()/2, h),
                            xytext=(0, 2), textcoords='offset points', ha='center', va='bottom',
                            color=TEXT_WHITE, fontsize=6.8, fontweight='bold')

    ax.axhline(4.0, color=RED, linestyle='--', linewidth=1.3, zorder=4, label='Próg detekcji z = 4.0 (p ≈ 3.17e-5)')
    ax.set_ylabel('Średni statystyczny z-score', color=TEXT_WHITE, fontsize=9.5, fontweight='bold')
    ax.set_title('Krok 5–6: Siła detekcji (z-score) vs entropia i bias δ (N = 100)',
                 color=TEXT_WHITE, fontsize=10.2, fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels, color=TEXT_WHITE, fontsize=8.2, fontweight='bold')
    ax.tick_params(axis='y', colors=TEXT_BODY, labelsize=8.5)
    ax.set_ylim(-0.8, 12.2)
    ax.grid(axis='y', color=GRID_COLOR, linestyle='--', linewidth=0.6, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    leg = ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=7.5)
    for text in leg.get_texts():
        text.set_color(TEXT_BODY)

    plt.tight_layout()
    fig.savefig('charts/chart_krok5_6_zscore.png', dpi=300, facecolor=BG_CARD, bbox_inches='tight')
    plt.close(fig)

    # ---------------------------------------------------------
    # WYKRES 3: Krok 7 i 8 - Kompromis Wykrywalnosc (z-score / TPR) vs Perplexity (PPL)
    # ---------------------------------------------------------
    g78 = df78.groupby('delta').agg(
        z_mean=('z_score', 'mean'),
        tpr=('is_watermarked', lambda s: np.mean(s) * 100.0),
        ppl=('perplexity', 'mean'),
        green=('green_fraction', lambda s: np.mean(s) * 100.0)
    ).reindex(deltas)

    fig, ax1 = plt.subplots(figsize=(5.4, 3.55), dpi=300)
    fig.patch.set_facecolor(BG_CARD)
    ax1.set_facecolor(BG_CARD)

    x = np.arange(len(deltas))
    x_labels = ['δ = 0.0\n(Brak znaku)', 'δ = 1.5\n(Łagodny)', 'δ = 2.5\n(Sweet Spot)', 'δ = 4.0\n(Agresywny)']

    l1 = ax1.plot(x, g78['z_mean'], marker='o', linewidth=2.5, markersize=7, color=BLUE, label='Średni z-score (lewa oś)', zorder=4)
    ax1.axhline(4.0, color=BLUE, linestyle=':', linewidth=1.0, alpha=0.7)
    ax1.set_ylabel('Średni z-score', color=BLUE, fontsize=9.5, fontweight='bold')
    ax1.tick_params(axis='y', colors=BLUE, labelsize=8.5)
    ax1.set_ylim(-1.2, 11.5)
    ax1.grid(axis='y', color=GRID_COLOR, linestyle='--', linewidth=0.6, zorder=0)

    for xi, zv, tprv in zip(x, g78['z_mean'], g78['tpr']):
        x_off = 14 if xi == 0 else 0
        y_off = -2 if xi == 0 else 8
        ha_align = 'left' if xi == 0 else 'center'
        va_align = 'center' if xi == 0 else 'bottom'
        ax1.annotate(f'z={zv:.2f}\n(TPR {tprv:.0f}%)', xy=(xi, zv),
                     xytext=(x_off, y_off), textcoords='offset points', ha=ha_align, va=va_align,
                     color='#93C5FD', fontsize=7.5, fontweight='bold')

    ax2 = ax1.twinx()
    l2 = ax2.plot(x, g78['ppl'], marker='s', linewidth=2.5, markersize=7, color=AMBER, label='Średnie Perplexity PPL (prawa oś)', zorder=4)
    ax2.set_ylabel('Perplexity (PPL – niższe = lepsza jakość)', color=AMBER, fontsize=9.5, fontweight='bold')
    ax2.tick_params(axis='y', colors=AMBER, labelsize=8.5)
    ax2.set_ylim(1.8, 7.2)

    base_ppl = g78['ppl'].iloc[0]
    for xi, pplv in zip(x, g78['ppl']):
        pct = (pplv - base_ppl) / base_ppl * 100.0
        lbl = f'PPL={pplv:.2f}' if xi == 0 else f'PPL={pplv:.2f}\n(+{pct:.0f}%)'
        y_off = 9 if xi == 0 else -22
        va_align = 'bottom' if xi == 0 else 'top'
        ax2.annotate(lbl, xy=(xi, pplv),
                     xytext=(0, y_off), textcoords='offset points', ha='center', va=va_align,
                     color='#FDE68A', fontsize=7.5, fontweight='bold')

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, color=TEXT_WHITE, fontsize=8.2, fontweight='bold')
    ax1.spines['top'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    ax1.set_title('Krok 7–8: Kompromis z-score / TPR vs Perplexity (N = 100)',
                  color=TEXT_WHITE, fontsize=10.2, fontweight='bold', pad=12)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    leg = ax1.legend(lines, labels, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8)
    for text in leg.get_texts():
        text.set_color(TEXT_BODY)

    plt.tight_layout()
    fig.savefig('charts/chart_krok8_tradeoff.png', dpi=300, facecolor=BG_CARD, bbox_inches='tight')
    plt.close(fig)

    # ---------------------------------------------------------
    # WYKRES 4: Krok 9 - Odpornosc znaku wodnego na ataki (N=100, delta=2.5)
    # ---------------------------------------------------------
    df9_all = pd.read_csv('results/eksperyment_krok9_ataki.csv')
    df9 = df9_all[np.isclose(df9_all['delta'], 2.5)].copy()
    g9 = df9.groupby(['attack_type', 'attack_ratio']).agg(
        z_mean=('z_score', 'mean'),
        tpr=('is_watermarked', lambda s: np.mean(s) * 100.0)
    ).reset_index()

    base_z = g9[g9['attack_type'] == 'none (original)']['z_mean'].iloc[0]
    para_z = g9[g9['attack_type'] == 'llm_paraphrase']['z_mean'].iloc[0]

    x_pct = [0, 10, 20, 30, 50]

    def get_curve(atk):
        vals = [base_z]
        for iv in [0.1, 0.2, 0.3, 0.5]:
            row = g9[(g9['attack_type'] == atk) & (np.isclose(g9['attack_ratio'], iv))]
            vals.append(row['z_mean'].iloc[0])
        return vals

    c_del = get_curve('word_deletion')
    c_sub = get_curve('word_substitution')
    c_swp = get_curve('word_swap_insert')

    fig, ax = plt.subplots(figsize=(5.4, 3.55), dpi=300)
    fig.patch.set_facecolor(BG_CARD)
    ax.set_facecolor(BG_CARD)

    ax.plot(x_pct, c_del, marker='o', linewidth=2.2, color=BLUE, label='Usuwanie słów (Deletion)')
    ax.plot(x_pct, c_swp, marker='^', linewidth=2.2, color=AMBER, label='Swap + Wstawianie (Swap/Insert)')
    ax.plot(x_pct, c_sub, marker='s', linewidth=2.2, color=PURPLE, label='Synonimy / Zastępowanie (2x koszt)')

    ax.axhline(4.0, color=RED, linestyle='--', linewidth=1.3, label='Próg detekcji z = 4.0 (p ≈ 3.17e-5)')
    ax.axhline(para_z, color=GREEN, linestyle='-.', linewidth=1.6, label=f'Parafraza LLM (z = {para_z:.2f}, TPR = 0%)')

    for xp, yd, ys in zip(x_pct, c_del, c_sub):
        ax.annotate(f'{yd:.2f}', xy=(xp, yd), xytext=(0, 6), textcoords='offset points',
                    ha='center', color='#93C5FD', fontsize=7.5, fontweight='bold')
        if xp > 0:
            ax.annotate(f'{ys:.2f}', xy=(xp, ys), xytext=(0, -13), textcoords='offset points',
                        ha='center', color='#D8B4FE', fontsize=7.5, fontweight='bold')

    ax.set_xlabel('Intensywność ataku leksykalnego (% zmodyfikowanych słów)', color=TEXT_WHITE, fontsize=8.8, fontweight='bold')
    ax.set_ylabel('Średni z-score po ataku', color=TEXT_WHITE, fontsize=9.5, fontweight='bold')
    ax.set_title('Krok 9: Degradacja z-score pod wpływem ataków (N = 100, δ = 2.5)',
                 color=TEXT_WHITE, fontsize=10.0, fontweight='bold', pad=12)
    ax.set_xticks(x_pct)
    ax.set_xticklabels([f'{p}%' for p in x_pct], color=TEXT_WHITE, fontsize=8.5, fontweight='bold')
    ax.tick_params(axis='y', colors=TEXT_BODY, labelsize=8.5)
    ax.set_ylim(0, 8.0)
    ax.grid(True, color=GRID_COLOR, linestyle='--', linewidth=0.6, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    leg = ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=7.4)
    for text in leg.get_texts():
        text.set_color(TEXT_BODY)

    plt.tight_layout()
    fig.savefig('charts/chart_krok9_attacks.png', dpi=300, facecolor=BG_CARD, bbox_inches='tight')
    plt.close(fig)
    print('Wykresy wygenerowane pomyslnie w katalogu charts/!')


if __name__ == '__main__':
    generate_all_charts()
