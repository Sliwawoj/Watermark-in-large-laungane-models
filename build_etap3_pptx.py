"""
Buduje slajdy Fazy III (Kroki 10, 11 i 12 — bez slajdów o aplikacji i bez podsumowania)
klonując 1:1 grupy XML, ikony wektorowe, linie podziału, okna terminala i karty #262626
bezpośrednio z pobranej prezentacji użytkownika `etap1_2_aktualny.pptx`.

Generuje dwa gotowe pliki:
1. `Prezentacja_Etap_3_Watermark_LLM.pptx` — 8 slajdów obejmujących sam Etap III
   (slajd tytułowy Etapu III + 7 slajdów merytorycznych i wynikowych),
2. `Prezentacja_Pelna_Etap_1_2_3.pptx` — połączona prezentacja całościowa
   (oryginalne Slajdy 1–11 z linku użytkownika + 7 nowych slajdów Etapu III = 18 slajdów).
"""

import copy
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BODY = RGBColor(0xD4, 0xD4, 0xD4)
C_BODY_LIGHT = RGBColor(0xE4, 0xE4, 0xE4)
C_MUTED = RGBColor(0xA3, 0xA3, 0xA3)
C_DIM = RGBColor(0x73, 0x73, 0x73)
C_BLUE = RGBColor(0x3B, 0x82, 0xF6)
C_GREEN = RGBColor(0x10, 0xB9, 0x81)
C_RED = RGBColor(0xEF, 0x44, 0x44)
C_AMBER = RGBColor(0xF5, 0x9E, 0x0B)


def clone_shape_to_slide(shape, target_slide):
    """Głęboka kopia elementu XML kształtu/grupy na docelowy slajd."""
    el = copy.deepcopy(shape._element)
    target_slide.shapes._spTree.insert_element_before(el, "p:extLst")
    return target_slide.shapes[-1]


def delete_slide(prs, index: int):
    """Usuwa slajd o podanym indeksie z obiektu Presentation."""
    slide_id_list = prs.slides._sldIdLst
    slides = list(slide_id_list)
    r_id = slides[index].rId
    prs.part.drop_rel(r_id)
    slide_id_list.remove(slides[index])


def clear_and_set_paragraphs(text_frame, para_specs):
    """Ustawia akapity i style runów zachowując oryginalne marginesy text_frame."""
    text_frame.clear()
    text_frame.word_wrap = True
    for idx, spec in enumerate(para_specs):
        p = text_frame.paragraphs[0] if idx == 0 else text_frame.add_paragraph()
        if spec.get("space_before") is not None:
            p.space_before = spec["space_before"]
        if spec.get("space_after") is not None:
            p.space_after = spec["space_after"]
        if spec.get("align") is not None:
            p.alignment = spec["align"]
        for txt, fname, fsize, fbold, fcol in spec["runs"]:
            r = p.add_run()
            r.text = txt
            if fname:
                r.font.name = fname
            if fsize:
                r.font.size = Pt(fsize)
            if fbold is not None:
                r.font.bold = fbold
            if fcol is not None:
                r.font.color.rgb = fcol


def append_stage3_slides(prs, bg_path, s3_ref_shapes, s4_ref_shapes, s5_term_group):
    """Dokłada 7 merytorycznych slajdów Etapu III (bez aplikacji i bez podsumowania)."""
    blank_layout = prs.slide_layouts[0]

    icon_proto = copy.deepcopy(s3_ref_shapes[1]._element)
    div_proto = copy.deepcopy(s3_ref_shapes[2]._element)
    hdr_proto = copy.deepcopy(s3_ref_shapes[3]._element)
    left_card_proto = copy.deepcopy(s3_ref_shapes[4]._element)
    right_card_proto = copy.deepcopy(s3_ref_shapes[5]._element)
    grid_cards_proto = [copy.deepcopy(s4_ref_shapes[5 + i]._element) for i in range(4)]
    term_proto = copy.deepcopy(s5_term_group._element)

    def add_proto(sl, proto_el):
        el = copy.deepcopy(proto_el)
        sl.shapes._spTree.insert_element_before(el, "p:extLst")
        return sl.shapes[-1]

    def create_base_slide(title_text, subtitle_text):
        sl = prs.slides.add_slide(blank_layout)
        for ph in list(sl.placeholders):
            sp = ph._element
            sp.getparent().remove(sp)
        sl.shapes.add_picture(bg_path, 0, 0, Inches(10.0), Inches(5.625))
        add_proto(sl, icon_proto)
        add_proto(sl, div_proto)
        hdr = add_proto(sl, hdr_proto)
        clear_and_set_paragraphs(
            hdr.text_frame,
            [
                {"space_before": 0, "runs": [(title_text, "Inter", 17.2, True, C_WHITE)]},
                {"space_before": 38100, "runs": [(subtitle_text, "Inter", 10.0, False, C_MUTED)]},
            ],
        )
        return sl

    def add_two_col_text_and_chart(sl, left_paras, chart_path, caption_text):
        l_grp = add_proto(sl, left_card_proto)
        clear_and_set_paragraphs(l_grp.shapes[2].text_frame, left_paras)

        r_grp = add_proto(sl, right_card_proto)
        clear_and_set_paragraphs(
            r_grp.shapes[2].text_frame,
            [{"space_before": 3850000, "runs": [(caption_text, "Inter", 8.2, False, C_MUTED)]}],
        )
        sl.shapes.add_picture(chart_path, Inches(5.17), Inches(1.46), width=Inches(4.13))

    # =========================================================================
    # SLAJD A: Krok 10 — Diagnoza wad metody bazowej i idea MGSW (Układ 2x2)
    # =========================================================================
    sl_a = create_base_slide(
        "Krok 10: Diagnoza wad metody bazowej i koncepcja MGSW",
        "Dlaczego stały bonus +δ w metodzie Kirchenbauera pogarsza Perplexity i jak eliminujemy to w MGSW.",
    )
    cards_a = [
        (
            "PROBLEM 01 • SZTYWNA SKŁADNIA",
            "Konflikt z kodem i twardymi faktami",
            "Gdy poprawny token (np. dwukropek `:` lub `return` w Pythonie) jest na liście czerwonej i dominuje o kilkanaście jednostek, dodawanie +δ na siłę przemyca błędy składniowe.",
        ),
        (
            "PROBLEM 02 • TAIL INFLATION",
            "Zanieczyszczenie ogona słownika (76 tys. słów)",
            "Dodanie stałego +δ do wszystkich 75 968 zielonych tokenów mnoży masę prawdopodobieństwa niepasujących słów z końca słownika, wpychając artefakty do jądra próbkowania top-p.",
        ),
        (
            "PROBLEM 03 • NADMIAROWY BIAS",
            "Zbędna modyfikacja przy zielonym liderze",
            "W ok. 50% kroków naturalny faworyt modelu już znajduje się na liście zielonej. Globalne dodanie +δ tylko zaburza naturalne proporcje modelu między dobrymi a słabymi słowami.",
        ),
        (
            "ROZWIĄZANIE AUTORSKIE • MGSW",
            "Selektywne Znakowanie Minimalnej Ingerencji",
            "MGSW (Margin-Guided Selective Watermarking) bada lukę gap_t = l_red - l_green w każdym kroku i wzmacnia wyłącznie garstkę wiarygodnych synonimów z czołówki rozkładu.",
        ),
    ]
    for idx, (tag, c_title, c_desc) in enumerate(cards_a):
        grp = add_proto(sl_a, grid_cards_proto[idx])
        clear_and_set_paragraphs(
            grp.shapes[2].text_frame,
            [
                {"space_before": 0, "runs": [(tag, "JetBrains Mono Medium", 8.25, False, C_BLUE)]},
                {"space_before": 52000, "runs": [(c_title, "Inter SemiBold", 11.2, False, C_WHITE)]},
                {"space_before": 58000, "runs": [(c_desc, "Inter", 9.0, False, C_BODY)]},
            ],
        )

    # =========================================================================
    # SLAJD B: Krok 10 i 11 — Dokładny mechanizm 3 stref decyzyjnych MGSW (Terminal + Box)
    # =========================================================================
    sl_b = create_base_slide(
        "Krok 10 i 11: Zasada działania algorytmu autorskiego MGSW",
        "Trzystrefowa bramka luki czerwono-zielonej oraz selektywny filtr kandydatów w mgsw_watermark.py.",
    )
    t_grp = add_proto(sl_b, term_proto)
    t_grp.shapes[0].shapes[6].text_frame.paragraphs[0].runs[0].text = (
        "mgsw_watermark.py • MarginGuidedSelectiveWatermarkLogitsProcessor"
    )
    clear_and_set_paragraphs(
        t_grp.shapes[0].shapes[8].text_frame,
        [
            {
                "space_before": 0,
                "runs": [
                    ("$ ", "JetBrains Mono", 9.0, False, C_MUTED),
                    ("Pomiar luki logitowej w kroku t:  ", "JetBrains Mono SemiBold", 9.0, False, C_WHITE),
                    ("gap_t = max(l_red) - max(l_green)", "JetBrains Mono", 9.0, False, C_BLUE),
                ],
            },
            {
                "space_before": 26000,
                "runs": [
                    ("• ", "Inter", 9.2, False, C_RED),
                    ("Strefa 1 — Protected Red (gap_t > τ_gap): ", "Inter SemiBold", 9.2, False, C_RED),
                    (
                        "Czerwony faworyt wygrywa o przepaść (kod Pythona / twardy fakt) → δ_t = 0.0 (brak ingerencji, pełna ochrona składni).",
                        "Inter",
                        9.1,
                        False,
                        C_BODY,
                    ),
                ],
            },
            {
                "space_before": 22000,
                "runs": [
                    ("• ", "Inter", 9.2, False, C_BLUE),
                    ("Strefa 2 — Free Green (gap_t ≤ -τ_free): ", "Inter SemiBold", 9.2, False, C_BLUE),
                    (
                        "Zielony faworyt ma już bezpieczną przewagę nad czerwonym → δ_t = 0.0 (darmowy zielony token bez psucia rozkładu).",
                        "Inter",
                        9.1,
                        False,
                        C_BODY,
                    ),
                ],
            },
            {
                "space_before": 22000,
                "runs": [
                    ("• ", "Inter", 9.2, False, C_GREEN),
                    ("Strefa 3 — Competitive Duel (-τ_free < gap_t ≤ τ_gap): ", "Inter SemiBold", 9.2, False, C_GREEN),
                    (
                        "Bliski pojedynek synonimów → dodajemy +δ_boost WYŁĄCZNIE do zielonych tokenów w oknie czołówki (l_t ≥ l_max - τ_gap oraz Top-32), ucinając ogon 76 tys. słów.",
                        "Inter",
                        9.1,
                        False,
                        C_BODY,
                    ),
                ],
            },
        ],
    )
    clear_and_set_paragraphs(
        t_grp.shapes[1].shapes[2].text_frame,
        [
            {
                "space_before": 0,
                "runs": [
                    ("[ŚLEPA DETEKCJA]", "JetBrains Mono SemiBold", 10.2, False, C_BLUE),
                    (" Pełna kompatybilność z bezmodelowym detektorem z Kroku 6", "Inter SemiBold", 11.0, False, C_WHITE),
                ],
            },
            {
                "space_before": 48000,
                "runs": [
                    ("• ", "Inter", 9.3, False, C_DIM),
                    (
                        "Cała selekcja zachodzi wyłącznie w generatorze. Detektor nie potrzebuje wag modelu LLM ani GPU, używa tego samego klucza PRNG i utrzymuje FPR = 0.0%.",
                        "Inter",
                        9.2,
                        False,
                        C_BODY,
                    ),
                ],
            },
        ],
    )

    # =========================================================================
    # SLAJD C: Dlaczego MGSW to coś nowego na tle literatury? (Układ 2 kolumny ze Slajdu 3)
    # =========================================================================
    sl_c = create_base_slide(
        "Innowacyjność MGSW na tle opublikowanych metod",
        "Porównanie naszego rozwiązania z pracami Kirchenbauer et al. (ICML 2023) oraz SWEET (ACL 2024).",
    )
    l_lit = add_proto(sl_c, left_card_proto)
    clear_and_set_paragraphs(
        l_lit.shapes[2].text_frame,
        [
            {"space_before": 0, "runs": [("Opublikowane metody w literaturze", "Inter", 13.0, True, C_WHITE)]},
            {"space_before": 38100, "runs": [("KGW (ICML 2023) • SWEET (Lee et al., ACL 2024)", "JetBrains Mono", 8.0, False, C_BLUE)]},
            {"space_before": 105000, "runs": [("Kirchenbauer et al. (KGW — stały bias)", "Inter", 8.5, True, C_MUTED)]},
            {
                "space_before": 38000,
                "runs": [
                    (
                        "Nakłada stałe +δ na wszystkie ~76 tys. zielonych słów w każdym kroku. Daje szybki detektor, ale psuje składnię kodu i mocno zawyża Perplexity.",
                        "Inter",
                        9.0,
                        False,
                        C_BODY,
                    )
                ],
            },
            {"space_before": 95000, "runs": [("Wada metody SWEET (ACL 2024) — utrata ślepej detekcji", "Inter", 8.5, True, C_RED)]},
            {
                "space_before": 38000,
                "runs": [
                    (
                        "SWEET wyłącza znak przy niskiej entropii, lecz wymaga uruchomienia modelu LLM podczas detekcji (by odtworzyć entropię każdego tokenu!). Bez dostępu do wag i GPU detektor SWEET nie działa.",
                        "Inter",
                        8.9,
                        False,
                        C_BODY_LIGHT,
                    )
                ],
            },
            {"space_before": 95000, "runs": [("Wada 2: Pompowanie ogona powyżej progu", "Inter", 8.5, True, C_RED)]},
            {
                "space_before": 38000,
                "runs": [
                    (
                        "W krokach przekraczających próg entropii SWEET nadal dodaje stały bonus do całej połowy słownika, zanieczyszczając rozkład top-p.",
                        "Inter",
                        8.9,
                        False,
                        C_BODY_LIGHT,
                    )
                ],
            },
        ],
    )

    r_nov = add_proto(sl_c, right_card_proto)
    clear_and_set_paragraphs(
        r_nov.shapes[2].text_frame,
        [
            {"space_before": 0, "runs": [("Co nowego wnosi autorski MGSW?", "Inter", 13.0, True, C_WHITE)]},
            {"space_before": 38100, "runs": [("Margin-Guided Selective Watermarking (Nasz wkład)", "JetBrains Mono", 8.0, False, C_BLUE)]},
            {"space_before": 105000, "runs": [("1. Zachowanie w 100% ślepego detektora bez wag LLM", "Inter", 8.5, True, C_GREEN)]},
            {
                "space_before": 38000,
                "runs": [
                    (
                        "W przeciwieństwie do SWEET, MGSW chroni kod wyłącznie po stronie generatora — weryfikator pozostaje lekki, natychmiastowy i nie wymaga modelu językowego.",
                        "Inter",
                        8.9,
                        False,
                        C_BODY_LIGHT,
                    )
                ],
            },
            {"space_before": 95000, "runs": [("2. Eliminacja szumu ogona słownika (Tail-Free Boost)", "Inter", 8.5, True, C_GREEN)]},
            {
                "space_before": 38000,
                "runs": [
                    (
                        "Zamiast podbijać 75 968 losowych tokenów, MGSW wzmacnia średnio tylko 1.5–2.1 wiarygodnego synonimu w oknie luki τ_gap, chroniąc jądro top-p.",
                        "Inter",
                        8.9,
                        False,
                        C_BODY_LIGHT,
                    )
                ],
            },
            {"space_before": 95000, "runs": [("3. Dwustronna bramka luki zamiast jednego progu", "Inter", 8.5, True, C_BLUE)]},
            {
                "space_before": 38000,
                "runs": [
                    (
                        "Oprócz ochrony czerwonych kroków składniowych (Protected Red), MGSW wyłącza też zbędną ingerencję, gdy zielony lider sam wygrywa (Free Green) — bez dotrenowywania RL.",
                        "Inter",
                        8.9,
                        False,
                        C_BODY_LIGHT,
                    )
                ],
            },
        ],
    )

    # =========================================================================
    # SLAJD D: Krok 12 — Wyniki globalne i Front Pareto (N = 100)
    # =========================================================================
    sl_d = create_base_slide(
        "Krok 12: Porównanie globalne — Front Pareto (N = 100)",
        "Zestawienie jakości językowej (Perplexity) oraz wykrywalności (z-score / TPR) dla 700 generacji.",
    )
    add_two_col_text_and_chart(
        sl_d,
        [
            {"space_before": 0, "runs": [("Dominacja MGSW na froncie Pareto", "Inter", 13.0, True, C_WHITE)]},
            {"space_before": 38100, "runs": [("eksperyment_krok12_porownanie_pelne.csv • N = 100", "JetBrains Mono", 8.0, False, C_BLUE)]},
            {"space_before": 100000, "runs": [("Wariant ostrożny: MGSW (gap ≤ 1.6)", "Inter", 8.5, True, C_GREEN)]},
            {
                "space_before": 38000,
                "runs": [
                    (
                        "Osiąga wyższy średni z-score (4.72 vs 4.44) oraz wyższe TPR w tekście (89.3% vs 86.7%) niż KGW δ = 1.5, przy niemal zerowym wzroście Perplexity: +0.8% (PPL = 2.90 wobec bazy 2.88!).",
                        "Inter",
                        8.9,
                        False,
                        C_BODY_LIGHT,
                    )
                ],
            },
            {"space_before": 95000, "runs": [("Punkt optymalny: MGSW (gap ≤ 2.2) vs KGW (δ = 2.5)", "Inter", 8.5, True, C_GREEN)]},
            {
                "space_before": 38000,
                "runs": [
                    (
                        "Zapewnia identyczną wykrywalność w języku naturalnym co KGW δ = 2.5 (TPR_tekst = 98.7%, średni z = 5.74), redukując przyrost Perplexity ponad 3-krotnie: z +43.0% (4.12) do +13.7% (3.28)!",
                        "Inter",
                        8.9,
                        False,
                        C_BODY_LIGHT,
                    )
                ],
            },
            {"space_before": 95000, "runs": [("Wariant wzmocniony: MGSW (gap ≤ 2.6)", "Inter", 8.5, True, C_BLUE)]},
            {
                "space_before": 38000,
                "runs": [
                    (
                        "Zbliża średni z-score do 6.56 (TPR_tekst = 98.7%) pod kątem odporności na silne ataki, wciąż oszczędzając ponad jedną trzecią kary PPL (+27.1% vs +43.0%).",
                        "Inter",
                        8.9,
                        False,
                        C_BODY_LIGHT,
                    )
                ],
            },
        ],
        "charts/chart_krok12_pareto.png",
        "Krzywa Pareto (N = 100): każdy wariant MGSW uzyskuje wyższą jakość (niższe PPL) od odpowiadającego mu wariantu KGW.",
    )

    # =========================================================================
    # SLAJD E: Krok 12 — Ochrona Perplexity w 4 kategoriach entropii (N = 100)
    # =========================================================================
    sl_e = create_base_slide(
        "Krok 12: Ochrona jakości tekstu (PPL) wg kategorii entropii",
        "Porównanie Perplexity czystego modelu, autorskiego MGSW (gap ≤ 2.2) oraz KGW (δ = 2.5) na 100 pytaniach.",
    )
    add_two_col_text_and_chart(
        sl_e,
        [
            {"space_before": 0, "runs": [("Jakość w przekroju zadań", "Inter", 13.0, True, C_WHITE)]},
            {"space_before": 38100, "runs": [("4 × 25 promptów • PPL niższe = wyższa płynność", "JetBrains Mono", 8.0, False, C_BLUE)]},
            {"space_before": 100000, "runs": [("Ochrona kodu Pythona (Very Low Entropy)", "Inter", 8.5, True, C_GREEN)]},
            {
                "space_before": 38000,
                "runs": [
                    (
                        "KGW (δ = 2.5) podnosi PPL kodu z 1.44 do 1.92 (+33%), psując instrukcje. MGSW (gap ≤ 2.2) utrzymuje PPL = 1.54 (a dla gap ≤ 1.6 aż 1.46 — praktycznie identycznie z czystym modelem).",
                        "Inter",
                        8.9,
                        False,
                        C_BODY_LIGHT,
                    )
                ],
            },
            {"space_before": 95000, "runs": [("Fakty i wyjaśnienia (Low & Medium-High Entropy)", "Inter", 8.5, True, C_GREEN)]},
            {
                "space_before": 38000,
                "runs": [
                    (
                        "W obu kategoriach MGSW (gap ≤ 2.2) osiąga 100% wykrywalności (z = 6.25 oraz z = 7.27), obniżając PPL z 4.16 do 3.37 (Fakty) oraz z 5.03 do 3.79 (ELI5).",
                        "Inter",
                        8.9,
                        False,
                        C_BODY_LIGHT,
                    )
                ],
            },
            {"space_before": 95000, "runs": [("Twórcze pisanie (High Entropy)", "Inter", 8.5, True, C_BLUE)]},
            {
                "space_before": 38000,
                "runs": [
                    (
                        "Dzięki odcięciu niepasujących słów z ogona słownika PPL spada z 5.38 (w KGW) do 4.41 (w MGSW) przy wysokim z-score = 6.94.",
                        "Inter",
                        8.9,
                        False,
                        C_BODY_LIGHT,
                    )
                ],
            },
        ],
        "charts/chart_krok12_ppl_categories.png",
        "Średnie warunkowe Perplexity (PPL) odpowiedzi w podziale na 4 kategorie entropii (N = 100 promptów).",
    )

    # =========================================================================
    # SLAJD F: Krok 12 — Diagnostyka wewnętrzna 3 stref MGSW (N = 100)
    # =========================================================================
    sl_f = create_base_slide(
        "Krok 12: Empiryczna diagnostyka 3 stref decyzyjnych MGSW",
        "Jak często algorytm MGSW (gap ≤ 2.2) wstrzymuje ingerencję, a ile tokenów modyfikuje w pojedynku?",
    )
    add_two_col_text_and_chart(
        sl_f,
        [
            {"space_before": 0, "runs": [("Samoczynna adaptacja do entropii", "Inter", 13.0, True, C_WHITE)]},
            {"space_before": 38100, "runs": [("get_mgsw_diagnostics() • N = 100 promptów", "JetBrains Mono", 8.0, False, C_BLUE)]},
            {"space_before": 100000, "runs": [("Kod źródłowy MBPP: 79.3% kroków bez ingerencji!", "Inter", 8.5, True, C_GREEN)]},
            {
                "space_before": 38000,
                "runs": [
                    (
                        "W kodzie Pythona 38.3% kroków wpada do strefy Protected Red (ochrona składni), a 41.0% do Free Green. MGSW modyfikuje logity tylko w 20.7% kroków (średnio 0.33 tokena na krok!).",
                        "Inter",
                        8.9,
                        False,
                        C_BODY_LIGHT,
                    )
                ],
            },
            {"space_before": 95000, "runs": [("Język naturalny: precyzyjny wybór synonimów", "Inter", 8.5, True, C_BLUE)]},
            {
                "space_before": 38000,
                "runs": [
                    (
                        "W kategoriach Fakty, ELI5 i Kreatywne udział strefy pojedynku (Competitive Duel) rośnie naturalnie do 54.9%–62.4%, zapewniając 96%–100% wykrywalności.",
                        "Inter",
                        8.9,
                        False,
                        C_BODY_LIGHT,
                    )
                ],
            },
            {"space_before": 95000, "runs": [("Skala selektywności wobec słownika (151 936 słów)", "Inter", 8.5, True, C_MUTED)]},
            {
                "space_before": 38000,
                "runs": [
                    (
                        "Nawet w tekstach najbardziej kreatywnych bonus otrzymuje średnio tylko 2.07 tokena na krok — wobec stałego podbijania 75 968 tokenów w metodzie Kirchenbauera.",
                        "Inter",
                        8.9,
                        False,
                        C_BODY,
                    )
                ],
            },
        ],
        "charts/chart_krok12_mgsw_zones.png",
        "Procentowy rozkład kroków generacji pomiędzy 3 strefy algorytmu MGSW (gap ≤ 2.2) dla N = 100 odpowiedzi.",
    )

    # =========================================================================
    # SLAJD G: Krok 12 — Porównanie odporności na ataki: MGSW vs KGW (N = 100)
    # =========================================================================
    sl_g = create_base_slide(
        "Krok 12: Odporność na ataki — MGSW kontra Kirchenbauer",
        "Porównanie trwałości sygnatury przy edycjach leksykalnych (10%–50%) oraz parafrazie LLM (N = 100).",
    )
    add_two_col_text_and_chart(
        sl_g,
        [
            {"space_before": 0, "runs": [("Trwałość sygnatury po modyfikacjach", "Inter", 13.0, True, C_WHITE)]},
            {"space_before": 38100, "runs": [("eksperyment_krok12_ataki_mgsw.csv • N = 100", "JetBrains Mono", 8.0, False, C_BLUE)]},
            {"space_before": 100000, "runs": [("Równorzędna odporność przy wyższej jakości tekstu", "Inter", 8.5, True, C_GREEN)]},
            {
                "space_before": 38000,
                "runs": [
                    (
                        "Wariant MGSW (gap ≤ 2.6, PPL = 3.66) pokrywa się z krzywymi zaniku bazowego KGW (δ = 2.5, PPL = 4.12): przy 20% usunięć oba utrzymują z ≈ 4.5 i TPR = 67%.",
                        "Inter",
                        8.9,
                        False,
                        C_BODY_LIGHT,
                    )
                ],
            },
            {"space_before": 95000, "runs": [("Przewaga przy 30% usunięć i 20% Swap/Insert", "Inter", 8.5, True, C_BLUE)]},
            {
                "space_before": 38000,
                "runs": [
                    (
                        "Dla 30% usunięć słów MGSW (gap ≤ 2.6) zachowuje TPR = 52% (wobec 49% dla KGW), a dla 20% zamiany szyku i wtrąceń osiąga TPR = 61% (wobec 56% dla KGW).",
                        "Inter",
                        8.9,
                        False,
                        C_BODY_LIGHT,
                    )
                ],
            },
            {"space_before": 95000, "runs": [("Wspólne ograniczenie: Parafraza LLM (100%)", "Inter", 8.5, True, C_RED)]},
            {
                "space_before": 38000,
                "runs": [
                    (
                        "Ponieważ obie metody korzystają z tego samego haszowania bigramowego (h = 1) pod ślepy detektor, pełna parafraza LLM redukuje z-score poniżej 1.0 w obu podejściach.",
                        "Inter",
                        8.9,
                        False,
                        C_BODY_LIGHT,
                    )
                ],
            },
        ],
        "charts/chart_krok12_attacks_cmp.png",
        "Porównanie krzywych degradacji z-score dla metody autorskiej MGSW (linie ciągłe) i bazowej KGW (linie przerywane).",
    )


def main():
    os.makedirs("charts", exist_ok=True)
    ref_prs = Presentation("etap1_2_aktualny.pptx")
    bg_blob = ref_prs.slides[0].shapes[0].image.blob
    bg_path = "charts/template_bg_etap3.png"
    with open(bg_path, "wb") as f:
        f.write(bg_blob)

    # -------------------------------------------------------------------------
    # 1. Plik zawierający wyłącznie slajdy Etapu 3 (Slajd tytułowy + 7 slajdów)
    # -------------------------------------------------------------------------
    prs_s3 = Presentation("etap1_2_aktualny.pptx")
    s3_shapes = prs_s3.slides[2].shapes
    s4_shapes = prs_s3.slides[3].shapes
    s5_term = prs_s3.slides[4].shapes[3]

    # Aktualizacja slajdu tytułowego pod Etap III
    prs_s3.slides[0].shapes[4].text_frame.paragraphs[0].runs[0].text = (
        "Etap III: Autorska metoda Selektywnego Znakowania Minimalnej Ingerencji (MGSW) — projekt, innowacyjność i walidacja (N = 100)"
    )
    prs_s3.slides[0].shapes[5].shapes[2].text_frame.paragraphs[1].runs[0].text = (
        "Realizacja Fazy III (Rozwiązanie autorskie MGSW oraz walidacja porównawcza)"
    )

    # Dodajemy 7 nowych slajdów Etapu 3 na koniec, a następnie usuwamy stare slajdy 2..12 (indeksy 1..11)
    append_stage3_slides(prs_s3, bg_path, s3_shapes, s4_shapes, s5_term)
    for idx in range(11, 0, -1):
        delete_slide(prs_s3, idx)

    out_s3 = "Prezentacja_Etap_3_Watermark_LLM.pptx"
    prs_s3.save(out_s3)
    print(f"Zapisano sam Etap 3 ({len(prs_s3.slides)} slajdów): {out_s3}")

    # -------------------------------------------------------------------------
    # 2. Plik pełny (Slajdy 1–11 z linku użytkownika + 7 slajdów Etapu 3 = 18 slajdów)
    # -------------------------------------------------------------------------
    prs_full = Presentation("etap1_2_aktualny.pptx")
    f_s3_shapes = prs_full.slides[2].shapes
    f_s4_shapes = prs_full.slides[3].shapes
    f_s5_term = prs_full.slides[4].shapes[3]

    prs_full.slides[0].shapes[4].text_frame.paragraphs[0].runs[0].text = (
        "Etap I–III: Dobór zbioru danych (N=100), system bazowy, odporność na ataki oraz autorska metoda MGSW"
    )
    prs_full.slides[0].shapes[5].shapes[2].text_frame.paragraphs[1].runs[0].text = (
        "Pełna realizacja Fazy I, II oraz III (N = 100 promptów)"
    )

    # Usuwamy stary Slajd 12 ("Podsumowanie Etapu II oraz kierunki rozwoju") i dokładamy 7 slajdów Etapu 3
    delete_slide(prs_full, 11)
    append_stage3_slides(prs_full, bg_path, f_s3_shapes, f_s4_shapes, f_s5_term)

    out_full = "Prezentacja_Pelna_Etap_1_2_3.pptx"
    prs_full.save(out_full)
    print(f"Zapisano pełną połączoną prezentację ({len(prs_full.slides)} slajdów): {out_full}")


if __name__ == "__main__":
    main()
