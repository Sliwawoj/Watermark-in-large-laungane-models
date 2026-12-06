import html
import math
import torch
import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer

from watermark_pipeline import WatermarkPipeline
from watermark_detector import KirchenbauerWatermarkDetector
from watermark_attacks import (
    word_deletion_attack,
    word_substitution_attack,
    word_swap_insertion_attack,
    llm_paraphrase_attack,
)

st.set_page_config(
    page_title="Watermark LLM — Demonstrator",
    page_icon="💧",
    layout="wide",
)

# Stylistyka spójna z prezentacją: ciemne tło z subtelną kratą, karty #1A1A1E z niebieskim paskiem #3B82F6
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Ciemne tło z delikatną kratą jak na slajdzie tytułowym */
    .stApp {
        background-color: #09090B;
        background-image:
            linear-gradient(to right, rgba(255, 255, 255, 0.038) 1px, transparent 1px),
            linear-gradient(to bottom, rgba(255, 255, 255, 0.038) 1px, transparent 1px);
        background-size: 38px 38px;
    }

    section[data-testid="stSidebar"] {
        background-color: #111114 !important;
        border-right: 1px solid #26262A;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    .block-container {
        padding-top: 2.2rem !important;
    }

    /* Nagłówek w stylu prezentacji */
    .hero-box {
        text-align: center;
        padding: 1.1rem 1rem 0.8rem 1rem;
        margin-bottom: 0.8rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #FFFFFF;
        letter-spacing: -0.02em;
        margin: 0.35rem 0 0.55rem 0;
    }
    .hero-divider {
        width: 68px;
        height: 2.5px;
        background-color: #3B82F6;
        margin: 0 auto 0.65rem auto;
        border-radius: 2px;
    }
    .hero-subtitle {
        font-size: 0.94rem;
        color: #A3A3A3;
        margin-bottom: 0.3rem;
    }
    .hero-mono {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: #3B82F6;
    }

    /* Karty w stylu slajdów (#1C1C20 + niebieski pasek akcentowy) */
    .agy-card {
        background-color: rgba(28, 28, 32, 0.92);
        border: 1px solid #2C2C32;
        border-top: 2.5px solid #3B82F6;
        border-radius: 6px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.9rem;
    }
    .agy-card-left {
        background-color: rgba(28, 28, 32, 0.92);
        border: 1px solid #2C2C32;
        border-left: 3.5px solid #3B82F6;
        border-radius: 6px;
        padding: 0.85rem 1.1rem;
        margin-bottom: 0.9rem;
    }
    .metric-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #A3A3A3;
        margin-bottom: 0.25rem;
    }
    .metric-value {
        font-size: 1.32rem;
        font-weight: 700;
        color: #FFFFFF;
        white-space: nowrap;
    }
    .metric-sub {
        font-size: 0.78rem;
        color: #8E8E93;
        margin-top: 0.15rem;
    }

    /* Podświetlanie tokenów Green / Red */
    .token-box {
        background-color: rgba(18, 18, 21, 0.95);
        border: 1px solid #2C2C32;
        border-radius: 6px;
        padding: 1rem 1.15rem;
        line-height: 1.85;
        font-size: 0.93rem;
        color: #E4E4E7;
        font-family: 'Inter', sans-serif;
    }
    .tok-green {
        background-color: rgba(16, 185, 129, 0.20);
        border-bottom: 1.5px solid rgba(16, 185, 129, 0.65);
        color: #D1FAE5;
        padding: 1px 2px;
        border-radius: 3px;
    }
    .tok-red {
        background-color: rgba(239, 68, 68, 0.15);
        border-bottom: 1.5px solid rgba(239, 68, 68, 0.50);
        color: #FEE2E2;
        padding: 1px 2px;
        border-radius: 3px;
    }
    .tok-ctx {
        background-color: rgba(163, 163, 163, 0.14);
        color: #A3A3A3;
        padding: 1px 3px;
        border-radius: 3px;
    }

    /* Zakładki */
    button[data-baseweb="tab"] {
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
HASH_KEY = 15485863
GAMMA = 0.5
Z_THRESHOLD = 4.0

EXAMPLE_PROMPTS = {
    "ELI5 (Medium-High Entropy): Dlaczego niebo zmienia kolor?": (
        "You are a helpful assistant explaining concepts clearly and engagingly.",
        "Explain like I'm five: why is the sky blue during the day, but turns red and orange at sunset?",
    ),
    "Kreatywne (High Entropy): Krótkie opowiadanie Sci-Fi": (
        "You are a creative writer.",
        "Write a short, vivid science-fiction paragraph about an astronaut discovering an ancient library on Mars.",
    ),
    "Fakty (Low Entropy): Akcje zwykłe a uprzywilejowane": (
        "You are a concise financial and scientific expert.",
        "What is the main difference between common stock and preferred stock in corporate finance?",
    ),
    "Kod Python (Very Low Entropy): Sprawdzenie trójkąta": (
        "You are an expert Python programmer.",
        "Write a clean Python function `is_valid_triangle(a, b, c)` with a docstring that checks if three side lengths can form a valid triangle.",
    ),
    "Własne pytanie (wpisz poniżej)": (
        "You are a helpful assistant.",
        "",
    ),
}


@st.cache_resource(show_spinner="Ładowanie modelu Qwen/Qwen2.5-1.5B-Instruct do pamięci...")
def load_pipeline() -> WatermarkPipeline:
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    return WatermarkPipeline(
        model=model,
        tokenizer=tokenizer,
        device=device,
        gamma=GAMMA,
        delta=2.5,
        hash_key=HASH_KEY,
        z_threshold=Z_THRESHOLD,
    )


def format_token_html(text: str, detector: KirchenbauerWatermarkDetector) -> str:
    if not text or not text.strip():
        return ""
    token_ids = detector.tokenizer(text, add_special_tokens=False)["input_ids"]
    if not token_ids:
        return html.escape(text)

    det = detector.detect_tokens(token_ids)
    first_tok = html.escape(detector.tokenizer.decode([token_ids[0]])).replace("\n", "<br>")
    parts = [f'<span class="tok-ctx" title="Pierwszy token (kontekst ziarna)">{first_tok}</span>']

    for flag in det["token_flags"]:
        raw_s = flag["token_str"]
        esc = html.escape(raw_s).replace("\n", "<br>")
        cls = "tok-green" if flag["is_green"] else "tok-red"
        parts.append(f'<span class="{cls}">{esc}</span>')
    return f'<div class="token-box">{"".join(parts)}</div>'


def render_metrics_row(
    z_score: float,
    p_value: float,
    green_frac: float,
    num_scored: int,
    ppl: float = None,
    compact: bool = False,
):
    is_wm = z_score >= Z_THRESHOLD
    verdict_txt = "WYKRYTO ZNAK" if is_wm else "BRAK ZNAKU"
    verdict_col = "#10B981" if is_wm else "#EF4444"

    if compact and ppl is not None:
        r1 = st.columns(2)
        r2 = st.columns(2)
        cols = [r1[0], r1[1], r2[0], r2[1]]
    else:
        cols = st.columns(4 if ppl is not None else 3)
    with cols[0]:
        st.markdown(
            f"""<div class="agy-card" style="border-top-color: {verdict_col};">
                <div class="metric-label">Werdykt detektora</div>
                <div class="metric-value" style="color: {verdict_col}; font-size: 1.22rem;">{verdict_txt}</div>
                <div class="metric-sub">Próg: z ≥ {Z_THRESHOLD:.1f} ({num_scored} tok.)</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with cols[1]:
        st.markdown(
            f"""<div class="agy-card">
                <div class="metric-label">Statystyka z-score</div>
                <div class="metric-value">{z_score:.2f}</div>
                <div class="metric-sub">p-value: {p_value:.2e}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with cols[2]:
        st.markdown(
            f"""<div class="agy-card">
                <div class="metric-label">Zielone tokeny</div>
                <div class="metric-value">{green_frac * 100:.1f}%</div>
                <div class="metric-sub">Oczekiwane losowo: 50.0%</div>
            </div>""",
            unsafe_allow_html=True,
        )
    if ppl is not None:
        with cols[3]:
            st.markdown(
                f"""<div class="agy-card">
                    <div class="metric-label">Jakość (Perplexity)</div>
                    <div class="metric-value">{ppl:.2f}</div>
                    <div class="metric-sub">Niższe PPL = wyższa płynność</div>
                </div>""",
                unsafe_allow_html=True,
            )


# --- NAGŁÓWEK Z IKONĄ 3 WĘZŁÓW (JAK W PREZENTACJI) ---
st.markdown(
    """
    <div class="hero-box">
        <svg width="34" height="32" viewBox="0 0 34 32" fill="none" xmlns="http://www.w3.org/2000/svg">
            <line x1="9" y1="12" x2="24" y2="7" stroke="#52525B" stroke-width="1.6"/>
            <line x1="9" y1="12" x2="23" y2="23" stroke="#52525B" stroke-width="1.6"/>
            <line x1="24" y1="7" x2="23" y2="23" stroke="#52525B" stroke-width="1.6"/>
            <circle cx="9" cy="12" r="4.2" fill="#3B82F6"/>
            <circle cx="24" cy="7" r="3.2" fill="#A3A3A3"/>
            <circle cx="23" cy="23" r="5.0" fill="#FFFFFF"/>
        </svg>
        <div class="hero-title">Znakowanie wodne modeli generatywnych (LLM)</div>
        <div class="hero-divider"></div>
        <div class="hero-subtitle">Interaktywny demonstrator generacji, autorskiej metody MGSW oraz detekcji statystycznej</div>
        <div class="hero-mono">Model: Qwen/Qwen2.5-1.5B-Instruct &nbsp;•&nbsp; γ = 0.5 &nbsp;•&nbsp; Próg z ≥ 4.0</div>
    </div>
    """,
    unsafe_allow_html=True,
)

pipeline = load_pipeline()

if "detector_text" not in st.session_state:
    st.session_state["detector_text"] = ""
if "last_gen_result" not in st.session_state:
    st.session_state["last_gen_result"] = None

# --- PASEK BOCZNY (SIDEBAR) ---
with st.sidebar:
    st.markdown("### Ustawienia generacji")
    gen_mode = st.radio(
        "Wybierz metodę:",
        options=[
            "Autorski MGSW (Minimalna Ingerencja)",
            "Bazowy Kirchenbauer (KGW)",
            "Brak znaku wodnego (δ = 0.0)",
            "Porównaj obok siebie: MGSW vs KGW",
        ],
        index=0,
    )

    mgsw_gap = 2.2
    kgw_delta = 2.5

    if "MGSW" in gen_mode:
        mgsw_gap = st.slider(
            "Próg luki max_gap (MGSW):",
            min_value=1.0,
            max_value=3.2,
            value=2.2,
            step=0.2,
            help="Maksymalna strata logitowa zielonego synonimu do czerwonego lidera. Powyżej tego progu (np. składnia kodu) ingerencja jest wyłączana.",
        )

    if "Kirchenbauer" in gen_mode or "Porównaj" in gen_mode:
        kgw_delta = st.slider(
            "Siła biasu δ (Kirchenbauer):",
            min_value=0.5,
            max_value=4.5,
            value=2.5,
            step=0.5,
            help="Stały bonus dodawany do wszystkich ~76 000 tokenów z zielonej listy.",
        )

    max_tokens = st.slider(
        "Maks. długość odpowiedzi (tokeny):",
        min_value=90,
        max_value=200,
        value=150,
        step=10,
    )

    st.markdown("---")
    st.markdown(
        f"""<div class="agy-card-left">
            <div class="metric-label" style="color:#3B82F6;">Konfiguracja detektora</div>
            <div style="font-size:0.83rem; color:#D4D4D4; line-height:1.6;">
                • <b>Klucz PRNG:</b> <code>{HASH_KEY}</code><br>
                • <b>Podział słownika:</b> <code>γ = {GAMMA}</code><br>
                • <b>Próg alarmowy:</b> <code>z ≥ {Z_THRESHOLD}</code><br>
                • <b>Urządzenie:</b> <code>{pipeline.device.upper()}</code>
            </div>
        </div>""",
        unsafe_allow_html=True,
    )


# --- GŁÓWNE ZAKŁADKI ---
tab_gen, tab_det = st.tabs(["1. Generowanie ze znakiem wodnym", "2. Detektor i test ataków"])

with tab_gen:
    preset_key = st.selectbox("Wczytaj gotowy przykład testowy:", list(EXAMPLE_PROMPTS.keys()), index=0)
    sys_prompt_default, user_q_default = EXAMPLE_PROMPTS[preset_key]

    user_prompt = st.text_area(
        "Prompt / pytanie do modelu:",
        value=user_q_default,
        height=95,
        placeholder="Wpisz pytanie po angielsku lub po polsku...",
    )

    run_btn = st.button("Generuj odpowiedź", type="primary", use_container_width=True)

    if run_btn:
        if not user_prompt.strip():
            st.warning("Wpisz treść pytania przed uruchomieniem generacji.")
        else:
            min_toks = min(100, max_tokens - 10)
            pipeline.mgsw_processor.max_gap_threshold = mgsw_gap
            pipeline.mgsw_processor.free_green_margin = mgsw_gap

            if gen_mode == "Porównaj obok siebie: MGSW vs KGW":
                with st.spinner("Generowanie porównawcze (Autorski MGSW oraz Bazowy Kirchenbauer)..."):
                    res_mgsw = pipeline.generate_and_evaluate(
                        system_prompt=sys_prompt_default,
                        user_question=user_prompt,
                        method_override="mgsw",
                        delta_override=3.0,
                        min_new_tokens=min_toks,
                        max_new_tokens=max_tokens,
                    )
                    res_kgw = pipeline.generate_and_evaluate(
                        system_prompt=sys_prompt_default,
                        user_question=user_prompt,
                        method_override="kirchenbauer",
                        delta_override=kgw_delta,
                        min_new_tokens=min_toks,
                        max_new_tokens=max_tokens,
                    )
                st.session_state["last_gen_result"] = ("compare", res_mgsw, res_kgw)
                st.session_state["detector_text"] = res_mgsw["response"]
            else:
                with st.spinner("Generowanie odpowiedzi i obliczanie metryk..."):
                    if "MGSW" in gen_mode:
                        res = pipeline.generate_and_evaluate(
                            system_prompt=sys_prompt_default,
                            user_question=user_prompt,
                            method_override="mgsw",
                            delta_override=3.0,
                            min_new_tokens=min_toks,
                            max_new_tokens=max_tokens,
                        )
                    elif "Brak" in gen_mode:
                        res = pipeline.generate_and_evaluate(
                            system_prompt=sys_prompt_default,
                            user_question=user_prompt,
                            method_override="kirchenbauer",
                            delta_override=0.0,
                            min_new_tokens=min_toks,
                            max_new_tokens=max_tokens,
                        )
                    else:
                        res = pipeline.generate_and_evaluate(
                            system_prompt=sys_prompt_default,
                            user_question=user_prompt,
                            method_override="kirchenbauer",
                            delta_override=kgw_delta,
                            min_new_tokens=min_toks,
                            max_new_tokens=max_tokens,
                        )
                st.session_state["last_gen_result"] = ("single", res)
                st.session_state["detector_text"] = res["response"]

    if st.session_state["last_gen_result"] is not None:
        saved = st.session_state["last_gen_result"]
        st.markdown("---")

        if saved[0] == "single":
            res = saved[1]
            render_metrics_row(
                z_score=res["z_score"],
                p_value=res["p_value"],
                green_frac=res["green_fraction"],
                num_scored=res["num_tokens_scored"],
                ppl=res["perplexity"],
            )

            if "mgsw_diagnostics" in res:
                d = res["mgsw_diagnostics"]
                st.markdown(
                    f"""<div class="agy-card-left">
                        <span style="font-family:'JetBrains Mono',monospace; color:#3B82F6; font-size:0.82rem;">[DIAGNOSTYKA MGSW]</span>
                        <span style="font-size:0.87rem; color:#D4D4D4; margin-left:0.5rem;">
                            Brak ingerencji w <b>{d['zero_intervention_ratio']*100:.1f}%</b> kroków
                            (ochrona kodu/faktów: <b>{d['protected_red_ratio']*100:.1f}%</b>, darmowe zielone: <b>{d['free_green_ratio']*100:.1f}%</b>)
                            &nbsp;|&nbsp; Średnio podbito tylko <b>{d['mean_boosted_tokens']:.1f}</b> synonimy na krok.
                        </span>
                    </div>""",
                    unsafe_allow_html=True,
                )

            st.markdown(
                "**Podgląd wygenerowanych tokenów** "
                "(<span class='tok-green'>zielona lista</span> / <span class='tok-red'>czerwona lista</span>):",
                unsafe_allow_html=True,
            )
            st.markdown(format_token_html(res["response"], pipeline.detector), unsafe_allow_html=True)
            st.caption("Wygenerowany tekst został automatycznie skopiowany do Zakładki 2 (Detektor i test ataków).")

        else:
            _, res_m, res_k = saved
            col_l, col_r = st.columns(2)
            with col_l:
                st.markdown(f"#### Autorski MGSW (`max_gap = {mgsw_gap}`)")
                render_metrics_row(
                    res_m["z_score"],
                    res_m["p_value"],
                    res_m["green_fraction"],
                    res_m["num_tokens_scored"],
                    res_m["perplexity"],
                    compact=True,
                )
                d = res_m["mgsw_diagnostics"]
                st.caption(
                    f"Brak ingerencji w {d['zero_intervention_ratio']*100:.0f}% kroków | Śr. podbite tokeny: {d['mean_boosted_tokens']:.1f}"
                )
                st.markdown(format_token_html(res_m["response"], pipeline.detector), unsafe_allow_html=True)

            with col_r:
                st.markdown(f"#### Bazowy Kirchenbauer (`δ = {kgw_delta}`)")
                render_metrics_row(
                    res_k["z_score"],
                    res_k["p_value"],
                    res_k["green_fraction"],
                    res_k["num_tokens_scored"],
                    res_k["perplexity"],
                    compact=True,
                )
                st.caption("Stały bonus nałożony na ~75 968 zielonych tokenów w każdym kroku")
                st.markdown(format_token_html(res_k["response"], pipeline.detector), unsafe_allow_html=True)


with tab_det:
    st.markdown(
        "Wklej dowolny tekst poniżej (lub użyj ostatniej wygenerowanej odpowiedzi z Zakładki 1). "
        "Detektor działa **bez dostępu do wag modelu LLM** — używa wyłącznie tekstu i tajnego klucza."
    )

    input_text = st.text_area(
        "Tekst do zbadania:",
        value=st.session_state["detector_text"],
        height=145,
        placeholder="Wklej tutaj tekst wygenerowany przez model lub napisany przez człowieka...",
    )

    col_a1, col_a2 = st.columns([2, 1])
    with col_a1:
        attack_choice = st.selectbox(
            "Opcjonalna symulacja ataku przed detekcją:",
            [
                "Brak ataku (badaj oryginalny tekst)",
                "Usunięcie słów (Word Deletion)",
                "Podmiana słów na synonimy (Word Substitution)",
                "Przestawienie i wtrącenie słów (Swap & Insert)",
                "Parafraza LLM (przepisanie przez czysty model)",
            ],
        )
    with col_a2:
        if "Brak" in attack_choice or "Parafraza" in attack_choice:
            attack_pct = 0
            st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
            st.caption("Intensywność: nie dotyczy" if "Brak" in attack_choice else "Intensywność: 100% przepisania LLM")
        else:
            attack_pct = st.slider("Intensywność ataku (% słów):", min_value=10, max_value=50, value=20, step=10)

    det_btn = st.button("Wykryj znak wodny", type="primary", use_container_width=True)

    if det_btn:
        if not input_text.strip():
            st.warning("Wklej tekst do pola powyżej, aby uruchomić detektor.")
        else:
            evaluated_text = input_text.strip()
            ratio = attack_pct / 100.0

            if "Usunięcie" in attack_choice:
                evaluated_text = word_deletion_attack(evaluated_text, ratio=ratio, seed=42)
            elif "Podmiana" in attack_choice:
                evaluated_text = word_substitution_attack(evaluated_text, ratio=ratio, seed=42)
            elif "Przestawienie" in attack_choice:
                evaluated_text = word_swap_insertion_attack(evaluated_text, ratio=ratio, seed=42)
            elif "Parafraza" in attack_choice:
                with st.spinner("Przepisywanie tekstu przez czysty model LLM (parafraza)..."):
                    evaluated_text = llm_paraphrase_attack(
                        text=evaluated_text,
                        model=pipeline.model,
                        tokenizer=pipeline.tokenizer,
                        device=pipeline.device,
                        seed=42,
                    )

            det_res = pipeline.detector.detect_text(evaluated_text)
            n_tok = det_res["num_tokens_scored"]

            st.markdown("---")
            if n_tok < 25:
                max_z = math.sqrt(max(n_tok, 1))
                st.warning(
                    f"Uwaga: badany tekst jest bardzo krótki ({n_tok} ocenianych tokenów). "
                    f"Maksymalny teoretyczny z-score przy 100% zielonych słów wynosi tu z_max = √{n_tok} = {max_z:.2f}. "
                    "Do wiarygodnej weryfikacji zalecane jest min. 50–60 tokenów."
                )

            render_metrics_row(
                z_score=det_res["z_score"],
                p_value=det_res["p_value"],
                green_frac=det_res["green_fraction"],
                num_scored=n_tok,
                ppl=None,
            )

            if "Brak" not in attack_choice:
                st.markdown("**Tekst po zastosowaniu ataku (podświetlenie detektora):**")
            else:
                st.markdown("**Analiza token po tokenie:**")

            st.markdown(format_token_html(evaluated_text, pipeline.detector), unsafe_allow_html=True)
