# Znakowanie wodne tekstu w modelach LLM

Projekt: *Studio Projektowe 1 — Znakowanie Wodne Danych Tekstowych w Modelach LLM (Text Fingerprinting)*.
Model docelowy: `Qwen/Qwen2.5-1.5B-Instruct`. Zawiera implementację metody Kirchenbauera et al. (2023)
oraz autorskiej metody **MGSW** (*Margin-Guided Selective Watermarking*).

## Struktura repozytorium

| Ścieżka | Zawartość |
| :--- | :--- |
| `logits_processor.py` | Entropia (Shannon, Spike), generator zielonej listy, procesor KGW (Kroki 4–5) |
| `watermark_detector.py` | Ślepy detektor statystyczny: z-score, p-value (Krok 6) |
| `watermark_pipeline.py` | Potok generacja → detekcja → Perplexity (Kroki 7–8) |
| `watermark_attacks.py` | Ataki: usuwanie, podmiana, zamiana szyku, parafraza LLM (Krok 9) |
| `mgsw_watermark.py` | Autorska metoda MGSW (Kroki 10–11) |
| `prepare_dataset.py` | Budowa zbioru 100 promptów (Krok 3) |
| `run_full_100_experiments.py` | Eksperymenty Kroków 5–9 na 100 promptach |
| `run_krok12_experiments.py` | Walidacja MGSW vs KGW (Krok 12) |
| `generate_charts_krok4_9.py`, `generate_krok12_charts.py` | Wykresy do wyników |
| `app.py` | Demonstrator w Streamlit (Krok 13) |
| `test_jupytet.ipynb` | Notatnik z krokami eksperymentu |
| `data/` | Zbiór promptów i odpowiedzi bazowe |
| `results/` | Wyniki eksperymentów (CSV/JSON) |
| `charts/` | Wygenerowane wykresy |
| `artykul_latex/` | Artykuł w LaTeX (źródła, rysunki, PDF) |

## Uruchomienie

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Wszystkie skrypty uruchamiaj z katalogu głównego repozytorium:

```bash
python run_krok12_experiments.py     # eksperymenty Kroku 12 (długie, ok. 30 min na Apple M2)
python generate_krok12_charts.py     # wykresy
streamlit run app.py                 # demonstrator, http://localhost:8501
```

Artykuł: `cd artykul_latex && tectonic artykul_watermark_llm.tex` (albo Overleaf).
