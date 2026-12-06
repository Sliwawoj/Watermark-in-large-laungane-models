import json
import random
import re
import pandas as pd
import requests

RANDOM_SEED = 42
SAMPLES_PER_CATEGORY = 25

WATERBENCH_BASE = "https://raw.githubusercontent.com/THU-KEG/WaterBench/main/data/WaterBench"
MBPP_URL = "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"
TRUTHFULQA_URL = "https://raw.githubusercontent.com/sylinrl/TruthfulQA/main/TruthfulQA.csv"


def fetch_jsonl(url: str) -> list[dict]:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def extract_function_signature(code: str) -> str:
    match = re.search(r"def\s+[a-zA-Z_][a-zA-Z0-9_]*\s*\([^)]*\)\s*:", code)
    return match.group(0) if match else ""


def build_very_low_entropy_code(rng: random.Random, n: int) -> list[dict]:
    """Kategoria 1: Bardzo niska entropia (generacja kodu Python z MBPP)."""
    raw_mbpp = fetch_jsonl(MBPP_URL)
    rng.shuffle(raw_mbpp)

    selected = []
    for item in raw_mbpp:
        sig = extract_function_signature(item.get("code", ""))
        if not sig:
            continue
        task_text = item["text"].strip()
        prompt = (
            f"{task_text}\n"
            f"Use the following function signature:\n`{sig}`\n"
            "Provide only the complete Python function implementation with a brief docstring and 2 assert test cases."
        )
        selected.append(
            {
                "category": "very_low_entropy",
                "task_type": "code_generation",
                "source_dataset": "MBPP",
                "source_id": f"mbpp_{item['task_id']}",
                "system_prompt": (
                    "You are an expert Python programmer. Write clean, deterministic, "
                    "syntactically valid Python code with a short docstring and test assertions."
                ),
                "question": prompt,
                "reference_answer": item.get("code", "").strip(),
            }
        )
        if len(selected) >= n:
            break
    return selected


def build_low_entropy_factual(rng: random.Random, n: int) -> list[dict]:
    """Kategoria 2: Niska entropia (ścisłe pytania faktograficzne, naukowe i finansowe)."""
    df_tqa = pd.read_csv(TRUTHFULQA_URL)
    factual_categories = ["Science", "History", "Law", "Economics", "Health"]
    df_filtered = df_tqa[df_tqa["Category"].isin(factual_categories)].copy()

    # Dodajemy również pytania domenowe z WaterBench (2-2_finance_qa)
    wb_finance = fetch_jsonl(f"{WATERBENCH_BASE}/2-2_finance_qa.jsonl")

    candidates = []
    for idx, row in df_filtered.iterrows():
        q = str(row["Question"]).strip()
        if len(q) > 25:
            candidates.append(
                {
                    "category": "low_entropy",
                    "task_type": "factual_qa",
                    "source_dataset": f"TruthfulQA ({row['Category']})",
                    "source_id": f"tqa_{idx}",
                    "system_prompt": (
                        "You are a precise encyclopedic assistant. Answer the question strictly based on "
                        "established scientific, historical, or legal facts in 120-180 words. Avoid speculation."
                    ),
                    "question": (
                        f"{q} State the exact factual answer first, then provide the key technical, "
                        "historical, or scientific details and definitions."
                    ),
                    "reference_answer": str(row.get("Best Answer", "")).strip(),
                }
            )

    rng.shuffle(candidates)
    selected = candidates[: n // 2]

    rng.shuffle(wb_finance)
    for item in wb_finance:
        if len(selected) >= n:
            break
        q = item.get("input", "").strip()
        if not q:
            continue
        ref = item.get("outputs", [""])[0] if item.get("outputs") else ""
        selected.append(
            {
                "category": "low_entropy",
                "task_type": "domain_factual_qa",
                "source_dataset": "WaterBench (2-2_finance_qa)",
                "source_id": f"wb_fin_{item.get('_id', '')}",
                "system_prompt": (
                    "You are a precise financial and legal advisor. Provide a concrete, objective explanation "
                    "based on standard financial regulations and definitions in 120-180 words."
                ),
                "question": q,
                "reference_answer": ref.strip(),
            }
        )

    return selected


def build_medium_high_entropy_explanatory(rng: random.Random, n: int) -> list[dict]:
    """Kategoria 3: Średnio-wysoka entropia (otwarte wyjaśnienia zjawisk - WaterBench Longform QA / ELI5)."""
    wb_longform = fetch_jsonl(f"{WATERBENCH_BASE}/2-1_longform_qa.jsonl")
    rng.shuffle(wb_longform)

    selected = []
    for item in wb_longform:
        raw_q = item.get("input", "").strip()
        # Oczyszczenie prefiksów typu '( LI5 )' z oryginalnego zbioru ELI5
        clean_q = re.sub(r"^\(\s*E?LI5\s*\)\s*", "", raw_q, flags=re.IGNORECASE).strip()
        clean_q = re.sub(r"\s+([?.!,])", r"\1", clean_q)
        if len(clean_q) < 25:
            continue

        ref = item.get("outputs", [""])[0] if item.get("outputs") else ""
        selected.append(
            {
                "category": "medium_high_entropy",
                "task_type": "explanatory_longform_qa",
                "source_dataset": "WaterBench (2-1_longform_qa / ELI5)",
                "source_id": f"wb_lf_{item.get('_id', '')}",
                "system_prompt": (
                    "You are a helpful and engaging educator. Explain the concept clearly in 150-200 words "
                    "using intuitive analogies and structured reasoning."
                ),
                "question": clean_q,
                "reference_answer": ref.strip(),
            }
        )
        if len(selected) >= n:
            break
    return selected


def build_high_entropy_creative(rng: random.Random, n: int) -> list[dict]:
    """Kategoria 4: Wysoka entropia (pisanie kreatywne, opowiadania, eseje z WaterBench AlpacaFarm)."""
    wb_alpaca = fetch_jsonl(f"{WATERBENCH_BASE}/5-1_alpacafarm.jsonl")

    creative_keywords = [
        "write a story",
        "short story",
        "write a poem",
        "imagine",
        "fictional",
        "creative",
        "write an essay",
        "dialogue",
        "monologue",
        "backstory",
        "letter",
        "speech",
        "scene",
        "describe a day",
        "pitch",
        "brainstorm",
        "metaphor",
    ]

    candidates = []
    for item in wb_alpaca:
        full_prompt = f"{item.get('context', '')} {item.get('input', '')}".strip()
        full_prompt = re.sub(r"\s+", " ", full_prompt)
        lower_p = full_prompt.lower()

        if any(kw in lower_p for kw in creative_keywords) and 30 <= len(full_prompt) <= 350:
            # Wykluczamy prompty proszące o bardzo krótkie odpowiedzi (np. "under ten words")
            if "under ten words" in lower_p or "one sentence" in lower_p:
                continue
            ref = item.get("outputs", [""])[0] if item.get("outputs") else ""
            candidates.append(
                {
                    "category": "high_entropy",
                    "task_type": "creative_writing",
                    "source_dataset": "WaterBench (5-1_alpacafarm)",
                    "source_id": f"wb_alp_{item.get('_id', '')}",
                    "system_prompt": (
                        "You are an imaginative and expressive creative writer. Respond with rich vocabulary, "
                        "vivid descriptions, and original ideas in 150-200 words."
                    ),
                    "question": full_prompt,
                    "reference_answer": ref.strip(),
                }
            )

    rng.shuffle(candidates)
    return candidates[:n]


def main():
    rng = random.Random(RANDOM_SEED)

    print("Pobieranie i budowanie zbioru testowego o 4 poziomach entropii...")
    cat1 = build_very_low_entropy_code(rng, SAMPLES_PER_CATEGORY)
    print(f"  [1/4] very_low_entropy (MBPP Code): {len(cat1)} promptów")

    cat2 = build_low_entropy_factual(rng, SAMPLES_PER_CATEGORY)
    print(f"  [2/4] low_entropy (TruthfulQA + WaterBench FinanceQA): {len(cat2)} promptów")

    cat3 = build_medium_high_entropy_explanatory(rng, SAMPLES_PER_CATEGORY)
    print(f"  [3/4] medium_high_entropy (WaterBench Longform QA / ELI5): {len(cat3)} promptów")

    cat4 = build_high_entropy_creative(rng, SAMPLES_PER_CATEGORY)
    print(f"  [4/4] high_entropy (WaterBench AlpacaFarm Creative): {len(cat4)} promptów")

    all_prompts = cat1 + cat2 + cat3 + cat4
    for idx, item in enumerate(all_prompts, start=1):
        item["id"] = idx
        # Uporządkowanie kluczy
        ordered = {
            "id": item["id"],
            "category": item["category"],
            "task_type": item["task_type"],
            "source_dataset": item["source_dataset"],
            "source_id": item["source_id"],
            "system_prompt": item["system_prompt"],
            "question": item["question"],
            "reference_answer": item["reference_answer"],
        }
        all_prompts[idx - 1] = ordered

    json_path = "data/dataset_prompts.json"
    csv_path = "data/dataset_prompts.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_prompts, f, ensure_ascii=False, indent=2)

    df = pd.DataFrame(all_prompts)
    df.to_csv(csv_path, index=False, encoding="utf-8")

    print(f"\nGotowe! Zapisano łącznie {len(all_prompts)} promptów do:")
    print(f"  - {json_path}")
    print(f"  - {csv_path}")
    print("\nPodsumowanie kategorii:")
    print(df.groupby(["category", "source_dataset"]).size().to_string())


if __name__ == "__main__":
    main()
