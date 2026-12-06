"""
Krok 12: Eksperymenty i walidacja rozwiązania autorskiego (MGSW) na pełnym zbiorze N = 100 promptów.
Porównuje metodę autorską (Margin-Guided Selective Watermarking) w 3 konfiguracjach progu luki
z podejściem bazowym Kirchenbauera (delta = 0.0, 1.5, 2.5, 4.0) pod kątem:
1. Wykrywalności (z-score, TPR dla z >= 4.0, frakcja zielonych tokenów),
2. Jakości językowej (Perplexity PPL oraz NLL w 4 kategoriach entropii),
3. Diagnostyki stref decyzyjnych (Protected Red, Free Green, Competitive Duel, liczba podbitych tokenów),
4. Odporności na ataki leksykalne (10%, 20%, 30%, 50%) oraz pełną parafrazę LLM (N = 100).
"""

import json
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

from mgsw_watermark import MarginGuidedSelectiveWatermarkLogitsProcessor
from watermark_detector import KirchenbauerWatermarkDetector
from watermark_pipeline import compute_response_perplexity
from watermark_attacks import (
    word_deletion_attack,
    word_substitution_attack,
    word_swap_insertion_attack,
)


def main():
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Urządzenie: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    with open("data/dataset_prompts.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)

    with open("results/eksperyment_krok7_8_kompromis.json", "r", encoding="utf-8") as f:
        base_k78 = json.load(f)

    gamma = 0.5
    hash_key = 15485863
    detector = KirchenbauerWatermarkDetector(
        tokenizer=tokenizer,
        gamma=gamma,
        hash_key=hash_key,
        z_threshold=4.0,
    )

    formatted_prompts = {}
    for item in dataset:
        msgs = [
            {"role": "system", "content": item["system_prompt"]},
            {"role": "user", "content": item["question"]},
        ]
        formatted_prompts[item["id"]] = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )

    mgsw_configs = [
        {
            "variant": "MGSW_gap1.6",
            "label": "MGSW (gap<=1.6, Ostrożny)",
            "max_gap": 1.6,
            "free_margin": 2.0,
            "boost_delta": 3.0,
        },
        {
            "variant": "MGSW_gap2.2",
            "label": "MGSW (gap<=2.2, Zbalansowany)",
            "max_gap": 2.2,
            "free_margin": 2.2,
            "boost_delta": 3.0,
        },
        {
            "variant": "MGSW_gap2.6",
            "label": "MGSW (gap<=2.6, Wzmocniony)",
            "max_gap": 2.6,
            "free_margin": 2.4,
            "boost_delta": 3.2,
        },
    ]

    batch_size = 10
    mgsw_records = []

    for cfg in mgsw_configs:
        v_name = cfg["variant"]
        print(f"\n=== Generacja i ewaluacja 100 pytań: {cfg['label']} ===")
        proc = MarginGuidedSelectiveWatermarkLogitsProcessor(
            vocab_size=len(tokenizer),
            gamma=gamma,
            hash_key=hash_key,
            boost_delta=cfg["boost_delta"],
            max_gap_threshold=cfg["max_gap"],
            free_green_margin=cfg["free_margin"],
            top_k_candidates=32,
            record_stats=False,
        )

        torch.manual_seed(42)
        if device == "mps":
            torch.mps.manual_seed(42)

        for i in tqdm(range(0, len(dataset), batch_size), desc=v_name):
            batch_items = dataset[i : i + batch_size]
            batch_prompts = [formatted_prompts[it["id"]] for it in batch_items]

            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
            ).to(device)
            input_len = enc.input_ids.shape[1]

            proc.reset_batch_stats(len(batch_items))

            with torch.no_grad():
                out_ids = model.generate(
                    **enc,
                    min_new_tokens=110,
                    max_new_tokens=160,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.1,
                    logits_processor=LogitsProcessorList([proc]),
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.eos_token_id,
                )

            for b_idx, item in enumerate(batch_items):
                gen_ids = out_ids[b_idx][input_len:]
                resp_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                p_str = formatted_prompts[item["id"]]
                det = detector.detect_text(resp_text)
                qual = compute_response_perplexity(model, tokenizer, p_str, resp_text, device)
                diag = proc.get_batch_item_diagnostics(b_idx)

                mgsw_records.append(
                    {
                        "id": item["id"],
                        "category": item["category"],
                        "task_type": item["task_type"],
                        "method": v_name,
                        "method_label": cfg["label"],
                        "gamma": gamma,
                        "max_gap": cfg["max_gap"],
                        "boost_delta": cfg["boost_delta"],
                        "num_tokens_scored": det["num_tokens_scored"],
                        "green_tokens": det["green_tokens"],
                        "green_fraction": det["green_fraction"],
                        "z_score": det["z_score"],
                        "p_value": det["p_value"],
                        "is_watermarked": det["is_watermarked"],
                        "nll": qual["nll"],
                        "perplexity": qual["perplexity"],
                        "protected_red_ratio": diag["protected_red_ratio"],
                        "free_green_ratio": diag["free_green_ratio"],
                        "competitive_duel_ratio": diag["competitive_duel_ratio"],
                        "zero_intervention_ratio": diag["zero_intervention_ratio"],
                        "mean_boosted_tokens": diag["mean_boosted_tokens"],
                        "question": item["question"],
                        "response": resp_text,
                    }
                )

    mgsw_records.sort(key=lambda r: (r["method"], r["id"]))

    with open("results/eksperyment_krok12_mgsw.json", "w", encoding="utf-8") as f:
        json.dump(mgsw_records, f, ensure_ascii=False, indent=2)

    df_mgsw = pd.DataFrame(mgsw_records)
    df_mgsw_csv = df_mgsw.drop(columns=["question", "response"]).copy()
    df_mgsw_csv["response_preview"] = df_mgsw["response"].str.slice(0, 150).str.replace("\n", " ")
    df_mgsw_csv.to_csv("results/eksperyment_krok12_mgsw.csv", index=False, encoding="utf-8")

    # Zbiorcza tabela porównawcza (Baseline + Kirchenbauer + MGSW = 700 wierszy)
    combined_rows = []
    label_map_kgw = {
        0.0: "Brak znaku (delta=0.0)",
        1.5: "Kirchenbauer (delta=1.5)",
        2.5: "Kirchenbauer (delta=2.5)",
        4.0: "Kirchenbauer (delta=4.0)",
    }
    for r in base_k78:
        d_val = float(r["delta"])
        combined_rows.append(
            {
                "id": r["id"],
                "category": r["category"],
                "task_type": r["task_type"],
                "method": f"KGW_d{d_val:.1f}" if d_val > 0 else "Baseline_d0.0",
                "method_label": label_map_kgw[d_val],
                "num_tokens_scored": r["num_tokens_scored"],
                "green_tokens": r["green_tokens"],
                "green_fraction": r["green_fraction"],
                "z_score": r["z_score"],
                "p_value": r["p_value"],
                "is_watermarked": r["is_watermarked"],
                "nll": r["nll"],
                "perplexity": r["perplexity"],
            }
        )
    for r in mgsw_records:
        combined_rows.append(
            {
                "id": r["id"],
                "category": r["category"],
                "task_type": r["task_type"],
                "method": r["method"],
                "method_label": r["method_label"],
                "num_tokens_scored": r["num_tokens_scored"],
                "green_tokens": r["green_tokens"],
                "green_fraction": r["green_fraction"],
                "z_score": r["z_score"],
                "p_value": r["p_value"],
                "is_watermarked": r["is_watermarked"],
                "nll": r["nll"],
                "perplexity": r["perplexity"],
            }
        )

    df_comb = pd.DataFrame(combined_rows)
    df_comb.to_csv("results/eksperyment_krok12_porownanie_pelne.csv", index=False, encoding="utf-8")

    # === TESTY ATAKÓW DLA MGSW (100 pytań) ===
    print("\n=== Testy ataków leksykalnych na wszystkich 300 tekstach MGSW + Parafraza LLM dla MGSW_gap2.2 (N=100) ===")
    rec_mgsw_22 = [r for r in mgsw_records if r["method"] == "MGSW_gap2.2"]
    paraphrase_map = {}

    torch.manual_seed(42)
    if device == "mps":
        torch.mps.manual_seed(42)

    for i in tqdm(range(0, len(rec_mgsw_22), batch_size), desc="Parafraza LLM (100 tekstów MGSW_gap2.2)"):
        batch_r = rec_mgsw_22[i : i + batch_size]
        para_prompts = []
        for r in batch_r:
            msgs = [
                {
                    "role": "system",
                    "content": (
                        "You are an expert editor and paraphraser. Rewrite the user's text using "
                        "completely different wording, synonyms, and sentence structures while "
                        "preserving the exact original meaning and approximate length. "
                        "Output only the rewritten text without any introduction."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Rewrite and paraphrase the following text:\n\n{r['response']}",
                },
            ]
            para_prompts.append(
                tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            )

        enc = tokenizer(para_prompts, return_tensors="pt", padding=True).to(device)
        in_len = enc.input_ids.shape[1]
        with torch.no_grad():
            out_ids = model.generate(
                **enc,
                min_new_tokens=80,
                max_new_tokens=160,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )
        for b_idx, r in enumerate(batch_r):
            p_text = tokenizer.decode(out_ids[b_idx][in_len:], skip_special_tokens=True).strip()
            paraphrase_map[r["id"]] = p_text

    attack_rows = []
    ratios = [0.1, 0.2, 0.3, 0.5]
    attack_funcs = [
        ("word_deletion", word_deletion_attack),
        ("word_substitution", word_substitution_attack),
        ("word_swap_insert", word_swap_insertion_attack),
    ]

    for rec in mgsw_records:
        text = rec["response"]
        base_det = detector.detect_text(text)
        attack_rows.append(
            {
                "id": rec["id"],
                "category": rec["category"],
                "method": rec["method"],
                "attack_type": "none (original)",
                "attack_ratio": 0.0,
                "num_tokens_scored": base_det["num_tokens_scored"],
                "green_fraction": base_det["green_fraction"],
                "z_score": base_det["z_score"],
                "p_value": base_det["p_value"],
                "is_watermarked": base_det["is_watermarked"],
                "modified_text_preview": text[:140].replace("\n", " "),
            }
        )

        for a_name, fn in attack_funcs:
            for ratio in ratios:
                mod_text = fn(text, ratio=ratio, seed=42)
                d = detector.detect_text(mod_text)
                attack_rows.append(
                    {
                        "id": rec["id"],
                        "category": rec["category"],
                        "method": rec["method"],
                        "attack_type": a_name,
                        "attack_ratio": ratio,
                        "num_tokens_scored": d["num_tokens_scored"],
                        "green_fraction": d["green_fraction"],
                        "z_score": d["z_score"],
                        "p_value": d["p_value"],
                        "is_watermarked": d["is_watermarked"],
                        "modified_text_preview": mod_text[:140].replace("\n", " "),
                    }
                )

        if rec["method"] == "MGSW_gap2.2" and rec["id"] in paraphrase_map:
            p_txt = paraphrase_map[rec["id"]]
            d_p = detector.detect_text(p_txt)
            attack_rows.append(
                {
                    "id": rec["id"],
                    "category": rec["category"],
                    "method": rec["method"],
                    "attack_type": "llm_paraphrase",
                    "attack_ratio": 1.0,
                    "num_tokens_scored": d_p["num_tokens_scored"],
                    "green_fraction": d_p["green_fraction"],
                    "z_score": d_p["z_score"],
                    "p_value": d_p["p_value"],
                    "is_watermarked": d_p["is_watermarked"],
                    "modified_text_preview": p_txt[:140].replace("\n", " "),
                }
            )

    df_atk = pd.DataFrame(attack_rows)
    df_atk.to_csv("results/eksperyment_krok12_ataki_mgsw.csv", index=False, encoding="utf-8")
    with open("results/eksperyment_krok12_ataki_mgsw.json", "w", encoding="utf-8") as f:
        json.dump(attack_rows, f, ensure_ascii=False, indent=2)

    # === PODSUMOWANIA DO KONSOLI ===
    m_order = [
        "Baseline_d0.0",
        "KGW_d1.5",
        "KGW_d2.5",
        "KGW_d4.0",
        "MGSW_gap1.6",
        "MGSW_gap2.2",
        "MGSW_gap2.6",
    ]
    c_order = ["very_low_entropy", "low_entropy", "medium_high_entropy", "high_entropy"]

    print("\n=== KROK 12: GLOBALNE PORÓWNANIE METOD (N = 100) ===")
    summary_global = df_comb.groupby("method")[["green_fraction", "z_score", "is_watermarked", "nll", "perplexity"]].mean().reindex(m_order)
    base_ppl = summary_global.loc["Baseline_d0.0", "perplexity"]
    summary_global["ppl_increase_%"] = ((summary_global["perplexity"] / base_ppl - 1.0) * 100.0).round(1)
    # TPR w samym języku naturalnym (bez kodu MBPP)
    txt_tpr = df_comb[df_comb["category"] != "very_low_entropy"].groupby("method")["is_watermarked"].mean().reindex(m_order)
    summary_global["tpr_natural_text"] = txt_tpr.round(3)
    print(summary_global.round(3))

    print("\n=== KROK 12: PERPLEXITY W PRZEKROJU KATEGORII (N = 100) ===")
    print(df_comb.pivot_table(index="category", columns="method", values="perplexity", aggfunc="mean").reindex(index=c_order, columns=m_order).round(3))

    print("\n=== KROK 12: Z-SCORE W PRZEKROJU KATEGORII (N = 100) ===")
    print(df_comb.pivot_table(index="category", columns="method", values="z_score", aggfunc="mean").reindex(index=c_order, columns=m_order).round(2))

    print("\n=== KROK 12: DIAGNOSTYKA STREF MGSW_gap2.2 (N = 100) ===")
    sub_diag = df_mgsw[df_mgsw["method"] == "MGSW_gap2.2"]
    print(sub_diag.groupby("category")[["protected_red_ratio", "free_green_ratio", "competitive_duel_ratio", "zero_intervention_ratio", "mean_boosted_tokens"]].mean().reindex(c_order).round(3))

    print("\n=== KROK 12: ATAKI DLA MGSW_gap2.2 vs MGSW_gap2.6 (N = 100) ===")
    print(df_atk[df_atk["method"].isin(["MGSW_gap2.2", "MGSW_gap2.6"])].groupby(["method", "attack_type", "attack_ratio"])[["green_fraction", "z_score", "is_watermarked"]].mean().round(3))


if __name__ == "__main__":
    main()
