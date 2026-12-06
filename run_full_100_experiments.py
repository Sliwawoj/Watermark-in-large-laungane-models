import json
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList
from logits_processor import (
    KirchenbauerWatermarkLogitsProcessor,
    compute_shannon_entropy,
    compute_spike_entropy,
)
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

    with open("data/wyniki_generacji.json", "r", encoding="utf-8") as f:
        base_generations = {row["id"]: row["response"] for row in json.load(f)}

    gamma = 0.5
    hash_key = 15485863
    detector = KirchenbauerWatermarkDetector(
        tokenizer=tokenizer,
        gamma=gamma,
        hash_key=hash_key,
        z_threshold=4.0,
    )

    deltas = [0.0, 1.5, 2.5, 4.0]
    batch_size = 10
    all_records = []

    # Przygotowanie sformatowanych promptów
    formatted_prompts = {}
    for item in dataset:
        msgs = [
            {"role": "system", "content": item["system_prompt"]},
            {"role": "user", "content": item["question"]},
        ]
        formatted_prompts[item["id"]] = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )

    for delta in deltas:
        print(f"\n=== Przetwarzanie 100 pytań dla delta = {delta} ===")
        if delta == 0.0:
            # Wykorzystujemy wygenerowane 100 odpowiedzi bazowych z wyniki_generacji.json
            for item in tqdm(dataset, desc="Ewaluacja delta=0.0"):
                resp_text = base_generations[item["id"]]
                p_str = formatted_prompts[item["id"]]
                det = detector.detect_text(resp_text)
                qual = compute_response_perplexity(model, tokenizer, p_str, resp_text, device)

                all_records.append(
                    {
                        "id": item["id"],
                        "category": item["category"],
                        "task_type": item["task_type"],
                        "gamma": gamma,
                        "delta": 0.0,
                        "num_tokens": det["num_tokens_scored"],
                        "num_tokens_scored": det["num_tokens_scored"],
                        "green_tokens": det["green_tokens"],
                        "green_fraction": det["green_fraction"],
                        "z_score": det["z_score"],
                        "p_value": det["p_value"],
                        "is_watermarked": det["is_watermarked"],
                        "nll": qual["nll"],
                        "perplexity": qual["perplexity"],
                        "question": item["question"],
                        "response": resp_text,
                    }
                )
        else:
            proc = KirchenbauerWatermarkLogitsProcessor(
                vocab_size=len(tokenizer),
                gamma=gamma,
                delta=delta,
                hash_key=hash_key,
                record_stats=False,
            )
            torch.manual_seed(42)
            if device == "mps":
                torch.mps.manual_seed(42)

            for i in tqdm(range(0, len(dataset), batch_size), desc=f"Generacja delta={delta}"):
                batch_items = dataset[i : i + batch_size]
                batch_prompts = [formatted_prompts[it["id"]] for it in batch_items]

                enc = tokenizer(
                    batch_prompts,
                    return_tensors="pt",
                    padding=True,
                ).to(device)
                input_len = enc.input_ids.shape[1]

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

                    all_records.append(
                        {
                            "id": item["id"],
                            "category": item["category"],
                            "task_type": item["task_type"],
                            "gamma": gamma,
                            "delta": delta,
                            "num_tokens": det["num_tokens_scored"],
                            "num_tokens_scored": det["num_tokens_scored"],
                            "green_tokens": det["green_tokens"],
                            "green_fraction": det["green_fraction"],
                            "z_score": det["z_score"],
                            "p_value": det["p_value"],
                            "is_watermarked": det["is_watermarked"],
                            "nll": qual["nll"],
                            "perplexity": qual["perplexity"],
                            "question": item["question"],
                            "response": resp_text,
                        }
                    )

    # Sortowanie po id i delta
    all_records.sort(key=lambda r: (r["id"], r["delta"]))

    with open("results/eksperyment_krok7_8_kompromis.json", "w", encoding="utf-8") as f:
        json.dump(all_records, f, ensure_ascii=False, indent=2)

    df_all = pd.DataFrame(all_records)
    df_csv = df_all.drop(columns=["question", "response"]).copy()
    df_csv["response_preview"] = df_all["response"].str.slice(0, 150).str.replace("\n", " ")
    df_csv.to_csv("results/eksperyment_krok5_bias.csv", index=False, encoding="utf-8")
    df_csv.to_csv("results/eksperyment_krok7_8_kompromis.csv", index=False, encoding="utf-8")

    # === KROK 9: Ataki na wszystkich 100 pytaniach ===
    print("\n=== Krok 9: Testy ataków edycyjnych na 300 tekstach oraz parafrazy LLM na 100 tekstach (delta=2.5) ===")
    watermarked_records = [r for r in all_records if r["delta"] > 0.0]

    # 1. Parafraza LLM w batchach dla wszystkich 100 tekstów z delta = 2.5
    rec_25 = [r for r in watermarked_records if r["delta"] == 2.5]
    paraphrase_map = {}

    torch.manual_seed(42)
    if device == "mps":
        torch.mps.manual_seed(42)

    for i in tqdm(range(0, len(rec_25), batch_size), desc="Parafraza LLM (100 tekstów delta=2.5)"):
        batch_r = rec_25[i : i + batch_size]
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

    # 2. Ataki leksykalne + zapis wyników
    attack_rows = []
    ratios = [0.1, 0.2, 0.3, 0.5]
    attack_funcs = [
        ("word_deletion", word_deletion_attack),
        ("word_substitution", word_substitution_attack),
        ("word_swap_insert", word_swap_insertion_attack),
    ]

    for rec in watermarked_records:
        text = rec["response"]
        base_det = detector.detect_text(text)
        attack_rows.append(
            {
                "id": rec["id"],
                "category": rec["category"],
                "delta": rec["delta"],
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
                        "delta": rec["delta"],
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

        if rec["delta"] == 2.5 and rec["id"] in paraphrase_map:
            p_txt = paraphrase_map[rec["id"]]
            d_p = detector.detect_text(p_txt)
            attack_rows.append(
                {
                    "id": rec["id"],
                    "category": rec["category"],
                    "delta": rec["delta"],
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

    df_k9 = pd.DataFrame(attack_rows)
    df_k9.to_csv("results/eksperyment_krok9_ataki.csv", index=False, encoding="utf-8")
    with open("results/eksperyment_krok9_ataki.json", "w", encoding="utf-8") as f:
        json.dump(attack_rows, f, ensure_ascii=False, indent=2)

    order = ["very_low_entropy", "low_entropy", "medium_high_entropy", "high_entropy"]
    print("\n=== PODSUMOWANIE 100 PYTAŃ: GREEN FRACTION ===")
    print(df_all.pivot_table(index="category", columns="delta", values="green_fraction", aggfunc="mean").reindex(order).round(4))

    print("\n=== PODSUMOWANIE 100 PYTAŃ: Z-SCORE ===")
    print(df_all.pivot_table(index="category", columns="delta", values="z_score", aggfunc="mean").reindex(order).round(2))

    print("\n=== PODSUMOWANIE 100 PYTAŃ: WYKRYWALNOŚĆ (TPR dla z >= 4.0) ===")
    print(df_all.pivot_table(index="category", columns="delta", values="is_watermarked", aggfunc="mean").reindex(order).round(3))

    print("\n=== PODSUMOWANIE 100 PYTAŃ: PERPLEXITY (PPL) ===")
    print(df_all.pivot_table(index="category", columns="delta", values="perplexity", aggfunc="mean").reindex(order).round(3))

    print("\n=== PODSUMOWANIE 100 PYTAŃ: KOMPROMIS JAKOŚĆ VS WYKRYWALNOŚĆ ===")
    tr = df_all.groupby("delta")[["green_fraction", "z_score", "is_watermarked", "nll", "perplexity"]].mean().round(3)
    tr["ppl_increase_%"] = ((tr["perplexity"] / tr.loc[0.0, "perplexity"] - 1.0) * 100).round(1)
    print(tr)

    print("\n=== PODSUMOWANIE 100 PYTAŃ: ATAKI (DELTA = 2.5) ===")
    sub25 = df_k9[df_k9["delta"] == 2.5]
    print(sub25.groupby(["attack_type", "attack_ratio"])[["green_fraction", "z_score", "is_watermarked"]].mean().round(3))


if __name__ == "__main__":
    main()
