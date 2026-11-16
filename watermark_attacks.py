import random
import re
from typing import Dict, List
import torch
from watermark_detector import KirchenbauerWatermarkDetector


SYNONYM_MAP = {
    "important": "crucial",
    "significant": "notable",
    "different": "distinct",
    "various": "diverse",
    "provide": "supply",
    "provides": "supplies",
    "create": "generate",
    "creates": "generates",
    "change": "modify",
    "changes": "modifies",
    "large": "substantial",
    "small": "minor",
    "many": "numerous",
    "often": "frequently",
    "usually": "typically",
    "example": "instance",
    "system": "framework",
    "process": "procedure",
    "method": "approach",
    "result": "outcome",
    "results": "outcomes",
    "information": "data",
    "understand": "comprehend",
    "explain": "clarify",
    "shows": "demonstrates",
    "show": "demonstrate",
    "help": "assist",
    "helps": "assists",
    "allow": "enable",
    "allows": "enables",
    "use": "utilize",
    "uses": "utilizes",
    "used": "utilized",
    "make": "construct",
    "makes": "constructs",
    "good": "beneficial",
    "bad": "adverse",
    "fast": "rapid",
    "slow": "gradual",
    "new": "novel",
    "first": "initial",
    "final": "ultimate",
    "main": "primary",
    "key": "essential",
    "basic": "fundamental",
    "complex": "intricate",
    "simple": "straightforward",
    "specific": "particular",
    "general": "broad",
    "common": "prevalent",
    "possible": "feasible",
    "necessary": "required",
    "effective": "efficient",
    "major": "principal",
    "increase": "enhance",
    "reduce": "diminish",
    "ensure": "guarantee",
    "include": "encompass",
    "includes": "encompasses",
    "require": "demand",
    "requires": "demands",
    "consider": "examine",
    "considered": "regarded",
    "however": "nevertheless",
    "therefore": "consequently",
    "additionally": "furthermore",
    "also": "moreover",
    "because": "since",
    "while": "whereas",
    "function": "routine",
    "list": "sequence",
    "array": "collection",
    "value": "quantity",
    "values": "quantities",
    "number": "integer",
    "numbers": "integers",
    "check": "verify",
    "checks": "verifies",
    "valid": "legitimate",
    "return": "yield",
    "returns": "yields",
}

FALLBACK_FILLERS = [
    "actually",
    "basically",
    "certainly",
    "clearly",
    "effectively",
    "essentially",
    "generally",
    "indeed",
    "literally",
    "naturally",
    "obviously",
    "practically",
    "simply",
    "specifically",
    "typically",
    "ultimately",
]


def word_deletion_attack(text: str, ratio: float, seed: int = 42) -> str:
    """
    Atak 1: Usunięcie słów (Word Deletion Attack).
    Losowo usuwa zadany ułamek `ratio` słów z tekstu.
    """
    if ratio <= 0.0:
        return text
    words = text.split()
    if len(words) <= 5:
        return text

    rng = random.Random(seed)
    num_to_delete = min(int(round(len(words) * ratio)), len(words) - 4)
    delete_indices = set(rng.sample(range(len(words)), num_to_delete))
    kept_words = [w for idx, w in enumerate(words) if idx not in delete_indices]
    return " ".join(kept_words)


def word_substitution_attack(text: str, ratio: float, seed: int = 42) -> str:
    """
    Atak 2: Podmiana słów na synonimy / odpowiedniki (Word Substitution Attack).
    Wymienia ułamek `ratio` słów na synonimy lub neutralne odpowiedniki,
    zachowując interpunkcję i wielkość pierwszej litery.
    """
    if ratio <= 0.0:
        return text
    words = text.split()
    if not words:
        return text

    rng = random.Random(seed)
    num_to_replace = int(round(len(words) * ratio))
    candidate_indices = [i for i, w in enumerate(words) if re.search(r"[a-zA-Z]{3,}", w)]
    if not candidate_indices:
        return text

    target_indices = set(
        rng.sample(candidate_indices, min(num_to_replace, len(candidate_indices)))
    )

    new_words = list(words)
    for idx in target_indices:
        orig = new_words[idx]
        match = re.match(r"^([^a-zA-Z]*)([a-zA-Z]+)([^a-zA-Z]*)$", orig)
        if not match:
            continue
        prefix, core, suffix = match.groups()
        lower_core = core.lower()

        if lower_core in SYNONYM_MAP:
            replacement = SYNONYM_MAP[lower_core]
        else:
            replacement = rng.choice(FALLBACK_FILLERS)

        if core[0].isupper():
            replacement = replacement.capitalize()
        new_words[idx] = f"{prefix}{replacement}{suffix}"

    return " ".join(new_words)


def word_swap_insertion_attack(text: str, ratio: float, seed: int = 42) -> str:
    """
    Atak 3: Przestawianie sąsiednich słów i wtrącanie słów (Word Swap & Insertion Attack).
    Niszczy lokalne pary (prev_token, curr_token) bez usuwania treści z tekstu.
    """
    if ratio <= 0.0:
        return text
    words = text.split()
    if len(words) < 4:
        return text

    rng = random.Random(seed)
    num_ops = max(1, int(round(len(words) * ratio)))
    positions = rng.sample(range(len(words) - 1), min(num_ops, len(words) - 1))

    new_words = list(words)
    for pos in sorted(positions, reverse=True):
        if rng.random() < 0.5:
            # Zamiana miejscami dwóch sąsiednich słów
            new_words[pos], new_words[pos + 1] = new_words[pos + 1], new_words[pos]
        else:
            # Wstawienie neutralnego przysłówka pomiędzy słowa
            new_words.insert(pos + 1, rng.choice(FALLBACK_FILLERS))

    return " ".join(new_words)


def llm_paraphrase_attack(
    text: str,
    model,
    tokenizer,
    device: str,
    seed: int = 42,
) -> str:
    """
    Atak 4: Parafraza maszynowa przy użyciu modelu LLM bez znaku wodnego (LLM Paraphrasing Attack).
    Model przepisuje tekst innymi słowami, zachowując sens wypowiedzi.
    """
    torch.manual_seed(seed)
    if device == "mps":
        torch.mps.manual_seed(seed)

    messages = [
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
            "content": f"Rewrite and paraphrase the following text:\n\n{text}",
        },
    ]

    formatted_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)
    input_len = inputs.input_ids.shape[1]

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            min_new_tokens=80,
            max_new_tokens=180,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    gen_ids = output_ids[0][input_len:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def evaluate_attacks_on_text(
    text: str,
    detector: KirchenbauerWatermarkDetector,
    ratios: List[float] = [0.0, 0.1, 0.2, 0.3, 0.5],
    model=None,
    tokenizer=None,
    device: str = "cpu",
    run_paraphrase: bool = True,
    seed: int = 42,
) -> List[Dict]:
    """
    Uruchamia zestaw ataków na pojedynczym tekście ze znakiem wodnym
    i zwraca wyniki detektora dla każdego wariantu modyfikacji.
    """
    results = []

    # Punkt odniesienia (brak ataku, ratio = 0.0)
    base_det = detector.detect_text(text)
    results.append(
        {
            "attack_type": "none (original)",
            "attack_ratio": 0.0,
            "num_tokens_scored": base_det["num_tokens_scored"],
            "green_fraction": base_det["green_fraction"],
            "z_score": base_det["z_score"],
            "p_value": base_det["p_value"],
            "is_watermarked": base_det["is_watermarked"],
            "modified_text": text,
        }
    )

    attack_funcs = [
        ("word_deletion", word_deletion_attack),
        ("word_substitution", word_substitution_attack),
        ("word_swap_insert", word_swap_insertion_attack),
    ]

    for attack_name, fn in attack_funcs:
        for r in ratios:
            if r <= 0.0:
                continue
            attacked_text = fn(text, ratio=r, seed=seed)
            det = detector.detect_text(attacked_text)
            results.append(
                {
                    "attack_type": attack_name,
                    "attack_ratio": r,
                    "num_tokens_scored": det["num_tokens_scored"],
                    "green_fraction": det["green_fraction"],
                    "z_score": det["z_score"],
                    "p_value": det["p_value"],
                    "is_watermarked": det["is_watermarked"],
                    "modified_text": attacked_text,
                }
            )

    if run_paraphrase and model is not None and tokenizer is not None:
        paraphrased_text = llm_paraphrase_attack(
            text=text,
            model=model,
            tokenizer=tokenizer,
            device=device,
            seed=seed,
        )
        det_para = detector.detect_text(paraphrased_text)
        results.append(
            {
                "attack_type": "llm_paraphrase",
                "attack_ratio": 1.0,
                "num_tokens_scored": det_para["num_tokens_scored"],
                "green_fraction": det_para["green_fraction"],
                "z_score": det_para["z_score"],
                "p_value": det_para["p_value"],
                "is_watermarked": det_para["is_watermarked"],
                "modified_text": paraphrased_text,
            }
        )

    return results
