import math
from typing import Dict, Optional
import torch
import torch.nn.functional as F
from transformers import LogitsProcessorList
from logits_processor import (
    KirchenbauerWatermarkLogitsProcessor,
    compute_shannon_entropy,
    compute_spike_entropy,
)
from mgsw_watermark import MarginGuidedSelectiveWatermarkLogitsProcessor
from watermark_detector import KirchenbauerWatermarkDetector


def compute_response_perplexity(
    model,
    tokenizer,
    prompt_text: str,
    response_text: str,
    device: str,
) -> Dict[str, float]:
    """
    Krok 8: Oblicza warunkowe Perplexity (PPL) oraz Negative Log-Likelihood (NLL)
    wygenerowanej odpowiedzi względem czystego modelu (bez znaku wodnego).

    Wzór:
        NLL = - (1 / T) * sum_{t=1..T} log P_model(s_t | prompt, s_{<t})
        PPL = exp(NLL)

    Interpretacja:
        - Niskie PPL oznacza, że tekst jest płynny i naturalny dla modelu językowego.
        - Wzrost PPL wraz ze wzrostem parametru `delta` mierzy degradację jakości językowej
          spowodowaną wymuszaniem wyboru tokenów z listy Green List.
    """
    if not response_text or not response_text.strip():
        return {"nll": 0.0, "perplexity": float("inf"), "num_tokens": 0}

    prompt_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    resp_ids = tokenizer(response_text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)

    p_len = prompt_ids.shape[1]
    r_len = resp_ids.shape[1]
    if r_len == 0:
        return {"nll": 0.0, "perplexity": float("inf"), "num_tokens": 0}

    full_ids = torch.cat([prompt_ids, resp_ids], dim=1)

    with torch.no_grad():
        outputs = model(full_ids)
        # Logity na pozycjach [p_len - 1 : p_len + r_len - 1] przewidują kolejne tokeny odpowiedzi resp_ids
        pred_logits = outputs.logits[0, p_len - 1 : p_len + r_len - 1, :].float()
        target_ids = resp_ids[0]

        nll_loss = F.cross_entropy(pred_logits, target_ids, reduction="mean")
        nll_val = float(nll_loss.item())
        ppl_val = math.exp(min(nll_val, 20.0))

    return {
        "nll": round(nll_val, 4),
        "perplexity": round(ppl_val, 4),
        "num_tokens": int(r_len),
    }


class WatermarkPipeline:
    """
    Krok 7, 8 & 11: Zintegrowany potok łączący:
    1. Generację tekstu ze znakiem wodnym:
       - podejście bazowe (`method="kirchenbauer"` -> `KirchenbauerWatermarkLogitsProcessor`),
       - rozwiązanie autorskie (`method="mgsw"` -> `MarginGuidedSelectiveWatermarkLogitsProcessor`),
    2. Automatyczną detekcję statystyczną (`KirchenbauerWatermarkDetector`),
    3. Pomiar jakości językowej (`compute_response_perplexity`).
    """

    def __init__(
        self,
        model,
        tokenizer,
        device: str,
        gamma: float = 0.5,
        delta: float = 2.0,
        hash_key: int = 15485863,
        z_threshold: float = 4.0,
        method: str = "kirchenbauer",
        boost_delta: float = 3.0,
        max_gap_threshold: float = 2.2,
        free_green_margin: float = 2.2,
        top_k_candidates: int = 32,
    ):
        if method not in ("kirchenbauer", "mgsw"):
            raise ValueError("Parametr method musi mieć wartość 'kirchenbauer' lub 'mgsw'.")

        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.gamma = gamma
        self.delta = delta
        self.hash_key = hash_key
        self.z_threshold = z_threshold
        self.method = method

        self.processor = KirchenbauerWatermarkLogitsProcessor(
            vocab_size=len(tokenizer),
            gamma=gamma,
            delta=delta,
            hash_key=hash_key,
            record_stats=True,
        )
        self.mgsw_processor = MarginGuidedSelectiveWatermarkLogitsProcessor(
            vocab_size=len(tokenizer),
            gamma=gamma,
            hash_key=hash_key,
            boost_delta=boost_delta,
            max_gap_threshold=max_gap_threshold,
            free_green_margin=free_green_margin,
            top_k_candidates=top_k_candidates,
            record_stats=True,
        )
        self.detector = KirchenbauerWatermarkDetector(
            tokenizer=tokenizer,
            gamma=gamma,
            hash_key=hash_key,
            z_threshold=z_threshold,
        )

    def generate_and_evaluate(
        self,
        system_prompt: str,
        user_question: str,
        delta_override: Optional[float] = None,
        method_override: Optional[str] = None,
        min_new_tokens: int = 100,
        max_new_tokens: int = 160,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        seed: Optional[int] = 42,
        compute_quality: bool = True,
    ) -> Dict:
        """
        Kompletny przebieg potoku dla pojedynczego pytania:
        Formatowanie promptu -> Generacja ze znakiem -> Detekcja z-score -> Ocena Perplexity (PPL).
        """
        active_method = self.method if method_override is None else method_override
        if active_method not in ("kirchenbauer", "mgsw"):
            raise ValueError("Parametr method_override musi mieć wartość 'kirchenbauer' lub 'mgsw'.")

        if active_method == "mgsw":
            active_proc = self.mgsw_processor
            active_delta = active_proc.boost_delta if delta_override is None else delta_override
            active_proc.boost_delta = active_delta
        else:
            active_proc = self.processor
            active_delta = self.delta if delta_override is None else delta_override
            active_proc.delta = active_delta

        active_proc.reset_history()

        if seed is not None:
            torch.manual_seed(seed)
            if self.device == "mps":
                torch.mps.manual_seed(seed)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_question},
        ]
        formatted_prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(formatted_prompt, return_tensors="pt").to(self.device)
        input_len = inputs.input_ids.shape[1]

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                min_new_tokens=min_new_tokens,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                logits_processor=LogitsProcessorList([active_proc]),
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        gen_ids = output_ids[0][input_len:]
        response_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        detection = self.detector.detect_text(response_text)

        if active_method == "mgsw":
            summary = active_proc.get_mgsw_diagnostics()
        else:
            summary = active_proc.get_summary_metrics()

        result = {
            "method": active_method,
            "gamma": self.gamma,
            "delta": active_delta,
            "response": response_text,
            "num_tokens_scored": detection["num_tokens_scored"],
            "green_tokens": detection["green_tokens"],
            "green_fraction": detection["green_fraction"],
            "z_score": detection["z_score"],
            "p_value": detection["p_value"],
            "is_watermarked": detection["is_watermarked"],
            "mean_shannon_entropy": summary["mean_shannon_entropy"],
            "mean_spike_entropy": summary["mean_spike_entropy"],
        }

        if active_method == "mgsw":
            result["mgsw_diagnostics"] = {
                "protected_red_ratio": summary["protected_red_ratio"],
                "free_green_ratio": summary["free_green_ratio"],
                "competitive_duel_ratio": summary["competitive_duel_ratio"],
                "zero_intervention_ratio": summary["zero_intervention_ratio"],
                "mean_applied_delta": summary["mean_applied_delta"],
                "mean_active_delta": summary["mean_active_delta"],
                "mean_boosted_tokens": summary["mean_boosted_tokens"],
            }

        if compute_quality:
            qual = compute_response_perplexity(
                model=self.model,
                tokenizer=self.tokenizer,
                prompt_text=formatted_prompt,
                response_text=response_text,
                device=self.device,
            )
            result["nll"] = qual["nll"]
            result["perplexity"] = qual["perplexity"]

        return result
