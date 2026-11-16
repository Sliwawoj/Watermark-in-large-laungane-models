import math
from typing import Dict, List, Optional, Set, Tuple
import torch
from logits_processor import get_greenlist_ids


class KirchenbauerWatermarkDetector:
    """
    Krok 6: Statystyczny moduł detekcji znaku wodnego w tekście
    wg Kirchenbauer et al. (2023) "A Watermark for Large Language Models".

    Detektor działa w trybie black-box względem wag modelu LLM:
    potrzebuje wyłącznie badanego tekstu, tokenizera oraz tajnego klucza (`hash_key`)
    i parametru podziału słownika (`gamma`).

    Hipoteza zerowa H_0:
        Tekst powstał bez znaku wodnego, więc każdy kolejny token ma niezależną
        szansę p = gamma trafienia na listę Green List.
        Liczba zielonych tokenów |s|_G ma rozkład dwumianowy Bin(T, gamma),
        aproksymowany rozkładem normalnym o średniej mu = gamma * T
        i odchyleniu standardowym sigma = sqrt(T * gamma * (1 - gamma)).
    """

    def __init__(
        self,
        tokenizer,
        gamma: float = 0.5,
        hash_key: int = 15485863,
        z_threshold: float = 4.0,
        ignore_repeated_bigrams: bool = False,
    ):
        if not (0.0 < gamma < 1.0):
            raise ValueError("Parametr gamma musi należeć do przedziału (0, 1).")
        self.tokenizer = tokenizer
        self.vocab_size = len(tokenizer)
        self.gamma = gamma
        self.hash_key = hash_key
        self.z_threshold = z_threshold
        self.ignore_repeated_bigrams = ignore_repeated_bigrams
        self._greenlist_cache: Dict[int, Set[int]] = {}

    def clear_cache(self) -> None:
        """Czyści pamięć podręczną zbiorów Green List."""
        self._greenlist_cache.clear()

    def _get_greenlist_set(self, prev_token_id: int) -> Set[int]:
        """Zwraca Green List jako zbiór Python `set` (wyszukiwanie w czasie O(1))."""
        if prev_token_id not in self._greenlist_cache:
            green_tensor = get_greenlist_ids(
                prev_token_id=prev_token_id,
                vocab_size=self.vocab_size,
                gamma=self.gamma,
                hash_key=self.hash_key,
                device=None,
            )
            self._greenlist_cache[prev_token_id] = set(green_tensor.tolist())
        return self._greenlist_cache[prev_token_id]

    def compute_z_score(self, green_token_count: int, total_tokens_scored: int) -> float:
        """
        Oblicza statystykę testową z-score:
            z = (|s|_G - gamma * T) / sqrt(T * gamma * (1 - gamma))
        """
        if total_tokens_scored <= 0:
            return 0.0
        expected_count = self.gamma * total_tokens_scored
        variance = total_tokens_scored * self.gamma * (1.0 - self.gamma)
        return (green_token_count - expected_count) / math.sqrt(variance)

    @staticmethod
    def compute_p_value(z_score: float) -> float:
        """
        Oblicza jednostronną wartość p-value dla rozkładu normalnego N(0, 1):
            p = 1 - Phi(z) = 0.5 * erfc(z / sqrt(2))
        Określa prawdopodobieństwo uzyskania wyniku >= z przypadkiem (dla tekstu bez znaku).
        """
        return 0.5 * math.erfc(z_score / math.sqrt(2.0))

    def detect_tokens(
        self,
        token_ids: List[int],
        first_prev_token_id: Optional[int] = None,
    ) -> Dict:
        """
        Ocenia obecność znaku wodnego na podstawie listy ID tokenów.
        Jeśli `first_prev_token_id` nie jest podane (standardowa detekcja z samego tekstu),
        pierwszy token tekstu (token_ids[0]) służy jako kontekst dla drugiego tokenu (token_ids[1]).
        """
        seq = [int(t) for t in token_ids]
        if first_prev_token_id is not None:
            pairs: List[Tuple[int, int]] = [(int(first_prev_token_id), seq[0])] + [
                (seq[i - 1], seq[i]) for i in range(1, len(seq))
            ]
        else:
            if len(seq) < 2:
                return {
                    "num_tokens_scored": 0,
                    "green_tokens": 0,
                    "red_tokens": 0,
                    "green_fraction": 0.0,
                    "z_score": 0.0,
                    "p_value": 1.0,
                    "is_watermarked": False,
                    "token_flags": [],
                }
            pairs = [(seq[i - 1], seq[i]) for i in range(1, len(seq))]

        seen_bigrams: Set[Tuple[int, int]] = set()
        green_count = 0
        scored_count = 0
        token_flags: List[Dict] = []

        for prev_id, curr_id in pairs:
            if self.ignore_repeated_bigrams:
                bigram = (prev_id, curr_id)
                if bigram in seen_bigrams:
                    continue
                seen_bigrams.add(bigram)

            green_set = self._get_greenlist_set(prev_id)
            is_green = curr_id in green_set
            if is_green:
                green_count += 1
            scored_count += 1

            token_flags.append(
                {
                    "token_id": curr_id,
                    "token_str": self.tokenizer.decode([curr_id]),
                    "is_green": is_green,
                }
            )

        z_val = self.compute_z_score(green_count, scored_count)
        p_val = self.compute_p_value(z_val)

        return {
            "num_tokens_scored": scored_count,
            "green_tokens": green_count,
            "red_tokens": scored_count - green_count,
            "green_fraction": round(green_count / max(scored_count, 1), 4),
            "z_score": round(z_val, 4),
            "p_value": float(f"{p_val:.4e}"),
            "is_watermarked": bool(z_val >= self.z_threshold),
            "token_flags": token_flags,
        }

    def detect_text(self, text: str) -> Dict:
        """
        Główna metoda detektora przyjmująca surowy tekst (str).
        Tokenizuje tekst i zwraca statystyki z-score, p-value oraz decyzję detektora.
        """
        if not text or not text.strip():
            return self.detect_tokens([])
        token_ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return self.detect_tokens(token_ids)
