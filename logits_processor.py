from typing import Dict, List, Optional
import torch
from transformers import LogitsProcessor


def compute_shannon_entropy(logits: torch.FloatTensor) -> torch.Tensor:
    """
    Oblicza entropię Shannona H(p) = -sum(p_i * log(p_i)) w natach
    dla rozkładu prawdopodobieństwa wyznaczonego z surowych logitów.
    Używa torch.special.entr, aby uniknąć NaN (0 * -inf), gdy np. token EOS jest zamaskowany.
    """
    probs = torch.softmax(logits.float(), dim=-1)
    entropy = torch.sum(torch.special.entr(probs), dim=-1)
    return entropy


def compute_spike_entropy(logits: torch.FloatTensor, modulus: float = 1.0) -> torch.Tensor:
    """
    Oblicza tzw. Spike Entropy S(p, z) = sum(p_i / (1 + z * p_i)) z pracy
    Kirchenbauer et al. (2023), która mierzy podatność rozkładu na znak wodny.
    Im wyższa wartość S, tym łatwiej ukryć znak wodny w danym kroku.
    """
    probs = torch.softmax(logits.float(), dim=-1)
    spike = torch.sum(probs / (1.0 + modulus * probs), dim=-1)
    return spike


def inspect_top_k_tokens(
    logits: torch.FloatTensor,
    tokenizer,
    k: int = 5,
    temperature: float = 1.0,
) -> List[Dict]:
    """
    Zwraca listę top-k najbardziej prawdopodobnych tokenów wraz z ich surowymi
    logitami oraz prawdopodobieństwami po nałożeniu temperatury i funkcji softmax.
    """
    scaled_logits = logits.float() / max(temperature, 1e-6)
    probs = torch.softmax(scaled_logits, dim=-1)

    top_probs, top_indices = torch.topk(probs[0], k=k)
    top_raw_logits = logits[0, top_indices]

    candidates = []
    for rank in range(k):
        token_id = int(top_indices[rank].item())
        candidates.append(
            {
                "rank": rank + 1,
                "token_id": token_id,
                "token_str": repr(tokenizer.decode([token_id])),
                "raw_logit": round(float(top_raw_logits[rank].item()), 4),
                "probability": round(float(top_probs[rank].item()), 4),
            }
        )
    return candidates


def get_greenlist_ids(
    prev_token_id: int,
    vocab_size: int,
    gamma: float = 0.5,
    hash_key: int = 15485863,
    device: Optional[torch.device] = None,
) -> torch.LongTensor:
    """
    Krok 5 & 6: Deterministyczny podział słownika na Green List i Red List
    zgodnie z algorytmem Kirchenbauer et al. (2023).

    Na podstawie ID poprzedniego tokenu (`prev_token_id`) oraz tajnego klucza (`hash_key`)
    inicjalizuje generator pseudolosowy na CPU (dla 100% zgodności między CPU/MPS/CUDA),
    tasuje słownik i zwraca pierwsze `int(vocab_size * gamma)` indeksów jako Green List.
    """
    seed = (hash_key * max(int(prev_token_id), 1)) % (2**63 - 1)
    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)

    greenlist_size = int(vocab_size * gamma)
    vocab_permutation = torch.randperm(vocab_size, device="cpu", generator=rng)
    greenlist_ids = vocab_permutation[:greenlist_size]

    if device is not None and device.type != "cpu":
        return greenlist_ids.to(device)
    return greenlist_ids


class WatermarkLogitsProcessorSkeleton(LogitsProcessor):
    """
    Krok 4: Szkielet klasy modyfikującej rozkład prawdopodobieństw tokenów.
    Dziedziczy po `transformers.LogitsProcessor` i jest wywoływany automatycznie
    przez `model.generate()` przed wylosowaniem każdego kolejnego tokenu.
    """

    def __init__(
        self,
        vocab_size: int,
        delta: float = 0.0,
        record_stats: bool = True,
    ):
        self.vocab_size = vocab_size
        self.delta = delta
        self.record_stats = record_stats
        self.step_history: List[Dict[str, float]] = []

    def reset_history(self) -> None:
        """Czyści historię statystyk przed nową generacją."""
        self.step_history.clear()

    def _get_candidate_subset(self, input_ids: torch.LongTensor) -> Optional[torch.LongTensor]:
        """
        Miejsce na algorytm wyboru listy uprzywilejowanych tokenów (Green List) w Kroku 5.
        W szkielecie (Krok 4), gdy delta > 0, testowo wybieramy parzyste ID tokenów.
        """
        if self.delta == 0.0:
            return None
        return torch.arange(0, self.vocab_size, 2, device=input_ids.device, dtype=torch.long)

    def _apply_logit_bias(
        self,
        scores: torch.FloatTensor,
        subset_ids: Optional[torch.LongTensor],
    ) -> torch.FloatTensor:
        """
        Modyfikuje wektor logitów poprzez dodanie stałej `delta` do wybranych tokenów.
        """
        if subset_ids is None or self.delta == 0.0:
            return scores
        modified_scores = scores.clone()
        modified_scores[:, subset_ids] += self.delta
        return modified_scores

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        """
        Główna metoda wywoływana w każdym kroku generacji tokenu.
        """
        effective_vocab = scores.shape[-1]

        if self.record_stats:
            with torch.no_grad():
                probs = torch.softmax(scores.float(), dim=-1)
                shannon_h = compute_shannon_entropy(scores)[0].item()
                spike_s = compute_spike_entropy(scores, modulus=1.0)[0].item()
                max_prob = torch.max(probs[0]).item()
                top1_id = int(torch.argmax(probs[0]).item())
                prev_id = int(input_ids[0, -1].item())

                self.step_history.append(
                    {
                        "step": len(self.step_history) + 1,
                        "prev_token_id": prev_id,
                        "top1_token_id": top1_id,
                        "shannon_entropy": round(shannon_h, 4),
                        "spike_entropy": round(spike_s, 4),
                        "max_prob": round(max_prob, 4),
                    }
                )

        subset_ids = self._get_candidate_subset(input_ids)
        if subset_ids is not None:
            subset_ids = subset_ids[subset_ids < effective_vocab]
        modified_scores = self._apply_logit_bias(scores, subset_ids)

        return modified_scores

    def get_summary_metrics(self) -> Dict[str, float]:
        """Zwraca zagregowane statystyki entropii i pewności modelu dla całej wygenerowanej odpowiedzi."""
        if not self.step_history:
            return {
                "num_steps": 0,
                "mean_shannon_entropy": 0.0,
                "mean_spike_entropy": 0.0,
                "mean_max_prob": 0.0,
                "low_entropy_steps_ratio": 0.0,
            }

        n = len(self.step_history)
        mean_h = sum(s["shannon_entropy"] for s in self.step_history) / n
        mean_s = sum(s["spike_entropy"] for s in self.step_history) / n
        mean_p = sum(s["max_prob"] for s in self.step_history) / n
        deterministic_ratio = sum(1 for s in self.step_history if s["max_prob"] > 0.8) / n

        return {
            "num_steps": n,
            "mean_shannon_entropy": round(mean_h, 4),
            "mean_spike_entropy": round(mean_s, 4),
            "mean_max_prob": round(mean_p, 4),
            "low_entropy_steps_ratio": round(deterministic_ratio, 4),
        }


class KirchenbauerWatermarkLogitsProcessor(WatermarkLogitsProcessorSkeleton):
    """
    Krok 5: Pełna implementacja procesora znaku wodnego (Soft Watermark)
    wg Kirchenbauer et al. (2023) "A Watermark for Large Language Models".

    W każdym kroku t:
    1. Pobiera ostatni wygenerowany token s_{t-1} = input_ids[0, -1].
    2. Wyznacza pseudolosową listę Green List G_t o rozmiarze gamma * vocab_size.
    3. Dodaje bias +delta do logitów tokenów należących do G_t:
       l_t[v] <- l_t[v] + delta  dla v in G_t.
    """

    def __init__(
        self,
        vocab_size: int,
        gamma: float = 0.5,
        delta: float = 2.0,
        hash_key: int = 15485863,
        record_stats: bool = True,
    ):
        if not (0.0 < gamma < 1.0):
            raise ValueError("Parametr gamma musi należeć do przedziału (0, 1).")
        super().__init__(vocab_size=vocab_size, delta=delta, record_stats=record_stats)
        self.gamma = gamma
        self.hash_key = hash_key
        self._greenlist_cache: Dict[int, torch.LongTensor] = {}

    def clear_cache(self) -> None:
        """Czyści pamięć podręczną list Green List."""
        self._greenlist_cache.clear()

    def get_greenlist_for_token(
        self,
        prev_token_id: int,
        device: Optional[torch.device] = None,
    ) -> torch.LongTensor:
        """Zwraca Green List dla podanego tokenu poprzedzającego (z wykorzystaniem cache)."""
        if prev_token_id not in self._greenlist_cache:
            # Przechowujemy w cache wersję CPU, a przy użyciu przenosimy na docelowe urządzenie
            self._greenlist_cache[prev_token_id] = get_greenlist_ids(
                prev_token_id=prev_token_id,
                vocab_size=self.vocab_size,
                gamma=self.gamma,
                hash_key=self.hash_key,
                device=None,
            )
        green_cpu = self._greenlist_cache[prev_token_id]
        if device is not None and device.type != "cpu":
            return green_cpu.to(device)
        return green_cpu

    def _get_candidate_subset(self, input_ids: torch.LongTensor) -> Optional[torch.LongTensor]:
        """
        Nadpisuje metodę ze szkieletu (Krok 4): zamiast parzystych indeksów
        wyznacza właściwą pseudolosową listę Green List zależną od poprzedniego tokenu.
        """
        if self.delta == 0.0:
            return None
        prev_token_id = int(input_ids[0, -1].item())
        return self.get_greenlist_for_token(prev_token_id, device=input_ids.device)

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        if input_ids.shape[0] == 1:
            return super().__call__(input_ids, scores)

        effective_vocab = scores.shape[-1]
        if self.delta == 0.0:
            return scores

        modified_scores = scores.clone()
        for b in range(input_ids.shape[0]):
            prev_id = int(input_ids[b, -1].item())
            green_ids = self.get_greenlist_for_token(prev_id, device=input_ids.device)
            green_ids = green_ids[green_ids < effective_vocab]
            modified_scores[b, green_ids] += self.delta
        return modified_scores

    def count_green_tokens(
        self,
        generated_ids: torch.LongTensor,
        first_prev_token_id: int,
    ) -> Dict[str, float]:
        """
        Funkcja pomocnicza do weryfikacji Kroku 5: sprawdza, ile spośród
        wygenerowanych tokenów faktycznie trafiło na swoją listę Green List.
        """
        seq = [int(x) for x in generated_ids.tolist()]
        if not seq:
            return {"num_tokens": 0, "green_tokens": 0, "green_fraction": 0.0}

        green_count = 0
        prev_id = int(first_prev_token_id)
        for token_id in seq:
            green_ids = self.get_greenlist_for_token(prev_id, device=None)
            # Sprawdzenie przynależności tokenu do Green List
            if bool((green_ids == token_id).any().item()):
                green_count += 1
            prev_id = token_id

        total = len(seq)
        return {
            "num_tokens": total,
            "green_tokens": green_count,
            "green_fraction": round(green_count / total, 4),
            "expected_random_fraction": self.gamma,
        }
