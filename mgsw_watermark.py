import math
from typing import Dict, Optional
import torch
from logits_processor import (
    KirchenbauerWatermarkLogitsProcessor,
    compute_shannon_entropy,
    compute_spike_entropy,
)


class MarginGuidedSelectiveWatermarkLogitsProcessor(KirchenbauerWatermarkLogitsProcessor):
    """
    Krok 10 & 11 (Rozwiązanie autorskie):
    Selektywne Znakowanie Minimalnej Ingerencji
    (ang. Margin-Guided Selective Watermarking — MGSW).

    Usprawnia bazowy algorytm Kirchenbauer et al. (2023) w trzech aspektach,
    przy zachowaniu 100% kompatybilności ze standardowym, ślepym detektorem
    statystycznym (`KirchenbauerWatermarkDetector`, brak konieczności dostępu do wag LLM):

    1. Bramka ochrony składni i faktów (Protected Red Zone):
       W każdym kroku wyznaczana jest luka logitowa między najlepszym tokenem z listy
       czerwonej a najlepszym tokenem z listy zielonej:
           gap_t = l_red_max - l_green_max
       Jeżeli `gap_t > max_gap_threshold` (czerwony faworyt dominuje o więcej niż
       dopuszczalny budżet jakościowy, np. składnia w kodzie Pythona lub twardy fakt),
       procesor całkowicie wstrzymuje ingerencję (`delta_t = 0.0`).

    2. Eliminacja zbędnego biasu (Free Green Zone):
       Jeżeli najlepszy token zielony ma już naturalnie bezpieczną przewagę nad
       najlepszym tokenem czerwonym (`gap_t <= -free_green_margin`), procesor również
       ustawia `delta_t = 0.0` — model naturalnie wybiera zielony token bez psucia rozkładu.

    3. Selektywne wzmocnienie wiarygodnych synonimów (Competitive Duel Zone):
       Gdy liderzy listy czerwonej i zielonej konkurują w oknie
       `-free_green_margin < gap_t <= max_gap_threshold`, procesor nakłada impuls
       `+boost_delta` WYŁĄCZNIE na zielone tokeny mieszczące się w oknie wiarygodności
       `l_t[k] >= l_max - max_gap_threshold` (oraz w `top_k_candidates`).
       Dzięki temu tanie zamiany synonimiczne są pewnie wykorzystywane, a ~76 000
       niepasujących słów z ogona słownika otrzymuje dokładnie `0.0` bonusu i nigdy
       nie zanieczyszcza rozkładu `top_p`.
    """

    def __init__(
        self,
        vocab_size: int,
        gamma: float = 0.5,
        hash_key: int = 15485863,
        boost_delta: float = 3.0,
        max_gap_threshold: float = 2.2,
        free_green_margin: float = 2.2,
        top_k_candidates: int = 32,
        record_stats: bool = True,
    ):
        if boost_delta < 0.0:
            raise ValueError("Parametr boost_delta musi być nieujemny.")
        if max_gap_threshold <= 0.0:
            raise ValueError("Parametr max_gap_threshold musi być dodatni.")
        if free_green_margin < 0.0:
            raise ValueError("Parametr free_green_margin musi być nieujemny.")
        if top_k_candidates < 1:
            raise ValueError("Parametr top_k_candidates musi wynosić co najmniej 1.")

        super().__init__(
            vocab_size=vocab_size,
            gamma=gamma,
            delta=boost_delta,
            hash_key=hash_key,
            record_stats=record_stats,
        )
        self.boost_delta = float(boost_delta)
        self.max_gap_threshold = float(max_gap_threshold)
        self.free_green_margin = float(free_green_margin)
        self.top_k_candidates = int(top_k_candidates)
        self._batch_stats: list = []

    def reset_batch_stats(self, batch_size: int) -> None:
        """Inicjalizuje liczniki stref decyzyjnych osobno dla każdego elementu batcha."""
        self._batch_stats = [
            {"steps": 0, "protected_red": 0, "free_green": 0, "competitive_duel": 0, "boosted_sum": 0}
            for _ in range(batch_size)
        ]

    def get_batch_item_diagnostics(self, batch_idx: int) -> Dict[str, float]:
        """Zwraca diagnostykę stref MGSW dla wskazanego elementu batcha."""
        if batch_idx >= len(self._batch_stats) or self._batch_stats[batch_idx]["steps"] == 0:
            return {
                "protected_red_ratio": 0.0,
                "free_green_ratio": 0.0,
                "competitive_duel_ratio": 0.0,
                "zero_intervention_ratio": 0.0,
                "mean_boosted_tokens": 0.0,
            }
        st = self._batch_stats[batch_idx]
        n = st["steps"]
        return {
            "protected_red_ratio": round(st["protected_red"] / n, 4),
            "free_green_ratio": round(st["free_green"] / n, 4),
            "competitive_duel_ratio": round(st["competitive_duel"] / n, 4),
            "zero_intervention_ratio": round((st["protected_red"] + st["free_green"]) / n, 4),
            "mean_boosted_tokens": round(st["boosted_sum"] / n, 2),
        }

    def _process_single_item(
        self,
        prev_token_id: int,
        row_scores: torch.FloatTensor,
        record_step: bool = False,
        batch_idx: Optional[int] = None,
    ) -> torch.FloatTensor:
        """
        Przetwarza pojedynczy wektor logitów (1 element batcha) zgodnie z regułami MGSW.
        """
        effective_vocab = row_scores.shape[-1]
        device = row_scores.device

        green_ids = self.get_greenlist_for_token(prev_token_id, device=device)
        green_ids = green_ids[green_ids < effective_vocab]

        green_mask = torch.zeros(effective_vocab, dtype=torch.bool, device=device)
        green_mask[green_ids] = True

        neg_inf = float("-inf")
        l_green = float(row_scores.masked_fill(~green_mask, neg_inf).max().item())
        l_red = float(row_scores.masked_fill(green_mask, neg_inf).max().item())

        if not (math.isfinite(l_green) and math.isfinite(l_red)):
            return row_scores

        gap = l_red - l_green
        l_max = max(l_red, l_green)

        applied_delta = 0.0
        num_boosted = 0
        out_scores = row_scores

        # Reguła 1: Czerwony faworyt dominuje powyżej dopuszczalnego budżetu (kod / twardy fakt)
        if gap > self.max_gap_threshold:
            zone = "protected_red"
        # Reguła 2: Zielony faworyt ma już bezpieczną przewagę -> darmowy zielony token
        elif gap <= -self.free_green_margin:
            zone = "free_green"
        # Reguła 3: Strefa pojedynku -> podbijamy wyłącznie wiarygodne zielone synonimy w oknie max_gap_threshold
        else:
            zone = "competitive_duel"
            if self.boost_delta > 0.0:
                k = min(self.top_k_candidates, effective_vocab)
                topk_vals, _ = torch.topk(row_scores, k=k)
                topk_cutoff = float(topk_vals[-1].item())
                window_cutoff = l_max - self.max_gap_threshold

                # Gwarantujemy objęcie najlepszego zielonego synonimu przy ścisłym odcięciu ogona słownika
                effective_cutoff = min(max(topk_cutoff, window_cutoff), l_green)
                candidate_mask = green_mask & (row_scores >= effective_cutoff)

                num_boosted = int(candidate_mask.sum().item())
                if num_boosted > 0:
                    applied_delta = self.boost_delta
                    out_scores = row_scores.clone()
                    out_scores[candidate_mask] += applied_delta

        if batch_idx is not None and batch_idx < len(self._batch_stats):
            st = self._batch_stats[batch_idx]
            st["steps"] += 1
            st[zone] += 1
            st["boosted_sum"] += num_boosted

        if record_step:
            row_2d = row_scores.unsqueeze(0)
            probs = torch.softmax(row_2d.float(), dim=-1)
            shannon_h = compute_shannon_entropy(row_2d)[0].item()
            spike_s = compute_spike_entropy(row_2d, modulus=1.0)[0].item()
            max_prob = torch.max(probs[0]).item()
            top1_id = int(torch.argmax(probs[0]).item())

            self.step_history.append(
                {
                    "step": len(self.step_history) + 1,
                    "prev_token_id": prev_token_id,
                    "top1_token_id": top1_id,
                    "shannon_entropy": round(shannon_h, 4),
                    "spike_entropy": round(spike_s, 4),
                    "max_prob": round(max_prob, 4),
                    "l_green_max": round(l_green, 4),
                    "l_red_max": round(l_red, 4),
                    "red_green_gap": round(gap, 4),
                    "zone": zone,
                    "applied_delta": round(applied_delta, 4),
                    "num_boosted_tokens": num_boosted,
                }
            )

        return out_scores

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        """
        Wywoływana automatycznie przez `model.generate()` w każdym kroku dekodowania.
        Obsługuje zarówno pojedyncze zapytania (batch_size=1), jak i przetwarzanie wsadowe.
        """
        batch_size = input_ids.shape[0]
        with torch.no_grad():
            if batch_size == 1:
                prev_id = int(input_ids[0, -1].item())
                out_row = self._process_single_item(
                    prev_token_id=prev_id,
                    row_scores=scores[0],
                    record_step=self.record_stats,
                )
                return out_row.unsqueeze(0)

            modified_scores = scores.clone()
            for b in range(batch_size):
                prev_id = int(input_ids[b, -1].item())
                modified_scores[b] = self._process_single_item(
                    prev_token_id=prev_id,
                    row_scores=scores[b],
                    record_step=(self.record_stats and b == 0),
                    batch_idx=b,
                )
            return modified_scores

    def get_mgsw_diagnostics(self) -> Dict[str, float]:
        """
        Zwraca szczegółowe statystyki diagnostyczne działania algorytmu MGSW:
        udział poszczególnych stref decyzyjnych, średni zaaplikowany bonus delta_t
        oraz średnią liczbę modyfikowanych tokenów w słowniku.
        """
        base_summary = self.get_summary_metrics()
        if not self.step_history:
            base_summary.update(
                {
                    "protected_red_ratio": 0.0,
                    "free_green_ratio": 0.0,
                    "competitive_duel_ratio": 0.0,
                    "zero_intervention_ratio": 0.0,
                    "mean_applied_delta": 0.0,
                    "mean_active_delta": 0.0,
                    "mean_boosted_tokens": 0.0,
                }
            )
            return base_summary

        n = len(self.step_history)
        n_prot = sum(1 for s in self.step_history if s.get("zone") == "protected_red")
        n_free = sum(1 for s in self.step_history if s.get("zone") == "free_green")
        n_duel = sum(1 for s in self.step_history if s.get("zone") == "competitive_duel")

        active_deltas = [s["applied_delta"] for s in self.step_history if s.get("applied_delta", 0.0) > 0.0]
        mean_all_delta = sum(s.get("applied_delta", 0.0) for s in self.step_history) / n
        mean_act_delta = (sum(active_deltas) / len(active_deltas)) if active_deltas else 0.0
        mean_boosted = sum(s.get("num_boosted_tokens", 0) for s in self.step_history) / n

        base_summary.update(
            {
                "protected_red_ratio": round(n_prot / n, 4),
                "free_green_ratio": round(n_free / n, 4),
                "competitive_duel_ratio": round(n_duel / n, 4),
                "zero_intervention_ratio": round((n_prot + n_free) / n, 4),
                "mean_applied_delta": round(mean_all_delta, 4),
                "mean_active_delta": round(mean_act_delta, 4),
                "mean_boosted_tokens": round(mean_boosted, 2),
            }
        )
        return base_summary
