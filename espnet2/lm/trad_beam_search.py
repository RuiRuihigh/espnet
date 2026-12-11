"""Temporal Repetition Aware Diverse Beam Search for LM-based TTS."""

import math
from typing import List

import torch

from espnet2.legacy.nets.beam_search import BeamSearch, Hypothesis
from espnet2.legacy.nets.scorer_interface import BatchScorerInterface


class TRADBeamSearch(BeamSearch):
    """Extend each beam independently and rerank with original LM scores.

    Implements Eq. (5) of Tu et al. (ICASSP 2025, arXiv:2408.16373).
    The default penalties are those used for CosyVoice in the paper.
    """

    def __init__(
        self, *, window: int = 50, alpha: float = 15.0, beta: float = 10.0, **kwargs
    ):
        super().__init__(**kwargs)
        if (
            window <= 0
            or not math.isfinite(alpha)
            or not math.isfinite(beta)
            or min(alpha, beta) < 1.0
        ):
            raise ValueError(
                "TRAD-BS needs a positive window and finite penalties >= 1"
            )
        if (
            not isinstance(self.full_scorers.get("lm"), BatchScorerInterface)
            or self.weights["lm"] != 1.0
            or self.part_scorers
            or self.full_scorers.keys() - {"lm", "length_bonus"}
        ):
            raise ValueError("TRAD-BS supports a batch LM scorer and length bias")
        self.window = window
        self.alpha = alpha
        self.beta = beta

    def _select_tokens(self, logp, recent, allow_eos):
        temporal = torch.ones_like(logp)
        temporal.scatter_(1, recent, self.alpha)
        penalized = logp * temporal
        if not allow_eos:
            penalized[:, self.eos] = -torch.inf
        cross_beam = torch.ones_like(logp[0])
        choices = []
        for row in penalized:
            token = (row * cross_beam).argmax().reshape(1)
            choices.append(token)
            # Earlier selections form a set. A repeated selection adds beta once.
            cross_beam.scatter_(0, token, self.beta)
        return torch.cat(choices)

    def forward(
        self, x: torch.Tensor, maxlenratio: float = 0.0, minlenratio: float = 0.0
    ) -> List[Hypothesis]:
        """Decode a single prompt with fixed maximum and minimum token counts."""
        limit, minimum = -int(maxlenratio), -int(minlenratio)
        if not 0 <= minimum < limit:
            raise ValueError("TRAD-BS requires fixed token bounds with 0 <= min < max")
        lm = self.full_scorers["lm"]
        prompt_ids = [self.sos] if self.hyp_primer is None else self.hyp_primer
        if not prompt_ids:
            raise ValueError("TRAD-BS requires a non-empty prompt")
        prompt = torch.as_tensor(prompt_ids, dtype=torch.long, device=x.device)
        prefixes = prompt.expand(self.beam_size, -1)
        scores = x.new_zeros(self.beam_size)
        slots = list(range(self.beam_size))
        states = [lm.init_state(x) for _ in slots]
        finished = []
        length_weight = self.weights.get("length_bonus", 0.0)

        for step in range(limit):
            logp, next_states = lm.batch_score(prefixes, states, x)
            recent = prefixes[
                :, max(len(prompt_ids), prefixes.shape[1] - self.window) :
            ]
            tokens = self._select_tokens(logp, recent, allow_eos=step >= minimum)
            scores += logp.gather(1, tokens[:, None]).squeeze(1)
            prefixes = torch.cat((prefixes, tokens[:, None]), dim=1)

            surviving = []
            for index, token in enumerate(tokens.tolist()):
                if token != self.eos and step + 1 < limit:
                    surviving.append(index)
                    continue
                seq = prefixes[index]
                if token != self.eos:
                    # The existing renderer removes the terminal EOS. At the
                    # length cap append it without changing the model score.
                    seq = torch.cat((seq, seq.new_tensor([self.eos])))
                logp_sum = float(scores[index])
                hyp = Hypothesis(
                    yseq=seq,
                    score=logp_sum + length_weight * (step + 1),
                    scores={"lm": logp_sum},
                )
                finished.append((slots[index], hyp))

            if not surviving:
                break
            states = next_states
            if len(surviving) < len(slots):
                prefixes = prefixes[surviving]
                scores = scores[surviving]
                slots = [slots[index] for index in surviving]
                states = [states[index] for index in surviving]

        return [
            hyp
            for _, hyp in sorted(finished, key=lambda item: (-item[1].score, item[0]))
        ]
