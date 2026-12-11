"""Check fixed beams, raw reranking, and the VoxTLM inference entry point."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from espnet2.bin.lm_inference import CachedOPTBatchBeamSearch, GenerateText, get_parser
from espnet2.legacy.nets.scorer_interface import BatchScorerInterface
from espnet2.lm.huggingface_pretrained_opt_lm import HuggingfaceOPTModel
from espnet2.lm.trad_beam_search import TRADBeamSearch
from espnet2.tasks.lm import LMTask


class ScriptedLM(BatchScorerInterface):
    def batch_score(self, ys, states, xs):
        scores = {
            (): [-10.0, -0.1, -0.11, -0.01],
            (1,): [-10.0, -0.1, -0.9, -0.8],
            (2,): [-10.0, -0.15, -0.1, -0.005],
            (1, 3): [-10.0, -0.1, -0.9, -0.8],
        }
        generated = [tuple(row[2:]) for row in ys.tolist()]
        for prefix, state in zip(generated, states):
            assert state == (prefix[:-1] if prefix else None)
        return xs.new_tensor([scores[prefix] for prefix in generated]), generated

    def score(self, y, state, x):
        scores, states = self.batch_score(y[None], [state], x)
        return scores[0], states[0]


def test_trad_bs_retains_independent_beams_and_reranks_raw_scores():
    beam = TRADBeamSearch(
        scorers={"lm": ScriptedLM()},
        weights={"lm": 1.0},
        beam_size=2,
        vocab_size=4,
        sos=3,
        eos=3,
    )
    beam.set_hyp_primer([3, 1])
    outputs = beam(torch.zeros(1, 1), maxlenratio=-3, minlenratio=-1)
    # Prompt token 1 is exempt from the recent-token penalty. The initial EOS
    # is masked, and cross-beam diversity makes slot 2 start with token 2.
    assert [hyp.yseq.tolist() for hyp in outputs] == [[3, 1, 2, 3], [3, 1, 1, 3]]
    assert [hyp.score for hyp in outputs] == pytest.approx([-0.115, -0.9])
    assert all(hyp.states == {} for hyp in outputs)


def test_trad_bs_releases_eos_states_and_keeps_capped_tokens():
    class FinishAtDifferentSteps(ScriptedLM):
        def batch_score(self, ys, states, xs):
            generated = [tuple(row[2:]) for row in ys.tolist()]
            if generated == [(), ()]:
                return xs.new_tensor([[-10.0, -0.1, -0.2, -2.0]] * 2), generated
            assert generated in [[(1,), (2,)], [(2, 1)]]
            if len(generated) == 2:
                assert states == [(), ()]
                scores = [[-10.0, -0.4, -0.4, -0.01], [-10.0, -0.1, -0.4, -2.0]]
            else:
                assert states == [(2,)]
                scores = [[-10.0, -0.3, -0.3, -9.0]]
            return xs.new_tensor(scores), generated

    beam = TRADBeamSearch(
        scorers={"lm": FinishAtDifferentSteps()},
        weights={"lm": 1.0},
        beam_size=2,
        vocab_size=4,
        sos=3,
        eos=3,
    )
    beam.set_hyp_primer([3, 1])
    outputs = beam(torch.zeros(1, 1), maxlenratio=-3, minlenratio=-1)
    assert [hyp.yseq.tolist() for hyp in outputs] == [[3, 1, 1, 3], [3, 1, 2, 1, 1, 3]]
    assert [hyp.score for hyp in outputs] == pytest.approx([-0.11, -0.6])


@pytest.mark.parametrize("recipe", ["voxtlm_v1/lm1", "voxtlm_v2/lm1_k2000_Bal"])
def test_recipe_config_selects_trad_with_cache(monkeypatch, recipe):
    class DummyOPT(HuggingfaceOPTModel):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.use_kv_cache = False

    inner = DummyOPT()
    model = torch.nn.Module()
    model.lm, model.sos_ids, model.eos_id = inner, [3], 3
    monkeypatch.setattr(
        LMTask,
        "build_model_from_file",
        lambda *args: (
            model,
            SimpleNamespace(
                token_list=["<blank>", "a", "<unk>", "<sos/eos>"],
                token_type="char",
                bpemodel=None,
            ),
        ),
    )
    config = Path("egs2") / recipe / "conf/decode_lm_tts.yaml"
    args = get_parser().parse_args(
        [
            "--config",
            str(config),
            "--output_dir",
            "unused",
            "--data_path_and_name_and_type",
            "unused,text,text",
        ]
    )
    opts = dict(use_kv_cache=args.use_kv_cache, use_trad_bs=args.use_trad_bs)
    assert isinstance(GenerateText(beam_size=5, **opts).beam_search, TRADBeamSearch)
    assert inner.use_kv_cache
    assert isinstance(
        GenerateText(beam_size=1, **opts).beam_search, CachedOPTBatchBeamSearch
    )
