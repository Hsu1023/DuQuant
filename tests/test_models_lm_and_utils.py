"""Characterization tests for models/models_utils.py and models/LMClass.py."""
from types import SimpleNamespace
from unittest.mock import patch
import torch
import torch.nn as nn

from models import models_utils as mu
from models import LMClass as lm_mod


class _DummyLM(mu.BaseLM):
    def __init__(self):
        super().__init__()
        self._vocab = {"a": 1, "b": 2, "c": 3, " ": 4, "d": 5, ".": 6}
        self._inv = {v: k for k, v in self._vocab.items()}

    @property
    def eot_token_id(self):
        return 0

    @property
    def max_length(self):
        return 8

    @property
    def max_gen_toks(self):
        return 4

    @property
    def batch_size(self):
        return 2

    @property
    def device(self):
        return torch.device("cpu")

    def tok_encode(self, string: str):
        return [self._vocab.get(ch, 1) for ch in string]

    def tok_decode(self, tokens):
        return "".join(self._inv.get(t, "?") for t in tokens)

    def _model_call(self, inps):
        bsz, seq = inps.shape
        logits = torch.full((bsz, seq, 8), -5.0)
        # Prefer next token = (inp % 5) + 1
        target = (inps % 5) + 1
        logits.scatter_(2, target.unsqueeze(-1), 5.0)
        return logits

    def _model_generate(self, context, max_length, eos_token_id):
        ext = torch.tensor([[2, 6, 3]], dtype=torch.long)
        return torch.cat([context, ext], dim=1)


def test_models_utils_helpers_and_baselm():
    # truncate_number
    x = torch.tensor([-1e-5, 1e-5, 0.2], requires_grad=True)
    y = mu.truncate_number(x, threshold=1e-3)
    assert torch.allclose(y.detach(), torch.tensor([-1e-3, 1e-3, 0.2]))
    y.sum().backward()
    assert torch.allclose(x.grad, torch.ones_like(x))

    # find_layers
    net = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Conv2d(1, 1, 1))
    found = mu.find_layers(net)
    assert set(found.keys()) == {"0", "2"}

    # Window, hash, parsing, reorderer, iter helpers
    assert mu.make_disjoint_window(([0, 1, 2], [1, 2])) == ([0, 1], [1, 2])
    assert len(mu.hash_args("loglikelihood", ("a", "b"))) == 64
    assert mu.simple_parse_args_string("a=1,b=two") == {"a": "1", "b": "two"}
    assert mu.simple_parse_args_string("   ") == {}
    wins = list(mu.get_rolling_token_windows([1, 2, 3, 4, 5], prefix_token=0, max_seq_len=3, context_len=1))
    assert wins == [([0, 1, 2], [1, 2, 3]), ([2, 3, 4], [4, 5])]
    assert list(mu.join_iters([[1, 2], [3]])) == [1, 2, 3]
    assert list(mu.chunks([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]
    assert sorted(len(g) for g in mu.group([1, 2, 3, 4], lambda v: v % 2)) == [2, 2]

    ro = mu.Reorderer(["bb", "a", "ccc", "a"], lambda s: len(s))
    reordered = ro.get_reordered()
    assert reordered == ["a", "bb", "ccc"]
    assert ro.get_original([10, 20, 30]) == [20, 10, 30, 10]

    # CacheHook + BaseLM methods
    store = SimpleNamespace(dbdict={})
    lm = _DummyLM()
    lm.set_cache_hook(mu.CacheHook(store))
    ll = lm.loglikelihood([("a", "b"), ("", "a")])
    assert len(ll) == 2 and all(isinstance(v[0], float) and isinstance(v[1], bool) for v in ll)
    assert ll[0][1] is True  # a=1 -> next preferred is 2='b'
    assert len(store.dbdict) == 2

    roll = lm.loglikelihood_rolling([("abcab",)])
    assert len(roll) == 1 and isinstance(roll[0], float)

    gen = lm.greedy_until([("ab", ".")])
    assert gen == ["b"]


def test_lmclass_wrapper_with_mocked_hf():
    class _FakeTok:
        vocab_size = 16
        eos_token = "</s>"
        eos_token_id = 2

        def encode(self, s, add_special_tokens=False):
            return [ord(c) % 16 for c in s]

        def __call__(self, strings, padding=True, add_special_tokens=False, return_tensors="pt"):
            return {"input_ids": torch.ones((len(strings), 3), dtype=torch.long)}

        def batch_decode(self, tokens, skip_special_tokens=True):
            return ["ok"]

    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(max_position_embeddings=32)

        def forward(self, inps):
            return {"logits": torch.zeros(inps.shape[0], inps.shape[1], 16)}

        def generate(self, context, max_length, eos_token_id, do_sample=False):
            return torch.cat([context, torch.ones((context.shape[0], 2), dtype=torch.long)], dim=1)

    args = SimpleNamespace(model="fake/llama", batch_size=2, attn_implementation="eager")
    with patch.object(lm_mod.AutoConfig, "from_pretrained", return_value=SimpleNamespace()), \
         patch.object(lm_mod.AutoTokenizer, "from_pretrained", return_value=_FakeTok()), \
         patch.object(lm_mod.AutoModelForCausalLM, "from_pretrained", return_value=_FakeModel()):
        obj = lm_mod.LMClass(args)
        assert obj.eot_token == "</s>"
        assert obj.eot_token_id == 2
        assert obj.max_length == 32
        assert obj.max_gen_toks == 256
        assert obj.batch_size == 2
        assert obj.tok_encode("ab") == [ord("a") % 16, ord("b") % 16]
        assert obj.tok_encode_batch(["a", "b"])["input_ids"].shape == (2, 3)
        assert obj.tok_decode([[1, 2]]) == ["ok"]
        inp = torch.ones((2, 4), dtype=torch.long)
        assert obj._model_call(inp).shape == (2, 4, 16)
        batched = obj.model_batched_set([inp])
        assert len(batched) == 1 and batched[0].shape == (2, 4, 16)
        gen = obj._model_generate(inp, max_length=6, eos_token_id=2)
        assert gen.shape == (2, 6)
