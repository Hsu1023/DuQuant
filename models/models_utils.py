import abc
from abc import abstractmethod
import collections
import hashlib
import json
from typing import Iterable

import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm
import transformers

from models.transformation import TruncateFunction


def truncate_number(number, threshold=1e-3):
    return TruncateFunction.apply(number, threshold)


def find_layers(module, layers=(nn.Conv2d, nn.Linear, transformers.Conv1D), name=""):
    if type(module) in layers:
        return {name: module}
    res = {}
    for child_name, child in module.named_children():
        full = f"{name}.{child_name}" if name else child_name
        res.update(find_layers(child, layers=layers, name=full))
    return res


class CacheHook:
    def __init__(self, cachinglm):
        self.dbdict = None if cachinglm is None else cachinglm.dbdict

    def add_partial(self, attr, req, res):
        if self.dbdict is not None:
            self.dbdict[hash_args(attr, req)] = res


class LM(abc.ABC):
    def __init__(self):
        self.cache_hook = CacheHook(None)

    @abstractmethod
    def loglikelihood(self, requests): ...

    @abstractmethod
    def loglikelihood_rolling(self, requests): ...

    @abstractmethod
    def greedy_until(self, requests): ...

    @classmethod
    def create_from_arg_string(cls, additional_config=None):
        cfg = {k: v for k, v in (additional_config or {}).items() if v is not None}
        return cls(**cfg)

    def set_cache_hook(self, cache_hook):
        self.cache_hook = cache_hook


class BaseLM(LM):
    @property
    @abstractmethod
    def eot_token_id(self): ...

    @property
    @abstractmethod
    def max_length(self): ...

    @property
    @abstractmethod
    def max_gen_toks(self): ...

    @property
    @abstractmethod
    def batch_size(self): ...

    @property
    @abstractmethod
    def device(self): ...

    @abstractmethod
    def tok_encode(self, string: str): ...

    @abstractmethod
    def tok_decode(self, tokens: Iterable[int]): ...

    @abstractmethod
    def _model_generate(self, context, max_length, eos_token_id): ...

    @abstractmethod
    def _model_call(self, inps): ...

    def loglikelihood(self, requests):
        reqs = [
            ((ctx, cont), [self.eot_token_id] if ctx == "" else self.tok_encode(ctx), self.tok_encode(cont))
            for ctx, cont in requests
        ]
        return self._loglikelihood_tokens(reqs)

    def loglikelihood_rolling(self, requests):
        out = []
        for (string,) in tqdm(requests):
            wins = [
                (None,) + make_disjoint_window(w)
                for w in get_rolling_token_windows(self.tok_encode(string), self.eot_token_id, self.max_length, 1)
            ]
            out.append(sum(x[0] for x in self._loglikelihood_tokens(wins, disable_tqdm=True)))
        return out

    def _loglikelihood_tokens(self, requests, disable_tqdm=False):
        res = []
        re_ord = Reorderer(requests, lambda x: (-len(x[1] + x[2]), tuple(x[1] + x[2])))
        for chunk in chunks(tqdm(re_ord.get_reordered(), disable=disable_tqdm), self.batch_size):
            inps, conts, inplens, pad_len = [], [], [], None
            for _, ctx_enc, cont_enc in chunk:
                assert len(ctx_enc) > 0 and 0 < len(cont_enc) <= self.max_length
                inp = torch.tensor((ctx_enc + cont_enc)[-(self.max_length + 1) :][:-1], dtype=torch.long, device=self.device)
                inplen = inp.shape[0]
                pad_len = inplen if pad_len is None else pad_len
                if pad_len > inplen:
                    inp = torch.cat([inp, torch.zeros(pad_len - inplen, dtype=torch.long, device=inp.device)], dim=0)
                inps.append(inp.unsqueeze(0))
                conts.append(cont_enc)
                inplens.append(inplen)

            batched = torch.cat(inps, dim=0).to(self.device)
            multi_logits = F.log_softmax(self._model_call(batched), dim=-1).cpu()
            for (cache_key, _, _), logits, inplen, cont_toks in zip(chunk, multi_logits, inplens, conts):
                logits = logits[inplen - len(cont_toks) : inplen].unsqueeze(0)
                cont_t = torch.tensor(cont_toks, dtype=torch.long).unsqueeze(0)
                max_equal = bool((logits.argmax(dim=-1) == cont_t).all())
                ll = float(torch.gather(logits, 2, cont_t.unsqueeze(-1)).squeeze(-1).sum())
                ans = (ll, max_equal)
                if cache_key is not None:
                    self.cache_hook.add_partial("loglikelihood", cache_key, ans)
                res.append(ans)
        return re_ord.get_original(res)

    def greedy_until(self, requests):
        res = []
        re_ord = Reorderer(requests, lambda x: (len(self.tok_encode(x[0])), x[0], str(x[1])))
        for context, until in tqdm(re_ord.get_reordered()):
            if isinstance(until, str):
                until = [until]
            stop_ids = self.tok_encode(until[0]) if until else []
            primary_until = stop_ids[0] if len(stop_ids) == 1 else self.eot_token_id
            ctx = self.tok_encode(context) or [self.eot_token_id]
            budget = min(self.max_gen_toks, self.max_length - 1)
            ctx_enc = torch.tensor([ctx[-(self.max_length - budget):]], device=self.device)
            cont = self._model_generate(ctx_enc, ctx_enc.shape[1] + budget, primary_until)
            s = self.tok_decode(cont[0].tolist()[ctx_enc.shape[1] :])
            for term in until:
                s = s.split(term)[0]
            self.cache_hook.add_partial("greedy_until", (context, until), s)
            res.append(s)
        return re_ord.get_original(res)


def make_disjoint_window(pair):
    a, b = pair
    return a[: len(a) - (len(b) - 1)], b


def hash_args(attr, args):
    return hashlib.sha256(json.dumps([attr] + list(args)).encode("utf-8")).hexdigest()


def simple_parse_args_string(args_string):
    s = args_string.strip()
    return dict(arg.split("=") for arg in s.split(",")) if s else {}


def get_rolling_token_windows(token_list, prefix_token, max_seq_len, context_len):
    assert 1 <= context_len <= max_seq_len
    if not token_list:
        return
    pred_len = max_seq_len - context_len + 1
    first = min(max_seq_len, len(token_list))
    yield ([prefix_token] + token_list[: first - 1], token_list[:first])
    predicted = first
    while predicted < len(token_list):
        step = min(len(token_list) - predicted, pred_len)
        end = predicted + step
        yield (token_list[end - max_seq_len - 1 : end - 1], token_list[end - step : end])
        predicted = end


class Reorderer:
    def __init__(self, arr, fn):
        self.size = len(arr)
        grouped = group(list(enumerate(arr)), lambda x: fn(x[1]))
        self.arr = sorted(([y[0] for y in g], g[0][1]) for g in grouped)
        self.arr.sort(key=lambda x: fn(x[1]))

    def get_reordered(self):
        return [x[1] for x in self.arr]

    def get_original(self, newarr):
        res, cov = [None] * self.size, [False] * self.size
        for (inds, _), v in zip(self.arr, newarr):
            for idx in inds:
                res[idx], cov[idx] = v, True
        assert all(cov)
        return res


def join_iters(iters):
    for it in iters:
        yield from it


def chunks(iter, n):
    buf = []
    for x in iter:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


def group(arr, fn):
    res = collections.defaultdict(list)
    for ob in arr:
        res[fn(ob)].append(ob)
    return list(res.values())
