import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .models_utils import BaseLM, find_layers


class LMClass(BaseLM):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = self.model_config = args.model
        self.batch_size_per_gpu = args.batch_size
        config = AutoConfig.from_pretrained(args.model, attn_implementation=args.attn_implementation)
        self.tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False, legacy=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model, config=config, device_map="cpu", torch_dtype=torch.float16
        )
        self.seqlen = self.model.config.max_position_embeddings
        self.model.eval()
        self.vocab_size = self.tokenizer.vocab_size
        print("vocab size: ", self.vocab_size)

    @property
    def eot_token(self) -> str:
        return self.tokenizer.eos_token

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        try:
            return self.gpt2.config.n_ctx
        except AttributeError:
            return self.model.config.max_position_embeddings

    @property
    def max_gen_toks(self):
        return 256

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    def tok_encode(self, string: str):
        return self.tokenizer.encode(string, add_special_tokens=False)

    def tok_encode_batch(self, strings):
        return self.tokenizer(strings, padding=True, add_special_tokens=False, return_tensors="pt")

    def tok_decode(self, tokens):
        if not len(tokens) or isinstance(tokens[0], int) or getattr(tokens, "ndim", None) == 1:
            return self.tokenizer.decode(tokens, skip_special_tokens=True)
        return self.tokenizer.batch_decode(tokens, skip_special_tokens=True)

    def _model_call(self, inps):
        with torch.no_grad():
            return self.model(inps)["logits"]

    def model_batched_set(self, inps):
        return [F.log_softmax(self._model_call(b), dim=-1).cpu() for b in inps]

    def _model_generate(self, context, max_length, eos_token_id):
        return self.model.generate(context, max_length=max_length, eos_token_id=eos_token_id, do_sample=False)
