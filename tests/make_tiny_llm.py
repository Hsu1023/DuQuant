"""Write an offline random HF checkpoint and two small UTF-8 corpora for CLI smoke tests."""
import argparse
from pathlib import Path

from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from test_llm_integration import FAMILIES, tiny_model


def make_fixture(directory, family):
    directory.mkdir(parents=True, exist_ok=False)
    model = tiny_model(family)
    words = ["<pad>", "<s>", "</s>", "<unk>", "A", "B", "C", "D", "one", "two", "three", "four"]
    words.extend(f"token{i}" for i in range(model.config.vocab_size - len(words)))
    backend = Tokenizer(models.WordLevel(dict(zip(words, range(len(words)))), unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="<s>", eos_token="</s>",
                                        pad_token="<pad>", unk_token="<unk>", model_max_length=256)
    model.config.save_pretrained(directory)
    save_file(model.state_dict(), directory / "model.safetensors", metadata={"format": "pt"})
    tokenizer.save_pretrained(directory)
    (directory / "calib.txt").write_text(" ".join(words[4:] * 3), encoding="utf8")
    (directory / "eval.txt").write_text(" ".join(words[:3:-1] * 2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--family", choices=FAMILIES, default="llama")
    args = p.parse_args()
    make_fixture(args.directory, args.family)
