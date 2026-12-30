import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from generate_act_scale_shift import get_act_scales, get_act_shifts, main, parse_args
from gen_model_answer import reorg_answer_file, run_eval


def build_model_and_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    return model, tokenizer


if __name__ == "__main__":
    main()
