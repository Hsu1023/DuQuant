"""Run the bundled harness, with local ARC-format records and a genuine random HF LM."""
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from make_tiny_llm import make_fixture
from main import _build_parser, _task_evaluator, evaluate
from models.LMClass import LMClass


def main():
    evaluator = _task_evaluator()
    from lm_eval import tasks
    from lm_eval.tasks.arc import ARCEasy

    assert Path(evaluator.__file__).resolve().parent == Path(__file__).resolve().parents[1] / "lm_eval"
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        model_dir = folder / "llama"
        make_fixture(model_dir, "llama")
        data = folder / "arc"
        data.mkdir()
        with (data / "test.jsonl").open("w") as test:
            for index, answer in enumerate("ABCD"):
                record = dict(id=str(index), question=f"token{index} one two",
                              choices=dict(text=["one", "two", "three", "four"]), answerKey=answer)
                print(json.dumps(record), file=test)

        class LocalARC(ARCEasy):
            DATASET_PATH = str(data)
            DATASET_NAME = None

        tasks.TASK_REGISTRY["local_arc"] = LocalARC
        tasks.ALL_TASKS.append("local_arc")
        args = _build_parser().parse_args(["--model", str(model_dir), "--tasks", "local_arc", "--batch_size", "2"])
        lm = LMClass(args)
        result = evaluate(lm, args, logging.getLogger("smoke"))
        assert lm.tok_decode([8, 9]) == "one two"
        assert lm.tok_decode([[8], [9]]) == ["one", "two"]
        greedy = lm.greedy_until([("one", "two")])
        assert len(greedy) == 1 and isinstance(greedy[0], str)
        scores = result["results"]["local_arc"]
        assert all(0 <= scores[key] <= 1 for key in ("acc", "acc_norm"))
        print(f"evaluator={evaluator.__file__}, local rows=4, scores={scores}")


if __name__ == "__main__":
    main()
