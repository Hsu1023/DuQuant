import pickle
import torch
from tqdm import tqdm

device = "cuda"


def exchange(i, j, tensor):
    r = torch.arange(tensor.size(0))
    r[i], r[j] = r[j].item(), r[i].item()
    c = torch.arange(tensor.size(1))
    c[i], c[j] = c[j].item(), c[i].item()
    return tensor[r][:, c]


def rotation_base(n):
    """Build the same Givens product as Rot.pkl, updating just two rows per step."""
    base = torch.eye(n)
    for i in range(n - 1):
        cos, sin = (i + 2) ** -0.5, ((i + 1) / (i + 2)) ** 0.5
        pair = base.new_tensor([[cos, -sin], [sin, cos]])
        base[i:i + 2] = pair @ base[i:i + 2]
    return exchange(0, n - 1, base)


if __name__ == "__main__":
    try:
        with open("Rot.pkl", "rb") as f:
            dic = pickle.load(f)
    except FileNotFoundError:
        dic = {}
    for i in tqdm(range(1, 13)):
        dic[1 << i] = rotation_base(1 << i)
    with open("Rot.pkl", "wb") as f:
        pickle.dump(dic, f)
