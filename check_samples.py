"""Sanity check: run the trained model on the fictional sample reviews and compare with the intended label."""
import json, re
import numpy as np, torch
from torch import nn

src = open("train_demo_model.py").read()
exec(src.split("def read(split):")[0])                       # tokenize, fnv, constants
sd = torch.load("demo_model.pt")
E = sd["glove.weight"].numpy()
exec(src[src.index("class Net(nn.Module):"):src.index("net = Net()")])
net = Net(); net.load_state_dict(sd); net.eval()
vocab = {w: i + 1 for i, w in enumerate(json.load(open("demo_vocab.json"))["vocab"])}
exec(open("make_test_documents.py").read().split("def write")[0])


def probs(text):
    ids = [vocab.get(w, 0) for w in tokenize(text)][:60] or [0]
    with torch.no_grad():
        return torch.softmax(net(torch.tensor([ids])), 1)[0].numpy()


if __name__ == "__main__":
    for name, groups in (("restaurant", RESTAURANT), ("app", APP)):
        ok = n = 0; wrong = []
        for topic, texts in groups.items():
            want = "positive" if topic == "pos" else "neutral" if topic == "neu" else "negative"
            for t in texts:
                got = LABELS[probs(t).argmax()]; n += 1; ok += got == want
                if got != want: wrong.append((want, got, t[:70]))
        print(f"{name}: {ok}/{n} match the intended label")
        for w in wrong: print("   ", w)
