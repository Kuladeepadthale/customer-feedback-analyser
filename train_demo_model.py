"""Trains the small neural network that runs inside the web page, and exports its weights for JavaScript.

Data: TweetEval tweets, product review sentences, movie review snippets, and pros and cons (see get_data.py).
Model: GloVe word vectors (gently adjusted during training) -> 1D convolutions over 2, 3 and 4 words
       -> max pooling -> dropout -> dense layer with 3 outputs (softmax).
The same tokenizer is written again in JavaScript in site/engine.js.
"""
import base64, gzip, json, re
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score
from torch import nn

torch.manual_seed(0); np.random.seed(0)
LABELS = ["negative", "neutral", "positive"]
BUCKETS, BDIM, VOCAB_MAX = 2 ** 15, 24, 25000   # bigram settings unused by the CNN


def tokenize(t):
    t = t.lower().replace("\u2019", "'")
    t = re.sub(r"https?://\S+", " http ", t)
    t = re.sub(r"@\w+", " @user ", t)
    t = re.sub(r"\b(can)'t\b", r"\1 not", t)
    t = re.sub(r"\bwon't\b", "will not", t)
    t = re.sub(r"n't\b", " not", t)
    return re.findall(r"[a-z0-9]+|[!?]", t)


def fnv(s):                                 # FNV-1a 32-bit, identical in JavaScript
    h = 0x811C9DC5
    for ch in s.encode():
        h ^= ch
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def read(split):
    texts = open(f"raw/{split}_text.txt", encoding="utf-8").read().splitlines()
    labels = [int(x) for x in open(f"raw/{split}_labels.txt").read().split()]
    return texts, np.array(labels)


def hu_liu():
    """Hu and Liu (2004) Amazon product review sentences: sum of [+n]/[-n] marks -> label; no mark -> neutral."""
    import glob
    rows = []
    for path in sorted(glob.glob("raw/product_reviews_*/*.txt")):
        if path.endswith("README.txt"):
            continue
        for line in open(path, encoding="latin-1"):
            if "##" not in line:
                continue
            tags, sent = line.split("##", 1)
            score = sum(int(x) for x in re.findall(r"\[([+-]\d)\]", tags))
            rows.append((sent.strip(), 2 if score > 0 else 0 if score < 0 else 1))
    return rows


def movie_snippets():
    """Pang and Lee sentence polarity: 5,331 positive and 5,331 negative short movie review snippets."""
    pos = open("raw/sentence_polarity/rt-polarity.pos", encoding="latin-1").read().splitlines()
    neg = open("raw/sentence_polarity/rt-polarity.neg", encoding="latin-1").read().splitlines()
    return [(t, 2) for t in pos] + [(t, 0) for t in neg]


def pros_cons():
    """Liu's pros and cons corpus: about 23,000 short 'pros' (positive) and 23,000 'cons' (negative) written by reviewers."""
    rows = []
    for fname, label in (("IntegratedPros.txt", 2), ("IntegratedCons.txt", 0)):
        for t in re.findall(r"<(?:Pros|Cons)>(.*?)</(?:Pros|Cons)>", open(f"raw/pros_cons/{fname}", encoding="latin-1").read()):
            if len(t.split()) >= 2:
                rows.append((t.strip(), label))
    return rows


tw_x, tw_y = read("train"); va_x, va_y = read("val"); te_x, te_y = read("test")
rng = np.random.RandomState(0)
# reviews are rarely neutral, so keep only a third of the neutral tweets (they teach "factual sentence = neutral")
keep = (tw_y != 1) | (rng.rand(len(tw_y)) < 0.33)
tw_x, tw_y = [t for t, k in zip(tw_x, keep) if k], tw_y[keep]
hl = hu_liu(); rng.shuffle(hl)
hl_test, hl_val, hl_train = hl[:600], hl[600:900], hl[900:]          # held-out product review sentences
mv = movie_snippets(); pc = pros_cons()
tr_x = list(tw_x) + [t for t, _ in hl_train] * 3 + [t for t, _ in mv] + [t for t, _ in pc]   # review sentences count 3 times
tr_y = np.concatenate([tw_y, np.array([y for _, y in hl_train] * 3), np.array([y for _, y in mv]), np.array([y for _, y in pc])])
va_x = list(va_x) + [t for t, _ in hl_val]; va_y = np.concatenate([va_y, [y for _, y in hl_val]])
print(f"training texts: {len(tr_x)} (tweets {len(tw_x)}, product review sentences {len(hl_train)} x3, movie snippets {len(mv)}, pros and cons {len(pc)})")
tok_tr = [tokenize(t) for t in tr_x]

# vocabulary: the most common English words in GloVe, plus training words GloVe knows
counts = Counter(w for ts in tok_tr for w in ts)
glove_rows, glove_vocab = {}, []
with gzip.open("raw/glove100.gz", "rt", encoding="utf-8") as f:
    next(f)
    for i, line in enumerate(f):
        w, rest = line.split(" ", 1)
        if i < 20000 or (counts[w] >= 2 and len(glove_vocab) < VOCAB_MAX):
            if len(glove_vocab) < VOCAB_MAX or i < 20000:
                glove_rows[w] = np.array(rest.split(), dtype=np.float32)
                glove_vocab.append(w)
        if len(glove_vocab) >= VOCAB_MAX and i >= 20000:
            break
for extra in ["@user", "http"]:
    if extra not in glove_rows:
        glove_rows[extra] = np.zeros(100, np.float32); glove_vocab.append(extra)
vocab = {w: i + 1 for i, w in enumerate(glove_vocab)}          # 0 = padding / unknown
E = np.zeros((len(vocab) + 1, 100), np.float32)
for w, i in vocab.items():
    E[i] = glove_rows[w]
print("vocabulary:", len(vocab))


def encode(tokens, maxlen=60):
    ids = [vocab.get(w, 0) for w in tokens][:maxlen]
    bis = [fnv(a + " " + b) % BUCKETS + 1 for a, b in zip(tokens, tokens[1:])][:maxlen]
    return ids, bis


def batchify(tok_lists):
    enc = [encode(t) for t in tok_lists]
    L = max(1, max(len(i) for i, _ in enc)); B = max(1, max(len(b) for _, b in enc))
    W = torch.zeros(len(enc), L, dtype=torch.long); G = torch.zeros(len(enc), B, dtype=torch.long)
    for k, (i, b) in enumerate(enc):
        W[k, :len(i)] = torch.tensor(i, dtype=torch.long); G[k, :len(b)] = torch.tensor(b, dtype=torch.long)
    return W, G


class Net(nn.Module):
    """1D convolutional network: filters of width 2, 3 and 4 words find phrases such as 'very slow' or 'not worth'."""
    def __init__(self, filters=96, widths=(2, 3, 4)):
        super().__init__()
        self.glove = nn.Embedding.from_pretrained(torch.tensor(E), freeze=False, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(100, filters, w, padding=w - 1) for w in widths)
        self.drop = nn.Dropout(0.4); self.fc = nn.Linear(filters * len(widths), 3)

    def forward(self, W, G=None):
        x = self.glove(W).transpose(1, 2)                         # batch x 100 x words
        mask = (W > 0).float().unsqueeze(1)
        feats = []
        for c in self.convs:
            h = torch.relu(c(x * mask))                            # batch x filters x positions
            feats.append(h.max(2).values)                          # strongest match anywhere in the text
        return self.fc(self.drop(torch.cat(feats, 1)))


net = Net()
weights = torch.tensor(len(tr_y) / (3 * np.bincount(tr_y)), dtype=torch.float32)   # balance the classes
opt = torch.optim.AdamW([{"params": net.glove.parameters(), "lr": 2e-4},      # word vectors: adjust gently
                         {"params": [p for n, p in net.named_parameters() if not n.startswith("glove")], "lr": 1e-3}],
                        weight_decay=1e-4)
lossf = nn.CrossEntropyLoss(weight=weights)
tok_va, tok_te = [tokenize(t) for t in va_x], [tokenize(t) for t in te_x]


def predict(tok_lists):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(tok_lists), 512):
            out.append(torch.softmax(net(*batchify(tok_lists[i:i + 512])), 1))
    return torch.cat(out).numpy()


best, best_state = -1, None
for epoch in range(6):
    net.train(); order = np.random.permutation(len(tok_tr))
    for i in range(0, len(order), 64):
        idx = order[i:i + 64]
        W, G = batchify([tok_tr[j] for j in idx])
        loss = lossf(net(W, G), torch.tensor(tr_y[idx]))
        opt.zero_grad(); loss.backward(); opt.step()
    f1 = f1_score(va_y, predict(tok_va).argmax(1), average="macro")
    print(f"epoch {epoch + 1}: validation macro F1 {f1:.3f}")
    if f1 > best:
        best, best_state = f1, {k: v.clone() for k, v in net.state_dict().items()}
net.load_state_dict(best_state)
p = predict(tok_te)
print(classification_report(te_y, p.argmax(1), target_names=LABELS, digits=3))
test_f1 = f1_score(te_y, p.argmax(1), average="macro")
p_hl = predict([tokenize(t) for t, _ in hl_test])
hl_f1 = f1_score([y for _, y in hl_test], p_hl.argmax(1), average="macro")
print(f"TweetEval test macro F1 {test_f1:.3f} | held-out product review sentences macro F1 {hl_f1:.3f}")


# ---- export: int8 tables with one scale per row, float32 dense layers ----
def q8(mat):
    scale = np.abs(mat).max(1, keepdims=True) / 127 + 1e-12
    return base64.b64encode(np.round(mat / scale).astype(np.int8).tobytes()).decode(), scale[:, 0].astype(np.float32)


sd = {k: v.numpy() for k, v in net.state_dict().items()}
g8, gs = q8(sd["glove.weight"][1:])
f32 = lambda a: base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode()
model = {"labels": LABELS, "vocab": "\n".join(glove_vocab), "dim": 100, "glove": g8, "gloveScale": f32(gs),
         "convs": [{"width": int(sd[f"convs.{i}.weight"].shape[2]), "w": f32(sd[f"convs.{i}.weight"]),
                    "b": f32(sd[f"convs.{i}.bias"])} for i in range(3)],
         "filters": int(sd["convs.0.weight"].shape[0]), "fcw": f32(sd["fc.weight"]), "fcb": f32(sd["fc.bias"]),
         "tweetMacroF1": round(float(test_f1), 3), "reviewMacroF1": round(float(hl_f1), 3),
         "trainedOn": "TweetEval tweets, Hu and Liu product review sentences, Pang and Lee movie review snippets, Liu pros and cons"}
with open("site/model.js", "w") as f:
    f.write("window.FEEDBACK_MODEL=" + json.dumps(model) + ";\n")
torch.save(net.state_dict(), "demo_model.pt")
json.dump({"vocab": glove_vocab}, open("demo_vocab.json", "w"))
print(f"test macro F1 {test_f1:.3f}; model.js {len(open('site/model.js').read()) / 1e6:.1f} MB")
