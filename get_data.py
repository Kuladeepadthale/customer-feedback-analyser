"""Downloads the public training data and word vectors into raw/ (about 140 MB). Run once before training."""
import io
import urllib.request
import zipfile
from pathlib import Path

RAW = Path("raw")
TWEETS = "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/sentiment/"
NLTK = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/"
GLOVE = ("https://github.com/RaRe-Technologies/gensim-data/releases/download/"
         "glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz")


def download(url):
    print("downloading", url)
    with urllib.request.urlopen(url) as r:
        return r.read()


RAW.mkdir(exist_ok=True)
for split in ("train", "val", "test"):
    for kind in ("text", "labels"):
        name = f"{split}_{kind}.txt"
        (RAW / name).write_bytes(download(TWEETS + name))
for name in ("product_reviews_1", "product_reviews_2", "pros_cons", "sentence_polarity"):
    zipfile.ZipFile(io.BytesIO(download(NLTK + name + ".zip"))).extractall(RAW)
(RAW / "glove100.gz").write_bytes(download(GLOVE))
print("done")
