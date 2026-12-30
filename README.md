# Customer Feedback Analyser

A web app that reads customer reviews from a CSV file and shows:

- how many reviews are negative, neutral or positive
- what the unhappy customers complain about, grouped into topics
- how feedback changes month by month

The model runs inside the browser. No server is needed, and the uploaded file is not sent anywhere.

## How it works

1. **Read the file.** The app takes the review text and date from the CSV.
2. **Label each review.** A 1D convolutional neural network (CNN) looks at groups of 2, 3 and 4 words and gives a probability for negative, neutral and positive.
3. **Group the complaints.** K-means clustering puts similar negative reviews together. The silhouette score helps choose the number of groups.
4. **Show the results.** Charts, complaint topics and a searchable table.

## Try it

1. Download this repository (**Code > Download ZIP**) and extract it.
2. Open `site/index.html` in a browser.
3. Upload a file from `test_documents/`. These reviews are fictional.

## Results

| Test | Result |
| --- | --- |
| 600 product review sentences not used in training | macro F1 0.60 |
| 12,284 tweets (TweetEval test set) | macro F1 0.57 |
| Restaurant sample file | 48 of 61 labels correct |
| Grocery app sample file | 22 of 32 labels correct |

Macro F1 is the average of the F1 scores of the three classes. The best score is 1.

## Limits

- The accuracy is moderate, so a person should check important reviews.
- Neutral and mixed reviews are the hardest.
- It understands English only, and it can miss sarcasm.

## Train the model again

Python 3.10 or newer is needed.

```
pip install -r requirements.txt
python get_data.py
python train_demo_model.py
python check_samples.py
```

`train_demo_model.py` replaces `site/model.js`. Scores can change slightly between computers.

## Put it on Azure

The app is only static files, so it can run on Azure Blob Storage:

1. Create a resource group and a storage account.
2. Turn on **Static website** and set the index document to `index.html`.
3. Upload the four files from `site/` to the `$web` container.
4. Open the primary endpoint address shown on the Static website page.

## Files

| File | Purpose |
| --- | --- |
| `site/index.html` | The page |
| `site/engine.js` | Runs the model, clustering and topic words in JavaScript |
| `site/model.js` | Trained model weights |
| `site/samples.js` | Sample reviews for the page |
| `get_data.py` | Downloads the public training data |
| `train_demo_model.py` | Trains the CNN in PyTorch and exports it |
| `check_samples.py` | Tests the model on the sample reviews |
| `make_test_documents.py` | Creates the sample CSV files |

## Data

Training used TweetEval sentiment tweets, Hu and Liu product reviews, Pang and Lee movie review sentences, Liu pros and cons, and GloVe word vectors. The data is not stored in this repository. Check each dataset's terms before commercial use.

## AI assistance

This project was built with AI-assisted development.
