# Sentiment Analysis

Educational three-class English text classifier: negative, neutral, positive. Built using NLTK tokenization, stop-word filtering (negations retained), WordNet lemmatization, TF-IDF unigrams/bigrams, Logistic Regression and Linear SVM. A local browser interface handles text submission and invalid inputs.

## Setup (Python 3.10–3.12 recommended)

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m nltk.downloader wordnet omw-1.4
```

## Real dataset and training (required for submission)

Download `Tweets.csv` from [Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment), originally CrowdFlower, February 2015. It has three sentiment classes and is licensed CC BY-NC-SA 4.0 as listed on Kaggle. Keep raw tweets out of the public repository; review dataset terms before sharing derived artifacts. Place the CSV at `data/Tweets.csv`. The training script uses only `text` and `airline_sentiment`. An alternative CSV with `text,sentiment` and the same three labels can be passed with `--csv`.

```bash
python train.py
python app.py
```
Open http://127.0.0.1:8000. To work in Jupyter, run `jupyter notebook`, open `sentiment_analysis.ipynb`, set `DEMO = False`, and run all cells. The notebook defaults to the fictional demo for offline testing.

## Demo (offline after installing packages)

```bash
python make_demo.py
python train.py --demo --no-wordnet
python -m unittest discover -s tests -v
python app.py --demo
```

WordNet is intentionally disabled only for the included offline demo; real training defaults to lemmatization. The actual starter ZIP link was inaccessible (LMS page instead of a ZIP), so this is an independent implementation.

## Approach

1. Validate columns and labels; remove missing text, exact normalized duplicates and conflicting labels.
2. Stratified 80/20 split. Tokenize with NLTK, remove URL/mentions and stop words while preserving negation, optionally lemmatize with WordNet.
3. TF-IDF and classifiers inside scikit-learn pipelines. Compare Logistic Regression, Linear SVM and majority-class dummy baseline by five-fold stratified CV macro F1 on training data only.
4. Fit selected non-dummy model on the training set and evaluate once on the held-out test split. Save charts, classification report, metrics, cleaning log and trusted local model artifact.
5. Use the same serialized pipeline for inference; reject empty, oversized and out-of-vocabulary input. No calibrated confidence is claimed.

## Verified demo results

75 original fictional records including three deliberately invalid/duplicate rows; 72 cleaned records, 57 training, 15 test. Logistic Regression selected (tie in CV macro F1). Demo accuracy 33.33%, macro F1 0.3278, five-fold CV macro F1 0.2366. These weak results are a software exercise, not evidence of a useful real-world model. The actual airline dataset and WordNet corpus could not be downloaded in the execution environment. Real-data results and the WordNet test remain pending. Six unit tests passed and one was skipped because WordNet was missing. Local HTTP valid/invalid POST requests passed; browser navigation was restricted, so the screenshot was rendered from the application's actual result HTML.

![Demo application output](outputs/demo/web_app_screenshot.png)

![Demo confusion matrix](outputs/demo/04_confusion_matrix.png)

## Results and files

`outputs/demo/` contains six charts, metrics.json, classification_report.csv, model_comparison.csv, cleaning_log.json, insights.txt, test_log.txt and the demo model. Real training writes equivalent results to `outputs/real/`. Replace the demo summary with actual measured results before submission. Airline tweets alone do not establish accuracy on product or restaurant reviews. Sarcasm, slang, domain shifts and mixed sentiments may be misclassified. Evaluate independently on each target domain.

## Deployment notes

The built-in HTTP server is a local educational demo, not a production server. For public deployment, use a production web framework/server, request validation, timeouts, rate limits, TLS, security testing and privacy controls. Never load untrusted joblib artifacts. Retrain using your installed scikit-learn version if the included model is incompatible.

## GitHub submission

Create a public empty repository named `sentiment-analysis`, then run:

```bash
git init
git add .
git commit -m "Build sentiment analysis project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/sentiment-analysis.git
git push -u origin main
```

Commit each working enhancement separately during your own development. Update README with real results and screenshots; verify license and privacy before publishing. Submit the actual repository URL.

## References

- Dataset: https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
- NLTK: https://www.nltk.org/
- scikit-learn: https://scikit-learn.org/stable/user_guide.html
- GitHub: https://docs.github.com/en/get-started/start-your-journey/hello-world
