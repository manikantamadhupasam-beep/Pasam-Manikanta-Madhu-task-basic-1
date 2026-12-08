"""Reusable text preprocessing shared by training and inference."""
import re
from functools import lru_cache
from nltk.tokenize import TweetTokenizer
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TOKENIZER = TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)
# Keep negations and important sentiment-bearing intensifiers.
STOP_WORDS = ENGLISH_STOP_WORDS - {'no','not','never','nor','cannot','very','too','well','much','more','less','nothing','neither','but','only','against','without','still'}

@lru_cache(maxsize=20000)
def lemma(word):
    lemmatizer = WordNetLemmatizer()
    return lemmatizer.lemmatize(lemmatizer.lemmatize(word, 'v'), 'n')

class TextTokenizer:
    def __init__(self, use_wordnet=True):
        self.use_wordnet = use_wordnet
    def __call__(self, text):
        text = re.sub(r'https?://\S+|www\.\S+', ' ', text.lower())
        text = text.replace('’', "'")
        text = re.sub(r"\bcan't\b", 'can not', text)
        text = re.sub(r"\bwon't\b", 'will not', text)
        text = re.sub(r"n't\b", ' not', text)
        tokens = TOKENIZER.tokenize(text)
        tokens = [w.lstrip('#') for w in tokens]
        tokens = [w for w in tokens if re.search(r'[a-z]', w) and w not in STOP_WORDS]
        return [lemma(w) for w in tokens] if self.use_wordnet else tokens

def check_wordnet():
    try:
        lemma('cars')
    except LookupError as exc:
        raise RuntimeError('Install WordNet: python -m nltk.downloader wordnet omw-1.4') from exc
