from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import re


def get_dataset():

    dataset = load_dataset("ag_news", split = "train")


    headlines = list(dataset["text"][:8000])
    labels = list(dataset["label"][:8000])

    X_train, X_test, y_train, y_test = train_test_split(headlines, labels, test_size = 0.2, random_state = 20)

    return X_train, X_test, y_train, y_test

def preprocess(headlines):

    processed = []

    for i in headlines:
        i = i.lower()
        i = re.sub(r"[^a-z\s]", "", i)
        temp = i.split()
        temp = list(x for x in temp if x not in ENGLISH_STOP_WORDS)
        i = " ".join(temp)
        processed.append(i)

    return processed