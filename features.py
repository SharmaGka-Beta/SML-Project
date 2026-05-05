from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np
import os

device = "cuda" if torch.cuda.is_available() else "cpu"

def bow(X_train, X_test):

    vectorizer = CountVectorizer(max_features = 10000)

    X_train_bow = vectorizer.fit_transform(X_train)
    X_test_bow = vectorizer.transform(X_test)

    return X_train_bow, X_test_bow, vectorizer

def tfidf(X_train, X_test):

    vectorizer = TfidfVectorizer(max_features = 10000, ngram_range = (1, 2))

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    return X_train_tfidf, X_test_tfidf, vectorizer

def bert(headlines, cache = "bert.npy"):
    
    if os.path.exists(cache):
        print(f"Found {cache}.")
        return np.load(cache, allow_pickle = True)
    
    print(f"Could not find {cache}. Starting to process headlines. This may take some time")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = AutoModel.from_pretrained("bert-base-uncased").to(device)

    model.eval()
    embeddings = []
    batch_size = 32

    for i in range(0, len(headlines), batch_size):

        batch = headlines[i: i + batch_size]
        print(f"Processed {min(i + batch_size, len(headlines))}/{len(headlines)}")
        inp = tokenizer(batch, padding = True, truncation = True, max_length = 128, return_tensors = "pt")

        inp = {k: v.to(device) for k, v in inp.items()}

        with torch.no_grad():
            out = model(**inp)  

        cls = out.last_hidden_state[:, 0, :].cpu().numpy() 
        embeddings.append(cls)
    
    embeddings = np.vstack(embeddings)
    np.save(cache, embeddings)
    return embeddings

