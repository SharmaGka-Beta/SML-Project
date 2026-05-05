import utils
import plots
from features import bow, tfidf, bert
from models import train_all, evaluate_all
from dimensionality import trunc, bert_pca

classes = {0: "World", 1: "Sports", 2: "Business", 3: "Science/Tech"}

X_train, X_test, y_train, y_test = utils.get_dataset()


#EDA

choice = input("Would you like to see the EDA plots (leave blank for no): ").strip()

if (choice != ""):
    plots.eda(X_train, X_test, y_train, y_test, classes)


#Preprocess
X_train_pre = utils.preprocess(X_train)
X_test_pre = utils.preprocess(X_test)

#Get training data for bow, tfidf and bert
X_train_bow, X_test_bow, bow_vectorizer = bow(X_train_pre, X_test_pre)
X_train_tfidf, X_test_tfidf, tfidf_vectorizer = tfidf(X_train_pre, X_test_pre)
X_train_bert = bert(X_train, "train_bert.npy")
X_test_bert = bert(X_test, "test_bert.npy")

#bow and tfidf plots

choice = input("Would you like to see the BoW and TF-IDF most common words (leave blank for no): ").strip()

if (choice != ""):
    plots.bow_most_common(X_train_bow, bow_vectorizer)
    plots.tfidf_most_common(X_train_tfidf, tfidf_vectorizer)

#train models
print("Training BoW models")
bow_models = train_all(X_train_bow, y_train)

print("Training TF-IDF models")
tfidf_models = train_all(X_train_tfidf, y_train)

print("Training BERT models")
bert_models = train_all(X_train_bert, y_train)

#evaluate results
print("Evaluating BoW models")
bow_eval = evaluate_all(bow_models, X_train_bow, X_test_bow, y_train, y_test)

print("Evaluating TF-IDF models")
tfidf_eval = evaluate_all(tfidf_models, X_train_tfidf, X_test_tfidf, y_train, y_test)

print("Evaluating BERT models")
bert_eval = evaluate_all(bert_models, X_train_bert, X_test_bert, y_train, y_test)

choice = input("Would you like to see the model results (leave blank for no): ").strip()

if (choice != ""):
    plots.plot_result(bow_eval, tfidf_eval, bert_eval)

#reduce dimensions
print("Performing dimensionality reduction")
X_train_bow_red, X_test_bow_red, svd_bow = trunc(X_train_bow, X_test_bow)
X_train_tfidf_red, X_test_tfidf_red, svd_tfidf = trunc(X_train_tfidf, X_test_tfidf)
X_train_bert_red, X_test_bert_red, svd_bert = bert_pca(X_train_bert, X_test_bert)

bert_2d, _, bert_pca_2d = bert_pca(X_train_bert, X_test_bert, 2)

choice = input("Would you like to see the explained variance and BERT scatter plots (leave blank for no): ").strip()

if (choice != ""):
    plots.explained_variance(svd_bow, svd_tfidf, svd_bert)
    plots.bert_scatter(bert_2d, y_train, classes)


#train models again with reduced dimensions
print("Training BoW reduced models")
bow_models_red = train_all(X_train_bow_red, y_train)

print("Training TF-IDF reduced models")
tfidf_models_red = train_all(X_train_tfidf_red, y_train)

print("Training BERT reduced models")
bert_models_red = train_all(X_train_bert_red, y_train)

#evaluate results
print("Evaluating BoW reduced models")
bow_eval_red = evaluate_all(bow_models_red, X_train_bow_red, X_test_bow_red, y_train, y_test)

print("Evaluating TF-IDF reduced models")
tfidf_eval_red = evaluate_all(tfidf_models_red, X_train_tfidf_red, X_test_tfidf_red, y_train, y_test)

print("Evaluating BERT reduced models")
bert_eval_red = evaluate_all(bert_models_red, X_train_bert_red, X_test_bert_red, y_train, y_test)

choice = input("Would you like to see the model results (leave blank for no): ").strip()

if (choice != ""):
    plots.plot_result(bow_eval_red, tfidf_eval_red, bert_eval_red, "Post")

choice = input("Would you like to see the before/after plots (leave blank for no): ").strip()

if (choice != ""):
    plots.before_after(bow_eval, tfidf_eval, bert_eval, bow_eval_red, tfidf_eval_red, bert_eval_red)

print("\n--------------Headline Prediction--------------\n")

while True:
    headline = input("Enter a headline ('quit' to quit): ").strip()

    if (headline.lower() == "quit"):
        break

    clean = utils.preprocess([headline])

    tfidf_vector = tfidf_vectorizer.transform(clean)
    tfidf_pred = tfidf_models["svm_model"].predict(tfidf_vector)

    print(f"We predict this headline belongs to: {classes[tfidf_pred[0]]}")



