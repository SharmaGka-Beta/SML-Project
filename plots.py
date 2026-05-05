import numpy as np
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS
import os
from tabulate import tabulate

colours = ["#2bbc6c", "#2cb4e1", "#bc4242", "#f1a533"]
wc_colors = ["Greens", "Blues", "Reds", "Oranges"]

def count(lis):
    dict = {}
    for i in lis:
        if i not in dict:
            dict[i] = 1
            continue
        dict[i] += 1

    return dict 

def eda(X_train, X_test, y_train, y_test, classes):

    headlines = X_train + X_test
    labels = y_train + y_test


    #plot for number of headlines per class
    label_count = count(labels)
    each_label = list(classes[i] for i in label_count.keys())
    count_per_label = list(i for i in label_count.values())

    plt.figure(figsize = (9, 5))
    bars = plt.bar(each_label, count_per_label, color = colours)

    for i in bars:
        height = i.get_height()
        plt.text(i.get_x() + i.get_width()/2, height, str(int(height)), ha = "center", va = "bottom")


    plt.title("Headlines per class")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.tight_layout()
    os.makedirs("Plots/EDA", exist_ok=True)
    if not os.path.exists("Plots/EDA/headline_count.png"):
        plt.savefig("Plots/EDA/headline_count.png")
    plt.show()


    #plot length of headlines per class
    headline_words = list(len(i.split()) for i in headlines)
    avg = [0, 0, 0, 0]
    
    for i in range(len(labels)):
        avg[labels[i]] += headline_words[i]
    
    for i in range(len(avg)):
        avg[i] = avg[i]/count_per_label[i]

    plt.figure(figsize = (9, 5))
    bars = plt.bar(each_label, avg, color = colours)

    for i in bars:
        height = i.get_height()
        plt.text(i.get_x() + i.get_width()/2, height, str(int(height)), ha = "center", va = "bottom")

    plt.title("Average headline length")
    plt.xlabel("Class")
    plt.ylabel("Average words per headline")
    plt.tight_layout()
    if not os.path.exists("Plots/EDA/headline_length.png"):
        plt.savefig("Plots/EDA/headline_length.png")
    plt.show()

    #plot the most common words in each category

    _, axes = plt.subplots(2, 2, figsize=(9, 5))
    axes = axes.flatten()

    for index, class_ in enumerate(classes):

        all_words = " ".join(headlines[i] for i in range(len(labels)) if labels[i] == class_)
        wordcloud = WordCloud(width = 800, height = 300, background_color = "white", colormap = wc_colors[index], stopwords = STOPWORDS).generate(all_words)

        axes[index].imshow(wordcloud, interpolation = "bilinear")
        axes[index].set_title(classes[class_])
        axes[index].axis("off")

    plt.suptitle("Most common words per category", fontsize = 20)
    plt.tight_layout()
    if not os.path.exists("Plots/EDA/common_words.png"):
        plt.savefig("Plots/EDA/common_words.png")
    plt.show()

def bow_most_common(X_train_bow, bow_vectorizer):

    words = bow_vectorizer.get_feature_names_out()
    word_count = np.array(X_train_bow.sum(axis = 0)).flatten()

    freq = {}
    for i in range(len(words)):
        freq[words[i]] = word_count[i]

    wordcloud = WordCloud(width = 800, height = 300, background_color = "white", colormap = wc_colors[0]).generate_from_frequencies(freq)
    plt.figure(figsize = (9, 5))
    plt.imshow(wordcloud, interpolation = "bilinear")
    plt.axis("off")
    plt.title("Most common words in BoW")
    os.makedirs("Plots/BowTfidf_mostCommon", exist_ok=True)
    if not os.path.exists("Plots/BowTfidf_mostCommon/bow_mostCommon.png"):
        plt.savefig("Plots/BowTfidf_mostCommon/bow_mostCommon.png")
    plt.show()

def tfidf_most_common(X_train_tfidf, tfidf_vectorizer):

    words = tfidf_vectorizer.get_feature_names_out()
    word_score = tfidf_vectorizer.idf_

    freq = {}
    for i in range(len(words)):
        freq[words[i]] = word_score[i]

    wordcloud = WordCloud(width = 800, height = 300, background_color = "white", colormap = wc_colors[0]).generate_from_frequencies(freq)
    plt.figure(figsize = (9, 5))
    plt.imshow(wordcloud, interpolation = "bilinear")
    plt.axis("off")
    plt.title("Most common words in TFIDF")
    os.makedirs("Plots/BowTfidf_mostCommon", exist_ok=True)
    if not os.path.exists("Plots/BowTfidf_mostCommon/tfidf_mostCommon.png"):
        plt.savefig("Plots/BowTfidf_mostCommon/tfidf_mostCommon.png")
    plt.show()


def acc_f1(bow, tfidf, bert, fname, classifiers, score_type, state):

    width = 0.25
    x = np.arange(len(classifiers))

    plt.figure(figsize = (9, 5))

    bars = plt.bar(x - width, bow, width, label = "BoW", color = colours[0])
    for i in bars:
        height = i.get_height()
        plt.text(i.get_x() + i.get_width()/2, height, f"{height:.2f}", ha="center", va="bottom")
        
    bars = plt.bar(x, tfidf, width, label = "TF-IDF", color = colours[1])
    for i in bars:
        height = i.get_height()
        plt.text(i.get_x() + i.get_width()/2, height, f"{height:.2f}", ha="center", va="bottom")

    bars = plt.bar(x + width, bert, width, label = "BERT", color = colours[2])
    for i in bars:
        height = i.get_height()
        plt.text(i.get_x() + i.get_width()/2, height, f"{height:.2f}", ha="center", va="bottom")

    plt.xticks(x, classifiers)
    plt.title(f"{score_type} of each classifier")
    plt.xlabel("Classifier")
    plt.ylabel(score_type)
    plt.legend()
    plt.tight_layout()
    os.makedirs(f"Plots/Eval{state}PCA", exist_ok=True)
    if not os.path.exists(f"Plots/Eval{state}PCA/{fname}"):
        plt.savefig(f"Plots/Eval{state}PCA/{fname}")
    plt.show()

def plot_result(bow_eval, tfidf_eval, bert_eval, state = "Pre"):
    table = []
    headers = ["Vectorizer", "Classifier", "Accuracy", "Macro F1"]

    for key, value in bow_eval.items():
        table.append(["BoW", key, value[0], value[1]])
    
    for key, value in tfidf_eval.items():
        table.append(["TF-IDF", key, value[0], value[1]])

    for key, value in bert_eval.items():
        table.append(["BERT", key, value[0], value[1]])

    print(tabulate(table, headers = headers, tablefmt = "grid", floatfmt = ".4f"))

    classifiers = [i for i in bow_eval.keys()]

    bow_accuracy = [bow_eval[x][0] for x in classifiers]
    tfidf_accuracy = [tfidf_eval[x][0] for x in classifiers]
    bert_accuracy = [bert_eval[x][0] for x in classifiers]

    bow_f1 = [bow_eval[x][1] for x in classifiers]
    tfidf_f1 = [tfidf_eval[x][1] for x in classifiers]
    bert_f1 = [bert_eval[x][1] for x in classifiers]

    acc_f1(bow_accuracy, tfidf_accuracy, bert_accuracy, "accuracy.png", classifiers, "Accuracy", state)
    acc_f1(bow_f1, tfidf_f1, bert_f1, "f1.png", classifiers, "F1 Macro", state)


def explained_variance(svd_bow, svd_tfidf, svd_bert):

    plt.figure(figsize = (9, 5))

    plt.plot(np.cumsum(svd_bow.explained_variance_ratio_),   label="BoW SVD",    color=colours[0])
    plt.plot(np.cumsum(svd_tfidf.explained_variance_ratio_), label="TF-IDF SVD", color=colours[1])
    plt.plot(np.cumsum(svd_bert.explained_variance_ratio_),  label="BERT PCA",   color=colours[2])

    plt.title("Explained Variance vs Number of Components")
    plt.xlabel("Number of Components")
    plt.ylabel("Explained Variance")

    plt.legend()
    plt.tight_layout()

    os.makedirs("Plots/PCA", exist_ok=True)
    if not os.path.exists(f"Plots/PCA/explained_variance.png"):
        plt.savefig(f"Plots/PCA/explained_variance.png")
    plt.show()

def bert_scatter(bert_2d, y_train, classes):

    plt.figure(figsize = (9, 5))
    for class_id in classes:
        idx = np.array(y_train) == class_id
        plt.scatter(bert_2d[idx, 0], bert_2d[idx, 1], label=classes[class_id], alpha=0.4, s=10)
    
    plt.title("BERT 2D Scatter Plot")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.legend()
    plt.tight_layout()
    os.makedirs("Plots/PCA", exist_ok=True)
    if not os.path.exists(f"Plots/PCA/bert_scatter.png"):
        plt.savefig(f"Plots/PCA/bert_scatter.png")
    plt.show()

def before_after(bow_eval, tfidf_eval, bert_eval, bow_eval_red, tfidf_eval_red, bert_eval_red):

    classifiers = list(bow_eval.keys())
    features    = ["BoW", "TF-IDF", "BERT"]
    eval_pre   = [bow_eval, tfidf_eval, bert_eval]
    eval_post  = [bow_eval_red, tfidf_eval_red, bert_eval_red]

    for index, feature in enumerate(features):

        fig, axes = plt.subplots(1, 2, figsize = (9, 5))

        for score_index, score in enumerate(["Accuracy" , "Macro F1"]):

            pre = [eval_pre[index][x][score_index] for x in classifiers]
            post = [eval_post[index][x][score_index] for x in classifiers]

            x = np.arange(len(classifiers))
            width = 0.25

            axes[score_index].bar(x - width/2, pre,  width, label="Pre PCA",  color=colours[0])
            axes[score_index].bar(x + width/2, post, width, label="Post PCA", color=colours[1])
            axes[score_index].set_title(score)
            axes[score_index].set_xticks(x)
            axes[score_index].set_xticklabels(classifiers, rotation=15)
            axes[score_index].set_ylabel(score)
            axes[score_index].legend()

        plt.suptitle(f"{feature} — PCA - Before vs After")
        plt.tight_layout()
        os.makedirs("Plots/BeforeVsAfter", exist_ok=True)
        if not os.path.exists(f"Plots/BeforeVsAfter/{feature}.png"):
            plt.savefig(f"Plots/BeforeVsAfter/{feature}.png")
        plt.show()


