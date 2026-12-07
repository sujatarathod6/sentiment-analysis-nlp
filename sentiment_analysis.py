import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import movie_reviews, stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score

nltk.download('movie_reviews')
nltk.download('stopwords')

# Dataset - 2000 reviews
docs = [(list(movie_reviews.words(fileid)), category)
        for category in movie_reviews.categories()
        for fileid in movie_reviews.fileids(category)]

df = pd.DataFrame([(' '.join(words), 1 if cat=='pos' else 0) for words, cat in docs],
                  columns=['review','sentiment'])

print("Dataset Shape:", df.shape)

# Cleaning
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub('[^a-z]', ' ', text)
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words]
    return ' '.join(words)

df['clean_review'] = df['review'].apply(clean_text)

# Train Test Split
X = df['clean_review']
y = df['sentiment']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# TF-IDF with Bigrams
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Model 1: Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)
y_pred = model.predict(X_test_tfidf)
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Model 2: Naive Bayes
nb = MultinomialNB()
nb.fit(X_train_tfidf, y_train)
print("Naive Bayes Accuracy:", accuracy_score(y_test, nb.predict(X_test_tfidf)))

# Custom Test
def predict_sentiment(text):
    clean = clean_text(text)
    vec = tfidf.transform([clean])
    pred = model.predict(vec)[0]
    return "Positive" if pred==1 else "Negative"

print(predict_sentiment("The product quality is terrible"))
print(predict_sentiment("The movie was amazing, I loved it"))
