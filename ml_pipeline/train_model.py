import os
import pandas as pd
import urllib.request
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ==========================================
# STEP 1: DOWNLOADING AND LOADING THE DATA
# ==========================================
# To train an AI, we need data. We are downloading a popular open-source dataset 
# called "fake_or_real_news.csv" which contains thousands of labeled articles.
data_dir = 'data'
os.makedirs(data_dir, exist_ok=True)
data_file = os.path.join(data_dir, 'fake_or_real_news.csv')

url = "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv"

if not os.path.exists(data_file):
    print("Downloading dataset (this might take a minute)...")
    urllib.request.urlretrieve(url, data_file)
    print("Download complete!")

# Load the dataset using Pandas (a library for data manipulation)
print("Loading data...")
df = pd.read_csv(data_file)

# Let's see what the data looks like
print(f"Total articles loaded: {df.shape[0]}")

# ==========================================
# STEP 2: PREPARING THE DATA
# ==========================================
# The dataset has a 'text' column containing the article, and a 'label' column (FAKE or REAL).
# We split our data into "Training Data" (to teach the AI) and "Testing Data" (to grade the AI).
# We use 80% for training and 20% for testing.
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], 
    df['label'], 
    test_size=0.2, 
    random_state=42 # Random state ensures we get the same split every time we run this
)

# ==========================================
# STEP 3: TEXT VECTORIZATION (TF-IDF)
# ==========================================
# AI models only understand math, not English. We must convert text to numbers.
# TF-IDF stands for Term Frequency-Inverse Document Frequency.
# It gives high scores to words that appear often in a specific article, 
# but are rare across all articles (like specific names or events).
print("Converting text to numbers...")
tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)

# We "fit" (learn the vocabulary) and "transform" (convert to numbers) the training data
tfidf_train = tfidf_vectorizer.fit_transform(X_train) 
# For testing data, we only "transform" (using the vocabulary learned from training)
tfidf_test = tfidf_vectorizer.transform(X_test)

# ==========================================
# STEP 4: TRAINING THE AI MODEL
# ==========================================
# We use an "SGDClassifier" configured to act like a Passive Aggressive Classifier. 
# This algorithm is excellent for text classification because it remains "passive" when it guesses correctly, 
# but gets "aggressive" (updates itself heavily) when it makes a mistake.
print("Training the AI model...")
pac = SGDClassifier(loss='hinge', penalty=None, learning_rate='pa1', eta0=1.0, max_iter=50)
pac.fit(tfidf_train, y_train)

# ==========================================
# STEP 5: EVALUATING THE MODEL
# ==========================================
# Let's ask our trained model to guess the labels for our Testing Data.
y_pred = pac.predict(tfidf_test)

# Now, we grade it!
score = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {round(score*100, 2)}%\n")

# A classification report gives us detailed metrics (Precision, Recall, F1-Score)
print(classification_report(y_test, y_pred))

# ==========================================
# STEP 6: SAVING THE MODEL FOR OUR API
# ==========================================
# Once trained, we save the model and the vectorizer to files so our Backend API can load them instantly.
print("Saving model and vectorizer...")
joblib.dump(pac, 'model.joblib')
joblib.dump(tfidf_vectorizer, 'vectorizer.joblib')
print("Saved successfully! Ready for the API.")
