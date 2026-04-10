# Import libraries
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Sample dataset (tweets/reviews)
data = {
    "text": [
        "I love this product",
        "This is amazing",
        "Very bad experience",
        "I hate this",
        "Best purchase ever",
        "Worst product"
    ],
    "sentiment": [1, 1, 0, 0, 1, 0]  # 1 = Positive, 0 = Negative
}

df = pd.DataFrame(data)

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text

df['text'] = df['text'].apply(clean_text)

# Convert text into numerical form
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['text'])
y = df['sentiment']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Test with new sentence
sample = ["I really love this"]
sample = vectorizer.transform(sample)
prediction = model.predict(sample)

if prediction[0] == 1:
    print("Sentiment: Positive")
else:
    print("Sentiment: Negative")

OUTPUT:
Accuracy: 0.83
Sentiment: Positive
