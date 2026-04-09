import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

print("Starting chatbot training...")

training_sentences = [
    "hello",
    "hi",
    "good morning",
    "which crop should i grow",
    "best crop for my soil",
    "suggest crop",
    "recommend crop",
    "crop recommendation",
    "plant disease",
    "leaf disease",
    "crop disease detection",
    "which fertilizer is good",
    "fertilizer suggestion",
    "fertilizer for rice",
    "government scheme",
    "pm kisan scheme",
    "farmer scheme"
]

training_labels = [
    "greeting",
    "greeting",
    "greeting",
    "crop",
    "crop",
    "crop",
    "crop",
    "crop",
    "disease",
    "disease",
    "disease",
    "fertilizer",
    "fertilizer",
    "fertilizer",
    "scheme",
    "scheme",
    "scheme"
]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(training_sentences)

model = LogisticRegression()
model.fit(X, training_labels)

pickle.dump(model, open("chatbot_model.pkl", "wb"))
pickle.dump(vectorizer, open("chatbot_vectorizer.pkl", "wb"))

print("✅ Chatbot model created successfully!")