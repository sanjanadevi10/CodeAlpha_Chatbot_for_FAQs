import csv, string, tkinter as tk
from pathlib import Path
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

for item in ["punkt_tab", "stopwords", "wordnet"]:
    nltk.download(item, quiet=True)

STOP = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    """Lowercase, tokenize, remove punctuation and stopwords, lemmatize."""
    words = word_tokenize(text.lower())
    return " ".join(lemmatizer.lemmatize(w) for w in words
                    if w not in STOP and w not in string.punctuation)

with open(Path(__file__).with_name("faqs.csv"), encoding="utf-8") as f:
    faqs = list(csv.DictReader(f))

vectorizer = TfidfVectorizer()
matrix = vectorizer.fit_transform([preprocess(q["question"]) for q in faqs])

def get_answer(question):
    scores = cosine_similarity(vectorizer.transform([preprocess(question)]), matrix)[0]
    best = scores.argmax()
    if scores[best] < 0.3:
        return "Sorry, I don't know that. Please ask in another way."
    return faqs[best]["answer"]

def main():
    root = tk.Tk()
    root.title("FAQ Chatbot")
    chat = tk.Text(root, width=60, height=20, wrap="word", state="disabled")
    chat.pack(padx=10, pady=10)
    entry = tk.Entry(root, width=50)
    entry.pack(side="left", padx=10, pady=10)

    def send(event=None):
        question = entry.get().strip()
        if not question:
            return
        chat.config(state="normal")
        chat.insert("end", f"You: {question}\nBot: {get_answer(question)}\n\n")
        chat.config(state="disabled")
        chat.see("end")
        entry.delete(0, "end")

    entry.bind("<Return>", send)
    tk.Button(root, text="Send", command=send).pack(side="left")
    root.mainloop()

if __name__ == "__main__":
    main()
