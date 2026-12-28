# FAQ Chatbot

## Setup (Python 3.11 or 3.12)
```
python -m venv venv
venv\Scripts\activate        (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
python chatbot.py
```

## How it works
1. NLTK tokenizes, cleans and lemmatizes the text.
2. TF-IDF turns questions into vectors.
3. Cosine similarity picks the closest FAQ.

Edit faqs.csv to change the topic. Internet is needed on the first run.
