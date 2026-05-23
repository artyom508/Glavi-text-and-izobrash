import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Загрузка данных (прямая ссылка на CSV)
url = "https://raw.githubusercontent.com/amankharwal/Website-data/master/IMDB%20Dataset.csv"
df = pd.read_csv(url)
print(f"Загружено {len(df)} отзывов")
print(df['sentiment'].value_counts())

# Очистка текста
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_review'] = df['review'].apply(clean_text)

# Лемматизация и удаление стоп‑слов
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return ' '.join(words)

df['processed'] = df['clean_review'].apply(preprocess)

# Частота слов
from collections import Counter
all_words = ' '.join(df['processed'][:1000]).split()
word_freq = Counter(all_words).most_common(20)

plt.figure(figsize=(12,5))
plt.bar([w[0] for w in word_freq], [w[1] for w in word_freq], color='skyblue')
plt.title("Топ‑20 самых частых слов (после обработки)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("word_frequency.png")
plt.show()

# TF-IDF и поиск
vectorizer = TfidfVectorizer(max_features=2000)
X = vectorizer.fit_transform(df['processed'])
print(f"TF‑IDF матрица: {X.shape}")

def search(query, top_k=3):
    query_clean = clean_text(query)
    query_proc = preprocess(query_clean)
    query_vec = vectorizer.transform([query_proc])
    similarities = cosine_similarity(query_vec, X).flatten()
    top_idx = similarities.argsort()[-top_k:][::-1]
    for idx in top_idx:
        if similarities[idx] > 0:
            print(f"Совпадение {similarities[idx]:.3f}: {df.iloc[idx]['review'][:100]}...")

print("\nПоиск по запросу 'amazing plot':")
search("amazing plot")
