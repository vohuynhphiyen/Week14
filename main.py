import nltk
import pandas as pd
import matplotlib.pyplot as plt
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
import os

# ================== DOWNLOAD DATA ==================
nltk.download('punkt')
nltk.download('vader_lexicon')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')

# ================== CHECK FILE ==================
print("Current folder:", os.getcwd())

file_path = "data.txt"

if not os.path.exists(file_path):
    print("❌ ERROR: data.txt not found in this folder!")
    exit()

# ================== READ FILE ==================
with open(file_path, "r", encoding="utf-8") as f:
    text = f.read().strip()

if text == "":
    print("❌ ERROR: data.txt is empty!")
    exit()

print("\n===== RAW TEXT =====")
print(text)

# ================== INIT ==================
sid = SentimentIntensityAnalyzer()
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

results = []

# ================== PROCESS ==================
sentences = text.split("\n")

for line in sentences:
    line = line.strip()
    if line == "":
        continue

    tokens = word_tokenize(line)

    score = sid.polarity_scores(line)

    if score['compound'] >= 0.05:
        sentiment = "Positive"
    elif score['compound'] <= -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    results.append({
        "Text": line,
        "Positive": score['pos'],
        "Negative": score['neg'],
        "Neutral": score['neu'],
        "Compound": score['compound'],
        "Sentiment": sentiment
    })

# ================== DATAFRAME ==================
df = pd.DataFrame(results)

print("\n===== RESULT TABLE =====")
print(df)

# ================== COUNT ==================
sentiment_counts = df['Sentiment'].value_counts()

print("\n===== SUMMARY =====")
print(sentiment_counts)

# ================== PLOT ==================
plt.figure()
sentiment_counts.plot(kind='bar')
plt.title("Sentiment Analysis Result")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()