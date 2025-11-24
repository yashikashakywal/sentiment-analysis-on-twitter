
import streamlit as st
import pandas as pd
import joblib, re, os, requests, nltk, tweepy
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from datetime import datetime
import plotly.express as px

# ------------------ BASIC SETUP ------------------
st.set_page_config(page_title="Twitter Sentiment", page_icon="", layout="wide")
st.title("Twitter Sentiment Analysis - Live Dashboard")

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
STOPWORDS = set(stopwords.words('english'))
stemmer = PorterStemmer()

# ------------------ MODEL LOADING ------------------
@st.cache_resource
def load_model(url, filename):
    if not os.path.exists(filename):
        resp = requests.get(url)
        with open(filename, "wb") as f:
            f.write(resp.content)
    return joblib.load(filename)

VEC_URL = "https://huggingface.co/soniparanjay/TweetPulse-Twitter_Sentiment_Analysis/resolve/main/vectorizer.pkl"
MOD_URL = "https://huggingface.co/soniparanjay/TweetPulse-Twitter_Sentiment_Analysis/resolve/main/best_model.pkl"
LE_URL  = "https://huggingface.co/soniparanjay/TweetPulse-Twitter_Sentiment_Analysis/resolve/main/le.pkl"

vectorizer = load_model(VEC_URL, "vectorizer.pkl")
model = load_model(MOD_URL, "best_model.pkl")
le = load_model(LE_URL, "le.pkl")

# ------------------ CLEAN FUNCTION ------------------
def clean_tweet(text):
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"rt\s+", "", text)
    text = re.sub(r"#", " ", text)
    text = re.sub('[^a-zA-Z]', ' ', text).lower()
    text = [stemmer.stem(w) for w in text.split() if w not in STOPWORDS]
    return ' '.join(text)

# ------------------ STORAGE ------------------
SAVE_FILE = "session_tweets.csv"
if not os.path.exists(SAVE_FILE):
    pd.DataFrame(columns=["datetime","tweet","clean_tweet","sentiment"]).to_csv(SAVE_FILE, index=False)

# ------------------ TWITTER API SECTION ------------------
st.sidebar.header("📡 Fetch Tweets from Twitter API")
bearer_token = st.sidebar.text_input("Enter your Bearer Token", type="password")
query = st.sidebar.text_input("Search query (e.g. iPhone OR Apple)")
max_results = st.sidebar.slider("Number of tweets to fetch", 10, 100, 20)

if st.sidebar.button("Fetch Tweets"):
    if not bearer_token or not query:
        st.sidebar.warning("Please enter both Bearer Token and query.")
    else:
        try:
            client = tweepy.Client(bearer_token=bearer_token)
            response = client.search_recent_tweets(
                query=query + " -is:retweet lang:en",
                max_results=max_results,
                tweet_fields=["created_at", "text"]
            )
            if not response.data:
                st.sidebar.error("No tweets found for that query.")
            else:
                tweets = [t.text for t in response.data]
                df_fetch = pd.DataFrame(tweets, columns=["tweet"])
                df_fetch["datetime"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                df_fetch["clean_tweet"] = df_fetch["tweet"].apply(clean_tweet)
                X = vectorizer.transform(df_fetch["clean_tweet"])
                preds = model.predict(X)
                df_fetch["sentiment"] = le.inverse_transform(preds)
                df_fetch = df_fetch[["datetime","tweet","clean_tweet","sentiment"]]
                df_fetch.to_csv(SAVE_FILE, mode="a", header=False, index=False)
                st.sidebar.success(f"✅ Added {len(df_fetch)} fetched tweets to dashboard.")
                st.experimental_rerun()
        except Exception as e:
            st.sidebar.error(f"Error fetching tweets: {e}")

# ------------------ MANUAL INPUT ------------------
st.header("Enter a Tweet for Analysis")
tweet = st.text_area("Type your tweet here:", height=100)

if st.button("Analyze Tweet"):
    if tweet.strip():
        cleaned = clean_tweet(tweet)
        X = vectorizer.transform([cleaned])
        pred = model.predict(X)
        sentiment = le.inverse_transform(pred)[0]
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        new_row = pd.DataFrame([[now, tweet, cleaned, sentiment]],
                               columns=["datetime","tweet","clean_tweet","sentiment"])
        new_row.to_csv(SAVE_FILE, mode="a", header=False, index=False)
        st.success(f"✅ Sentiment: **{sentiment}** added to dashboard.")
        st.rerun()
    else:
        st.warning("Please enter a tweet first!")

# ------------------ DASHBOARD ------------------
st.markdown("---")
st.header("📊 Sentiment Overview")

df = pd.read_csv(SAVE_FILE)
if len(df) == 0:
    st.info("No tweets analyzed yet.")
else:
    total = len(df)
    pos = (df.sentiment == "Positive").sum()
    neg = (df.sentiment == "Negative").sum()
    irr = (df.sentiment == "Irrelevant").sum()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Tweets", total)
    col2.metric("Positive", pos, f"{round(pos/total*100,2)}%")
    col3.metric("Negative", neg, f"{round(neg/total*100,2)}%")
    col4.metric("Irrelevant", irr, f"{round(irr/total*100,2)}%")

    # Bar chart
    count_df = df.sentiment.value_counts().reset_index()
    count_df.columns = ["Sentiment", "Count"]
    fig_bar = px.bar(count_df, x="Sentiment", y="Count", color="Sentiment",
                     title="Sentiment Count", text="Count")
    fig_bar.update_traces(textposition="outside")
    st.plotly_chart(fig_bar, width="stretch")

    # Pie chart
    fig_pie = px.pie(count_df, names="Sentiment", values="Count",
                     title="Sentiment Share (%)", hole=0.3)
    st.plotly_chart(fig_pie, width="stretch")


# ------------------ CLEAR BUTTON ------------------
if st.button("🧹 Clear All Data"):
    pd.DataFrame(columns=["datetime", "tweet", "clean_tweet", "sentiment"]).to_csv(SAVE_FILE, index=False)
    st.rerun()
