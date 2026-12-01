# Product Review Sentiment Analyser
# Group 6 - E-commerce
# An app that understands how Nigerians write product reviews (including Pidgin)
# and shows sellers what customers are unhappy about.

# Let's Import the libraries we need for the app
import re                  # Python's built in library for cleaning text (e.g. removing links, emojis and symbols)
import joblib              # For loading our saved model and TF-IDF converter
import pandas as pd        # For working with the reviews in table form
import streamlit as st     # For building the web app


# Let's set up the page: the title on the browser tab, the icon and a wide layout
st.set_page_config(page_title="Naija Review Analyser", page_icon="🛍️", layout="wide")


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Loading the Model
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# @st.cache_resource makes the app load the model only once, instead of every time a user clicks something.
# This makes the app much faster
@st.cache_resource
def load_model():
    """
    A function that loads our final model and TF-IDF converter, which we saved in the notebook
    """
    model = joblib.load("sentiment_model.pkl")       # The improved Logistic Regression model
    tfidf = joblib.load("tfidf_vectorizer.pkl")      # The TF-IDF converter (words + character pieces)
    return model, tfidf


# Let's load the model and the TF-IDF converter
model, tfidf = load_model()

# The model predicts numbers, so we turn them back into words (the same as in our notebook)
label_names = {0: "negative", 1: "neutral", 2: "positive"}


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Cleaning the Text
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def clean_text(text):
    """
    A function that cleans a single review text.
    It must be exactly the same as the one in our notebook,
    otherwise the model will see the text differently from how it was trained
    """
    # If the text is missing, return an empty string
    if pd.isna(text):
        return ""

    # lets convert to lowercase
    text = str(text).lower()

    # lets remove links (http..., www...) and @user mentions
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)

    # lets replace line breaks with a space
    text = text.replace("\n", " ")

    # we keep only letters, numbers and spaces (this removes emojis, symbols, punctuation and hidden characters)
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # we replace multiple spaces with a single space and remove spaces at the start and end
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Complaint Detection
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# The complaint categories and the keywords that point to each one (includes Pidgin phrases like "no work" and "spoil")
# These are the same keywords we used in our notebook
complaint_keywords = {
    "Delivery": ["deliver", "delivered", "delivery", "late", "delay", "delayed", "shipping",
                 "dispatch", "rider", "waybill", "arrive", "arrived"],
    "Refund & returns": ["refund", "refunded", "return", "returned", "money back"],
    "Fake, wrong or poor quality": ["fake", "original", "counterfeit", "wrong", "not as described",
                                    "overrated", "over rated", "substandard", "quality", "inferior"],
    "Damaged or not working": ["spoil", "spoilt", "working", "stopped", "faulty", "damaged",
                               "broken", "no work", "dead", "issue", "issues", "problem"],
    "Battery & charging": ["battery", "charge", "charging", "charger"],
    "Sound & calls": ["sound", "bass", "volume", "mic", "microphone", "call", "calls",
                      "hear", "audio", "noise"],
    "Connection": ["connect", "connecting", "connected", "connection", "disconnect",
                   "disconnecting", "reconnect", "bluetooth", "pair"],
    "Customer service": ["customer care", "customer service", "support", "agent", "respond", "response"],
    "App & account": ["app", "login", "log in", "account", "install", "update", "password", "otp", "crash"],
    "Payment & orders": ["payment", "pay", "paid", "order", "ordered", "cancel", "cancelled",
                         "debit", "debited", "wallet"],
    "Scam or fraud": ["scam", "fraud", "scammer", "thief", "cheat"],
}


def find_complaints(cleaned_review):
    """
    A function that returns the complaint categories found in a cleaned review
    """
    found = []
    for category, keywords in complaint_keywords.items():
        for word in keywords:
            # \b makes sure we match whole words only (e.g. "pay" will not match "paypal")
            if re.search(r"\b" + re.escape(word) + r"\b", cleaned_review):
                found.append(category)
                break   # one matching keyword is enough for this category

    # If no category matched, we label it as "Other"
    return found if found else ["Other"]


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Analysing Reviews
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def analyse_reviews(texts):
    """
    A function that predicts the sentiment of a list of reviews and,
    for the negative ones, finds what the customer is complaining about.
    This is the same logic as the analyse_review function in our notebook,
    but it works on many reviews at once, which is faster for a seller's file
    """
    # Let's clean every review
    cleaned = [clean_text(t) for t in texts]

    # Let's convert the cleaned reviews into numbers and predict their sentiment
    predictions = model.predict(tfidf.transform(cleaned))
    sentiments = [label_names[p] for p in predictions]

    # We only look for complaints in negative reviews
    complaints = [find_complaints(c) if s == "negative" else [] for c, s in zip(cleaned, sentiments)]

    return sentiments, complaints


# An emoji for each sentiment, to make the results easy to read
emoji = {"positive": "😊", "neutral": "😐", "negative": "😠"}


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# The App Layout
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# Let's add the title and a short description at the top of the page
st.title("🛍️ Naija Product Review Analyser")
st.write("Understands how Nigerians write reviews, **including Pidgin**, "
         "and shows sellers what customers are complaining about.")

# Let's create three tabs: one for shoppers, one for sellers and one about the project
tab_single, tab_file, tab_about = st.tabs(["✍️ Check one review", "📂 Analyse a file (sellers)", "ℹ️ About"])


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Tab 1: Check One Review (for shoppers)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

with tab_single:
    st.subheader("Paste a review")

    # Let's create a text box where the user can type or paste a review
    review = st.text_area("Review text", placeholder="e.g. Na wahala this product, e don spoil", height=120)

    # We only analyse the review if the user has typed something
    if review and review.strip():
        sentiments, complaints = analyse_reviews([review])
        sentiment, found = sentiments[0], complaints[0]

        # Let's show the result with an emoji
        st.markdown(f"### {emoji[sentiment]} This review is **{sentiment.upper()}**")

        # If the review is negative, let's also show what the customer is complaining about
        if sentiment == "negative":
            st.write("**What the customer is complaining about:** " + ", ".join(found))
            
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Tab 2: Analyse a File (for sellers)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

with tab_file:
    st.subheader("Upload your reviews")
    st.write("Upload a **CSV or Excel** file with one review per row "
             "(from Jumia, Konga, Instagram, WhatsApp, etc.).")

    # Let's create a button where the seller can upload their file
    uploaded = st.file_uploader("Choose a file", type=["csv", "xlsx"])

    # We only continue if the seller has uploaded a file
    if uploaded is not None:

        # Let's read the file (CSV or Excel). If it can't be read, we show an error and stop
        try:
            if uploaded.name.endswith(".csv"):
                data = pd.read_csv(uploaded)
            else:
                data = pd.read_excel(uploaded)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            st.stop()

        # Let's check that the file is not empty
        if data.empty:
            st.warning("The file is empty.")
            st.stop()

        # Every seller's file is different, so we let them choose which column has the review text
        # (we only show text columns, not number columns like ratings)
        text_columns = [col for col in data.columns if not pd.api.types.is_numeric_dtype(data[col])]
        if not text_columns:
            st.error("No text column found in this file.")
            st.stop()
        column = st.selectbox("Which column has the review text?", text_columns)

        # Let's drop empty rows, then analyse all the reviews at once
        data = data.dropna(subset=[column]).copy()
        with st.spinner("Analysing reviews..."):
            sentiments, complaints = analyse_reviews(data[column].tolist())

        # Let's add the results to the seller's data as two new columns
        data["sentiment"] = sentiments
        data["complaints"] = [", ".join(c) for c in complaints]

        # ~~~ Summary numbers ~~~
        # Let's show the total number of reviews and how many are positive, neutral and negative
        total = len(data)
        counts = data["sentiment"].value_counts()

        col1, col2, col3, col4 = st.columns(4)     # This will create 4 boxes next to each other
        col1.metric("Total reviews", total)
        for col, label in zip([col2, col3, col4], ["positive", "neutral", "negative"]):
            number = int(counts.get(label, 0))
            col.metric(f"{emoji[label]} {label.title()}", number, f"{number / total:.0%}", delta_color="off")

        # ~~~ Charts ~~~
        left, right = st.columns(2)     # This will create 2 charts next to each other

        # Chart 1: how many reviews are positive, neutral and negative
        with left:
            st.markdown("**Sentiment breakdown**")
            st.bar_chart(counts.reindex(["positive", "neutral", "negative"]).fillna(0))

        # Chart 2: the most common complaints in the negative reviews
        with right:
            st.markdown("**Most common complaints** (negative reviews only)")

            # Let's collect every complaint from the negative reviews into one list
            # (a review can count for more than one complaint)
            all_complaints = pd.Series(
                [c for s, cs in zip(sentiments, complaints) if s == "negative" for c in cs]
            )

            if all_complaints.empty:
                st.success("No negative reviews. 🎉")
            else:
                # We leave out "Other" to focus on clear complaints (the same as in our notebook)
                complaint_counts = all_complaints.value_counts().drop("Other", errors="ignore")
                if complaint_counts.empty:
                    st.info("The negative reviews did not match any complaint category.")
                else:
                    st.bar_chart(complaint_counts, horizontal=True)

        # ~~~ Negative reviews table ~~~
        # Let's show the negative reviews so the seller can read exactly what customers said
        st.markdown("**Negative reviews**")
        st.dataframe(data[data["sentiment"] == "negative"][[column, "complaints"]],
                     width="stretch", hide_index=True)

        # Let's also let the seller see all the results if they want to
        with st.expander("See all results"):
            st.dataframe(data, width="stretch", hide_index=True)

        # ~~~ Download button ~~~
        # Let's let the seller download their reviews with the sentiment and complaints added
        st.download_button(
            "⬇️ Download results as CSV",
            data.to_csv(index=False).encode("utf-8"),
            file_name="review_analysis_results.csv",
            mime="text/csv",
        )


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Tab 3: About the Project
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

with tab_about:
    st.subheader("About this app")
    st.markdown(
        """
**Group 6 - E-commerce**

- **Model:** Logistic Regression using TF-IDF word and character features
- **Trained on:** 13,110 texts from Jumia product reviews, Nigerian Pidgin texts (AfriSenti)
  and Google Play reviews of the Jumia and Jiji apps
- **Results:** F1 score (macro) of 0.563 on all test reviews and 0.590 on product reviews,
  better than VADER (0.456) and TextBlob (0.383)
- **Complaint detection:** keyword matching on negative reviews, including Pidgin phrases
  like "spoil" and "no work"

**Limitations:** neutral reviews are the hardest to detect, and vague complaints
(e.g. "I don't like it") are labelled *Other*.
"""
    )