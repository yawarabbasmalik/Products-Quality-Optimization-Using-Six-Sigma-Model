from importing_lib import *
import os
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer

# ── Function 1: Load Processed Data ─────────────────────────────
def load_processed_data():
    processed_path = os.path.join(os.path.abspath(os.path.dirname(__file__)), 'processed')
    
    train_data = pd.read_csv(os.path.join(processed_path, 'train_processed.csv'))
    test_data  = pd.read_csv(os.path.join(processed_path, 'test_processed.csv'))
    
    print(f"Train data loaded : {train_data.shape}")
    print(f"Test data loaded  : {test_data.shape}")
    print("************************")
    
    return train_data, test_data

# ── Function 2: Length Features (all three separately) ──────────
def length_features(df):
    # ── ReviewTitle ──
    df['title_word_count']     = df['reviewtitle'].apply(lambda x: len(str(x).split()))
    df['title_char_count']     = df['reviewtitle'].apply(lambda x: len(str(x)))

    # ── ReviewBody ──
    df['body_word_count']      = df['reviewbody'].apply(lambda x: len(str(x).split()))
    df['body_char_count']      = df['reviewbody'].apply(lambda x: len(str(x)))

    # ── Combined Text ──
    df['combined_word_count']  = df['combined_text'].apply(lambda x: len(str(x).split()))
    df['combined_char_count']  = df['combined_text'].apply(lambda x: len(str(x)))

    # ── Cross Features ──
    df['title_body_word_ratio'] = df['title_word_count'] / (df['body_word_count'] + 1)

    print("Length features added:")
    print(df[['title_word_count', 'body_word_count',
              'combined_word_count', 'title_body_word_ratio']].head())
    print("************************")

    return df

# ── Function 3: Sentiment Features (all three separately) ────────
def sentiment_features(df):
    analyzer = SentimentIntensityAnalyzer()

    # ── ReviewTitle sentiment ──
    df['title_sentiment_pos']  = df['reviewtitle'].apply(
        lambda x: analyzer.polarity_scores(str(x))['pos'])
    df['title_sentiment_neg']  = df['reviewtitle'].apply(
        lambda x: analyzer.polarity_scores(str(x))['neg'])
    df['title_sentiment_neu']  = df['reviewtitle'].apply(
        lambda x: analyzer.polarity_scores(str(x))['neu'])
    df['title_sentiment_comp'] = df['reviewtitle'].apply(
        lambda x: analyzer.polarity_scores(str(x))['compound'])

    # ── ReviewBody sentiment ──
    df['body_sentiment_pos']   = df['reviewbody'].apply(
        lambda x: analyzer.polarity_scores(str(x))['pos'])
    df['body_sentiment_neg']   = df['reviewbody'].apply(
        lambda x: analyzer.polarity_scores(str(x))['neg'])
    df['body_sentiment_neu']   = df['reviewbody'].apply(
        lambda x: analyzer.polarity_scores(str(x))['neu'])
    df['body_sentiment_comp']  = df['reviewbody'].apply(
        lambda x: analyzer.polarity_scores(str(x))['compound'])

    # ── Combined Text sentiment ──
    df['combined_sentiment_pos']  = df['combined_text'].apply(
        lambda x: analyzer.polarity_scores(str(x))['pos'])
    df['combined_sentiment_neg']  = df['combined_text'].apply(
        lambda x: analyzer.polarity_scores(str(x))['neg'])
    df['combined_sentiment_neu']  = df['combined_text'].apply(
        lambda x: analyzer.polarity_scores(str(x))['neu'])
    df['combined_sentiment_comp'] = df['combined_text'].apply(
        lambda x: analyzer.polarity_scores(str(x))['compound'])

    # ── Cross Features ──
    # Mismatch between title and body sentiment — key defect signal
    df['sentiment_mismatch']      = abs(
        df['title_sentiment_comp'] - df['body_sentiment_comp']
    )

    print("Sentiment features added:")
    print(df[['title_sentiment_comp', 'body_sentiment_comp',
              'combined_sentiment_comp', 'sentiment_mismatch']].head())
    print("************************")

    return df

# ── Function 4: TF-IDF Features (all three separately) ──────────
def tfidf_features(train_df, test_df):

    # ── TF-IDF on ReviewTitle ──
    tfidf_title = TfidfVectorizer(max_features=100, ngram_range=(1, 2), stop_words='english')
    train_tfidf_title = tfidf_title.fit_transform(train_df['reviewtitle'])
    test_tfidf_title  = tfidf_title.transform(test_df['reviewtitle'])

    # ── TF-IDF on ReviewBody ──
    tfidf_body  = TfidfVectorizer(max_features=300, ngram_range=(1, 2), stop_words='english')
    train_tfidf_body  = tfidf_body.fit_transform(train_df['reviewbody'])
    test_tfidf_body   = tfidf_body.transform(test_df['reviewbody'])

    # ── TF-IDF on Combined Text ──
    tfidf_combined = TfidfVectorizer(max_features=500, ngram_range=(1, 2), stop_words='english')
    train_tfidf_combined = tfidf_combined.fit_transform(train_df['combined_text'])
    test_tfidf_combined  = tfidf_combined.transform(test_df['combined_text'])

    print(f"TF-IDF title shape    — train: {train_tfidf_title.shape}    test: {test_tfidf_title.shape}")
    print(f"TF-IDF body shape     — train: {train_tfidf_body.shape}   test: {test_tfidf_body.shape}")
    print(f"TF-IDF combined shape — train: {train_tfidf_combined.shape} test: {test_tfidf_combined.shape}")
    print("************************")

    return (train_tfidf_title,    test_tfidf_title,
            train_tfidf_body,     test_tfidf_body,
            train_tfidf_combined, test_tfidf_combined,
            tfidf_title, tfidf_body, tfidf_combined)

# ── Function 5: Rating Features ──────────────────────────────────
def rating_features(df):
    # Normalize rating to 0-1
    df['normalized_rating']      = df['reviewrating'] / 5.0

    # Gap between rating and sentiment — high rating + negative text = defect signal
    df['rating_title_gap']       = df['normalized_rating'] - (df['title_sentiment_comp'] + 1) / 2
    df['rating_body_gap']        = df['normalized_rating'] - (df['body_sentiment_comp']  + 1) / 2
    df['rating_combined_gap']    = df['normalized_rating'] - (df['combined_sentiment_comp'] + 1) / 2

    # Suspicious review flag
    df['suspicious_review']      = (
        (df['reviewrating'] >= 4) & (df['reviewstatus'] == 'Critical')
    ).astype(int)

    print("Rating features added:")
    print(df[['normalized_rating', 'rating_title_gap',
              'rating_body_gap', 'suspicious_review']].head())
    print("************************")

    return df

# ── Function 6: Save Engineered Data ────────────────────────────
def save_engineered_data(train_df, test_df):
    engineered_path = os.path.join(os.path.abspath(os.path.dirname(__file__)), 'engineered')
    os.makedirs(engineered_path, exist_ok=True)

    train_df.to_csv(os.path.join(engineered_path, 'train_engineered.csv'), index=False)
    test_df.to_csv(os.path.join(engineered_path,  'test_engineered.csv'),  index=False)

    print(f"Train engineered shape : {train_df.shape}")
    print(f"Test engineered shape  : {test_df.shape}")
    print(f"Saved to               : {engineered_path}")
    print("************************")

# ── Main Function ────────────────────────────────────────────────
def main():
    print("========== STEP 1: Load Processed Data ==========")
    train_data, test_data = load_processed_data()

    print("========== STEP 2: Length Features ==========")
    train_data = length_features(train_data)
    test_data  = length_features(test_data)

    print("========== STEP 3: Sentiment Features ==========")
    train_data = sentiment_features(train_data)
    test_data  = sentiment_features(test_data)

    print("========== STEP 4: Rating Features ==========")
    train_data = rating_features(train_data)
    test_data  = rating_features(test_data)

    print("========== STEP 5: TF-IDF Features ==========")
    (train_tfidf_title,    test_tfidf_title,
     train_tfidf_body,     test_tfidf_body,
     train_tfidf_combined, test_tfidf_combined,
     tfidf_title, tfidf_body, tfidf_combined) = tfidf_features(train_data, test_data)

    print("========== STEP 6: Save Engineered Data ==========")
    save_engineered_data(train_data, test_data)

    return (train_data, test_data,
            train_tfidf_title,    test_tfidf_title,
            train_tfidf_body,     test_tfidf_body,
            train_tfidf_combined, test_tfidf_combined)

# ── Call Main ────────────────────────────────────────────────────
if __name__ == "__main__":
    (train_data, test_data,
     train_tfidf_title,    test_tfidf_title,
     train_tfidf_body,     test_tfidf_body,
     train_tfidf_combined, test_tfidf_combined) = main()
