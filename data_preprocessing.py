from importing_lib import *
import os
from transformers import DebertaV2Tokenizer

# ── Function 1: Load Raw Data ────────────────────────────────────
def load_raw_data():
    raw_data_path = os.path.join(os.path.abspath(os.path.dirname(__file__)), 'raw_data', 'raw_data.csv')
    df = pd.read_csv(raw_data_path)
    
    # Standardize all column names at once
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    
    print(f"Raw data loaded  : {df.shape}")
    print(f"Columns available: {df.columns.tolist()}")
    print("************************")
    
    return df

# ── Function 2: Select & Validate Required Columns ───────────────
def select_columns(df):
    required_columns = ['reviewtitle', 'reviewbody', 'reviewstatus']
    
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")
    
    df = df[required_columns].copy()
    
    # Clean reviewstatus — keep only valid labels
    valid_statuses = ['Critical', 'Positive']
    print(f"Unique reviewstatus values before cleaning: {df['reviewstatus'].unique()}")
    df = df[df['reviewstatus'].isin(valid_statuses)]
    print(f"Records after keeping only valid statuses: {len(df)}")
    print("************************")
    
    return df

# ── Function 3: Clean Text ───────────────────────────────────────
def clean_text(text):
    if pd.isnull(text):
        return ""
    text = str(text)
    text = text.strip()                          # Remove leading/trailing spaces
    text = re.sub(r'http\S+', '', text)          # Remove URLs
    text = re.sub(r'[^\w\s\.\,\!\?]', '', text) # Remove special characters
    text = re.sub(r'\s+', ' ', text)             # Remove extra spaces
    return text

# ── Function 4: Combine Title + Text (Novelty) ───────────────────
def combine_title_and_text(df):
    df['reviewtitle'] = df['reviewtitle'].apply(clean_text)
    df['reviewbody']  = df['reviewbody'].apply(clean_text)
    
    df['combined_text'] = (
        "Title: "  + df['reviewtitle'] +
        " [SEP] "  +
        "Review: " + df['reviewbody']
    )
    
    print("Sample combined text:")
    print(df['combined_text'].iloc[0])
    print("************************")
    
    return df

# ── Function 5: Encode Target Label ─────────────────────────────
def encode_labels(df):
    df['label'], label_mapping = pd.factorize(df['reviewstatus'])
    
    print("Label Mapping:")
    for i, label in enumerate(label_mapping):
        print(f"  {i} → {label}")
    print("************************")
    
    return df, label_mapping

# ── Function 6: Tokenize for DeBERTa v3 ─────────────────────────
def tokenize_data(df):
    tokenizer = DebertaV2Tokenizer.from_pretrained('microsoft/deberta-v3-base')
    
    tokens = tokenizer(
        df['combined_text'].tolist(),
        padding       = True,           # Pad to same length
        truncation    = True,           # Truncate if too long
        max_length    = 512,            # DeBERTa v3 max token limit
        return_tensors= 'pt'            # Return PyTorch tensors
    )
    
    print(f"Input IDs shape      : {tokens['input_ids'].shape}")
    print(f"Attention Mask shape : {tokens['attention_mask'].shape}")
    print("************************")
    
    return tokens

# ── Function 7: Split & Save Processed Data ─────────────────────
def split_and_save(df):
    processed_path = os.path.join(os.path.dirname(__file__), 'processed')
    os.makedirs(processed_path, exist_ok=True)
    
    # Check class distribution before splitting
    print("Class distribution:")
    print(df['label'].value_counts())
    print("************************")
    
    train_data, test_data = train_test_split(
        df,
        test_size    = 0.2,
        random_state = 42,
        stratify     = df['label']   # safe now since only Critical & Positive remain
    )
    
    train_data.to_csv(os.path.join(processed_path, 'train_processed.csv'), index=False)
    test_data.to_csv(os.path.join(processed_path, 'test_processed.csv'),  index=False)
    
    print(f"Train data size : {train_data.shape}")
    print(f"Test data size  : {test_data.shape}")
    print(f"Saved to        : {processed_path}")
    print("************************")
    
    return train_data, test_data

# ── Main Function ────────────────────────────────────────────────
def main():
    print("========== STEP 1: Load Raw Data ==========")
    df = load_raw_data()
    
    print("========== STEP 2: Select Columns ==========")
    df = select_columns(df)
    
    print("========== STEP 3: Combine Title + Text ==========")
    df = combine_title_and_text(df)
    
    print("========== STEP 4: Encode Labels ==========")
    df, label_mapping = encode_labels(df)
    
    print("========== STEP 5: Tokenize for DeBERTa v3 ==========")
    tokens = tokenize_data(df)
    
    print("========== STEP 6: Split & Save ==========")
    train_data, test_data = split_and_save(df)
    
    return train_data, test_data, tokens, label_mapping

# ── Call Main ────────────────────────────────────────────────────
if __name__ == "__main__":
    train_data, test_data, tokens, label_mapping = main()
