from importing_lib import *
import os

# ── Function 1: Read Data ────────────────────────────────────────
def read_data():
    df = pd.read_csv("Defective_Products.csv", encoding='latin-1', low_memory=False)
    
    # Standardize column names immediately after loading
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    
    # Drop unnamed/empty columns
    df = df.loc[:, ~df.columns.str.startswith('unnamed')]
    
    print("First 5 rows:")
    print(df.head())
    print("************************")
    
    print("Data Shape:", df.shape)
    print("************************")
    
    print("Columns:", df.columns.tolist())
    print("************************")
    
    print("Data Info:")
    print(df.info())
    print("************************")
    
    return df

def clean_data(df):
    print("Null values per column:")
    print(df.isnull().sum())
    print("************************")
    
    print(f"Total records before cleaning: {len(df)}")
    print("************************")
    
    # Step 1: Remove null ReviewTitle
    df = df.dropna(subset=['reviewtitle'])
    print(f"Records after removing null reviewtitle : {len(df)}")
    
    # Step 2: Remove null ReviewBody
    df = df.dropna(subset=['reviewbody'])
    print(f"Records after removing null reviewbody  : {len(df)}")
    
    # Step 3: Remove duplicates based on review content
    duplicates = df.duplicated(subset=['reviewtitle', 'reviewbody'], keep='first')
    print(f"Duplicate reviews found: {duplicates.sum()}")
    df = df.drop_duplicates(subset=['reviewtitle', 'reviewbody'], keep='first')
    print(f"Records after removing duplicates: {len(df)}")
    print("************************")
    
    return df

# ── Function 3: Save Raw Data ────────────────────────────────────
def save_raw_data(df):
    # Use absolute path instead of __file__
    base_path = os.path.abspath(os.path.dirname(__file__))
    raw_data_path = os.path.join(base_path, 'raw_data')
    os.makedirs(raw_data_path, exist_ok=True)
    
    save_file = os.path.join(raw_data_path, 'raw_data.csv')
    df.to_csv(save_file, index=False)
    
    print(f"Raw data size     : {df.shape}")
    print(f"Raw data saved to : {save_file}")  # prints exact path
    print("************************")
    
    return df

# ── Main Function ────────────────────────────────────────────────
def main():
    print("========== STEP 1: Reading Data ==========")
    df = read_data()
    
    print("========== STEP 2: Cleaning Data ==========")
    df = clean_data(df)
    
    print("========== STEP 3: Saving Raw Data ==========")
    df = save_raw_data(df)
    
    return df

# ── Call Main ────────────────────────────────────────────────────
if __name__ == "__main__":
    df = main()