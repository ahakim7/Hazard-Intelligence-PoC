#df is the master dataset created using the Master_dataset_create notebook
#Creates a list of all button presses and surrounding data,categorized by case number
def get_all_cases(df, col, n=2):
    positions = df[col].notna().values.nonzero()[0]
    chunks = []
    for i, pos in enumerate(positions, start=1):
        chunk = df.iloc[max(0, pos - n) : pos + n + 1].copy()
        chunk.insert(0, 'case_num', i)  # case_num as first column
        chunks.append(chunk)
    
    return pd.concat(chunks).drop_duplicates(subset=df.columns.tolist())

# example usage: Get all button press cases with 2 rows before and after each press
# result = get_all_cases(df, 'ts_flic', n=2)
