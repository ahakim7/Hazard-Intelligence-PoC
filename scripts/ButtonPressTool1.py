
#df is the master dataset created using the Master_dataset_create notebook
#First add case number column to easily fetch button press moments
df['case_num'] = None
df.loc[df['ts_flic'].notna(), 'case_num'] = range(1, df['ts_flic'].notna().sum() + 1)
#button presses are identified by non-null values in the 'ts_flic' column

# Then fetch by case number
def get_case(df, col, case, n=2):
    pos = df[df['case_num'] == case].index[0]
    pos = df.index.get_loc(pos)
    return df.iloc[max(0, pos - n) : pos + n + 1]

# Example usage: Fetch 2 rows before and after the button press in case 3
# get_case(df, 'ts_flic', case=3, n=2)