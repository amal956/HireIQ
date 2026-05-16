import pandas as pd

df = pd.read_csv('data/Resume.csv')

# Fix capitalization
df['Role'] = df['Role'].str.strip().str.title()
df['Decision'] = df['Decision'].str.strip().str.lower()

print('After fix:')
print('Unique Roles:', df['Role'].nunique())
print(df['Role'].value_counts().to_string())
