import pandas as pd

base = r'c:\Users\IRON LAPTOP\Desktop\Graduation Project\data\processed'

df = pd.read_parquet(f'{base}/canonical_legal_corpus.parquet')
print('=== canonical_legal_corpus ===')
print(f'Rows: {len(df)}')
print(f'Columns: {list(df.columns)}')
print(f'Sources: {df["source_dataset"].value_counts().to_dict()}')
print(f'Chunk types: {df["chunk_type"].value_counts().to_dict()}')
print(f'Unique laws: {df["law_name"].nunique()}')
print(f'Text avg len: {df["text"].str.len().mean():.0f} chars')
print()

df2 = pd.read_parquet(f'{base}/legal_chunks.parquet')
print('=== legal_chunks (RAG-ready) ===')
print(f'Rows: {len(df2)}')
print(f'Chunk types: {df2["chunk_type"].value_counts().to_dict()}')
print(f'Avg text len: {df2["text"].str.len().mean():.0f} chars')
has_parent = (df2["parent_chunk_id"].notna() &
              (df2["parent_chunk_id"] != "")).sum()
print(f'Chunks with parent reference: {has_parent}')
print()

df3 = pd.read_parquet(f'{base}/training_source.parquet')
print('=== training_source (fine-tuning ready) ===')
print(f'Rows: {len(df3)}')
print(f'Columns: {list(df3.columns)}')
print(f'Sources: {df3["source_dataset"].value_counts().to_dict()}')
