from huggingface_hub import delete_collection
import pandas as pd
from sentence_transformers import SentenceTransformer

BATCH_SIZE = 64
MAX_MOVIES = 2000

required_columns = ['id', 'title', 'overview', 'tagline', 'vote_average', 'release_date']
print("loading dataset")

try:
  df=pd.read_csv("/content/movies_dataset.csv",usecols=required_columns)
except:
  print("Can we??? maybe?? be each other's company??")
  exit()

df['overview'] = df['overview'].fillna(" ")
df['tagline'] = df['tagline'].fillna(" ")
df['title'] = df['title'].fillna("dummy")
df=df.head(MAX_MOVIES)

def combined_row(row):
  return f"{row['title']}: {row['tagline']}.{row['overview']}"

df['rich_text'] = df.apply(combined_row, axis=1)

print(f"Prepared {len(df)} movies for embedding.")

model = SentenceTransformer("all-MiniLm-L6-v2")
client = chromadb.PersistentClient(path="/movie_db_storage")

try:
  client.delete_collection(name="movies")
except:
  pass

collection = client.create_collection(name="movies")

print("Starting Batch Embedding... this ensures your RAM doesn't crash.")

batch_size = len(df) // BATCH_SIZE + 1

for i in range(batch_size):
  start_idx = i * BATCH_SIZE
  end_idx = start_idx + BATCH_SIZE

  batch = df.iloc[start_idx:end_idx]

  batch_texts = batch['rich_text'].tolist()
  batch_ids = batch['id'].astype(str).tolist()

  metadata = []
  for _,row in batch.iterrows():
    metadata.append({
        "title" : row['title'],        
        "rating": row['vote_average'],
        "year": str(row['release_date'])[:4] if pd.notnull(row['release_date']) else "N/A"         
    })

  embeddings = model.encode(batch_texts).tolist()

  collection.add(
      documents=batch_texts,
      embeddings=embeddings,
      ids=batch_ids,
      metadatas=metadata
  )
  print(f"Processed batch {i+1}/{total_batches}")

print("indexing complete!\n")


while True:
  inp = input("Describe the movie you want (or 'q' to quit):")
  if inp.lower() in ['quit']:
    break

  inp_vector = model.encode([inp]).tolist()

  result = collection.query(
      query_embeddings = inp_vector,
      n_results = 3
  )

  for i in range(len(result['ids'][0])):
    title = result['metadatas'][0][i]['title']
    year = result['metadatas'][0][i]['year']
    rating = result['metadatas'][0][i]['rating']
    dist = result['distance'][0][i]

    print(f"Title: {title} ({year}) | Rating: {rating}/10")
    print(f"Context Match: {snippet}")
    print("-" * 20)
