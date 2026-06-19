from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import psycopg2
from sentence_transformers import SentenceTransformer

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── 2. LOAD MODEL & CONNECT TO DATABASE ───────────────────
model = SentenceTransformer('all-MiniLM-L6-v2')

conn = psycopg2.connect(
    host="localhost",
    port=5432,
    database="vectordb",
    user="postgres",
    password="password"
)
cursor = conn.cursor()

# ─── 3. DEFINE REQUEST FORMAT ──────────────────────────────
class SearchRequest(BaseModel):          # Define the expected structure of the search request
    query: str
    top_k: int = 3

# ─── 4. HOME ROUTE ─────────────────────────────────────────
@app.get("/")        #when user visits the root URL, this function will be called
def home():
    return {"message": "Vector Search API is running!"}

# ─── 5. SEARCH ROUTE ───────────────────────────────────────
@app.post("/search")           #when user sends a POST request to /search, this function will be called
def search(request: SearchRequest):

    # Convert query to vector
    query_vector = model.encode(request.query).tolist()

    # Search database
    cursor.execute("""
        SELECT 
            title,
            content,
            1 - (embedding <=> %s::vector) AS similarity
        FROM documents
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """, (query_vector, query_vector, request.top_k))      #using the query vector and top_k value from the request to fetch the most similar documents from the database

    results = cursor.fetchall()

    # Format results
    return {
        "query": request.query,
        "results": [
            {
                "rank": i + 1,        #rank of the result in the list
                "title": title,
                "content": content,
                "similarity_score": round(float(score), 3)
            }
            for i, (title, content, score) in enumerate(results)
        ]
    }

# ─── 6. RUN THE API ────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)