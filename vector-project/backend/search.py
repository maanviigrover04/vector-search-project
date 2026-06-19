import psycopg2
from sentence_transformers import SentenceTransformer

# ─── 1. LOAD MODEL ─────────────────────────────────────────
model = SentenceTransformer('all-MiniLM-L6-v2')
print("Model loaded!")

# ─── 2. CONNECT TO DATABASE ────────────────────────────────
conn = psycopg2.connect(
    host="localhost",
    port=5432,
    database="vectordb",
    user="postgres",
    password="password"
)
cursor = conn.cursor()
print("Connected to database!")

# ─── 3. SEARCH FUNCTION ────────────────────────────────────
def search(query_text, top_k=3):         # Default to top 3 results, query_text is the input query
    print(f"\n🔍 Query: '{query_text}'")
    print("-" * 50)

    # Convert query to vector
    query_vector = model.encode(query_text).tolist()     

    # Find most similar documents
    cursor.execute("""
        SELECT 
            title,
            content,
            1 - (embedding <=> %s::vector) AS similarity       
        FROM documents
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """, (query_vector, query_vector, top_k))

    results = cursor.fetchall()

    # Print results
    for i, (title, content, score) in enumerate(results, 1):  # Enumerate results starting from 1
        print(f"#{i} Score: {score:.3f} | {title}")
        print(f"    {content[:80]}...")
        print()

# ─── 4. TEST QUERIES ───────────────────────────────────────
search("how do computers learn from data?")
search("what programming language should I learn?")
search("what is semantic search in databases?")

# ─── 5. CLOSE CONNECTION ───────────────────────────────────
cursor.close()
conn.close()