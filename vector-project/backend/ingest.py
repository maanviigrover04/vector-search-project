import psycopg2
import json
from sentence_transformers import SentenceTransformer

# ─── 1. LOAD THE EMBEDDING MODEL ───────────────────────────
# This downloads the model first time (~90MB), then loads it
model = SentenceTransformer('all-MiniLM-L6-v2')
print("Model loaded!")

# ─── 2. CONNECT TO THE DATABASE ────────────────────────────
conn = psycopg2.connect(
    host="localhost",
    port=5432,
    database="vectordb",
    user="postgres",
    password="password"
)
cursor = conn.cursor()
print("Connected to database!")

# ─── 3. SAMPLE DOCUMENTS ───────────────────────────────────
documents = [
    {
        "title": "Python",
        "content": "Python programming language code syntax",
        "metadata": {"category": "programming", "level": "beginner"}
    },
    {
        "title": "Machine Learning",
        "content": "Machine learning algorithms data training models",
        "metadata": {"category": "AI", "level": "intermediate"}
    },
    {
        "title": "Vector Database",
        "content": "Vector database embeddings similarity search",
        "metadata": {"category": "database", "level": "advanced"}
    },
    {
        "title": "Deep Learning",
        "content": "Deep learning neural networks layers patterns",
        "metadata": {"category": "AI", "level": "advanced"}
    },
    {
        "title": "Web Development",
        "content": "Web development HTML CSS JavaScript frontend",
        "metadata": {"category": "programming", "level": "beginner"}
    }
]

# ─── 4. EMBED AND STORE EACH DOCUMENT ──────────────────────
for doc in documents:

    # Convert text to vector
    embedding = model.encode(doc["content"]).tolist()

    # Store in database
    cursor.execute("""
        INSERT INTO documents (title, content, metadata, embedding)
        VALUES (%s, %s, %s, %s)
    """, (
        doc["title"],
        doc["content"],
        json.dumps(doc["metadata"]),
        embedding
    ))

    print(f"Stored: {doc['title']}")

# ─── 5. SAVE AND CLOSE ─────────────────────────────────────
conn.commit()
cursor.close()
conn.close()
print("All documents stored successfully!")