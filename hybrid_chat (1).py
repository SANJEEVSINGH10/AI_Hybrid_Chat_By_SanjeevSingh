# hybrid_chat.py
import json
import requests
from typing import List
from pinecone import Pinecone, ServerlessSpec
from neo4j import GraphDatabase
import config

# -----------------------------
# Config
# -----------------------------
HF_API_KEY = config.HF_API_KEY            # Your Hugging Face token
PINECONE_API_KEY = config.PINECONE_API_KEY
INDEX_NAME = config.PINECONE_INDEX_NAME
VECTOR_DIM = config.PINECONE_VECTOR_DIM
NEO4J_URI = config.NEO4J_URI
NEO4J_USER = config.NEO4J_USER
NEO4J_PASSWORD = config.NEO4J_PASSWORD
TOP_K = 5

# -----------------------------
# Initialize Pinecone & Neo4j
# -----------------------------
pc = Pinecone(api_key=PINECONE_API_KEY)
if INDEX_NAME not in pc.list_indexes().names():
    print(f"Creating index: {INDEX_NAME}")
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(INDEX_NAME)
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

# -----------------------------
# Helper functions
# -----------------------------
def embed_text(text: str) -> List[float]:
    """Generate embeddings using Hugging Face free model."""
    url = "https://api-inference.huggingface.co/pipeline/feature-extraction/sentence-transformers/all-MiniLM-L6-v2"
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}
    response = requests.post(url, headers=headers, json={"inputs": text})

    if response.status_code != 200:
        raise Exception(f"HuggingFace error: {response.text}")
    return response.json()[0]

def pinecone_query(query_text: str, top_k=TOP_K):
    """Query Pinecone index using Hugging Face embeddings."""
    vec = embed_text(query_text)
    res = index.query(
        vector=vec,
        top_k=top_k,
        include_metadata=True,
        include_values=False
    )
    return res["matches"]

def fetch_graph_context(node_ids: List[str], neighborhood_depth=1):
    """Fetch related nodes from Neo4j."""
    facts = []
    with driver.session() as session:
        for nid in node_ids:
            q = (
                "MATCH (n:Entity {id:$nid})-[r]-(m:Entity) "
                "RETURN type(r) AS rel, m.id AS id, m.name AS name, "
                "m.type AS type, m.description AS description "
                "LIMIT 10"
            )
            recs = session.run(q, nid=nid)
            for r in recs:
                facts.append({
                    "source": nid,
                    "rel": r["rel"],
                    "target_id": r["id"],
                    "target_name": r["name"],
                    "target_desc": (r["description"] or "")[:300],
                })
    return facts

def call_chat(prompt: str) -> str:
    """Generate chat response using Hugging Face LLM (free)."""
    url = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.2"
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}
    payload = {"inputs": prompt, "parameters": {"max_new_tokens": 300}}

    response = requests.post(url, headers=headers, json=payload)
    if response.status_code != 200:
        raise Exception(f"HuggingFace chat error: {response.text}")

    data = response.json()
    if isinstance(data, list) and len(data) > 0 and "generated_text" in data[0]:
        return data[0]["generated_text"]
    return json.dumps(data, indent=2)

def build_prompt(user_query, pinecone_matches, graph_facts):
    """Combine vector & graph info into chat context."""
    context = "You are a helpful travel assistant. Use the data below:\n\n"
    context += "### Vector search results ###\n"
    for m in pinecone_matches:
        meta = m["metadata"]
        context += f"- {meta.get('name', '')} ({meta.get('type', '')}) in {meta.get('city', '')}\n"

    context += "\n### Graph relationships ###\n"
    for f in graph_facts:
        context += f"- ({f['source']}) -[{f['rel']}]-> ({f['target_id']}) {f['target_name']}: {f['target_desc']}\n"

    context += f"\nUser question: {user_query}\nAnswer clearly and concisely.\n"
    return context

# -----------------------------
# Interactive chat
# -----------------------------
def interactive_chat():
    print("🤖 Hybrid Travel Assistant (Free HF + Pinecone + Neo4j)")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("You: ").strip()
        if not query or query.lower() in ("exit", "quit"):
            print("Goodbye 👋")
            break

        try:
            matches = pinecone_query(query)
            match_ids = [m["id"] for m in matches]
            graph_facts = fetch_graph_context(match_ids)
            prompt = build_prompt(query, matches, graph_facts)
            answer = call_chat(prompt)

            print("\nAssistant:", answer)
            print("-" * 60)
        except Exception as e:
            print("⚠️ Error:", e)
            print("-" * 60)

# -----------------------------
if __name__ == "__main__":
    interactive_chat()
