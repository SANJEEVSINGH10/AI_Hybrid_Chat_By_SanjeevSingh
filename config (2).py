# config.py — for Pinecone + local Hugging Face embeddings 
# ----------------------------- #

Neo4j Database (optional, ignore if not using)
# ----------------------------- 
NEO4J_URI = "bolt://localhost:7687" 
NEO4J_USER = "neo4j" 
NEO4J_PASSWORD = "NEO4J_PASSWORD" 

# ----------------------------- 
# Free Tier Option Available #
----------------------------- 

HF_API_KEY = "HF_API_KEY" 
GROQ_API_KEY = "GROQ_API_KEY" 

# ----------------------------- # 
    Pinecone Configuration 
# ----------------------------- 

PINECONE_API_KEY = "PINECONE_API_KEY" # your Pinecone API key 
PINECONE_ENV = "us-east-1" # region for Pinecone serverless index (must match pinecone_upload.py) 
PINECONE_INDEX_NAME = "vietnam-travel" 
PINECONE_VECTOR_DIM = 384 # dimension for all-MiniLM-L6-v2 embeddings (Hugging Face model)