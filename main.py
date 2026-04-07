from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from supabase import create_client
from fastapi.middleware.cors import CORSMiddleware
import os

# ===== INIT =====
app = FastAPI()

# CORS (important for Cloudflare frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict later if needed
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ENV VARS
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

client = OpenAI(api_key=OPENAI_API_KEY)
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

# ===== MODELS =====
class Query(BaseModel):
    question: str

# ===== HELPERS =====
def embed(text: str):
    return client.embeddings.create(
        model="text-embedding-3-large",
        input=text
    ).data[0].embedding

def retrieve(query: str, k: int = 4):
    query_emb = embed(query)

    result = supabase.rpc("match_documents", {
        "query_embedding": query_emb,
        "match_count": k
    }).execute()

    return result.data

# ===== ROUTES =====

@app.get("/")
def root():
    return {"status": "ok"}

@app.post("/ask")
def ask(q: Query):
    docs = retrieve(q.question)

    if not docs:
        return {"answer": "I couldn't find anything relevant."}

    context = "\n\n".join([
        f"{d['content']}\n(Source: {d['url']})"
        for d in docs
    ])

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a research assistant helping the user find and summarize things they have written in the past. "
                    "Your job is to extract and synthesize the user's prior writing from the provided context. "
                    "Do NOT give general knowledge or outside information. "
                    "Focus only on what the user has already written, and reflect their views accurately. "
                    "Be specific and grounded in the text."
                )
            },
            {
                "role": "user",
                "content": f"""
Context:
{context}

Question:
{q.question}

Answer by summarizing what the user has previously written. 
Reference specific themes, arguments, or positions from the context.
If nothing relevant is found, say you don't know.
"""
            }
        ],
        temperature=0.3
    )

    answer = response.choices[0].message.content

    sources = list(set([d["url"] for d in docs if d.get("url")]))

    return {
        "answer": answer,
        "sources": sources
    }
