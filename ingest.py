import requests
import time
import os
import re
from openai import OpenAI
from supabase import create_client
import tiktoken

# ===== CONFIG =====
SUBSTACK_API = "https://womenofabpoli.substack.com/api/v1/archive"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

client = OpenAI(api_key=OPENAI_API_KEY)
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

# ===== HELPERS =====

def fetch_posts(offset=0, limit=20):
    res = requests.get(SUBSTACK_API, params={
        "offset": offset,
        "limit": limit
    })
    res.raise_for_status()
    return res.json()

def clean_text(html):
    text = re.sub(r"<[^>]+>", "", html)
    text = re.sub(r"\n+", "\n", text)
    return text.strip()

def chunk_text(text, max_tokens=500, overlap=100):
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)

    chunks = []
    for i in range(0, len(tokens), max_tokens - overlap):
        chunk = enc.decode(tokens[i:i + max_tokens])
        chunks.append(chunk)

    return chunks

def embed(text):
    return client.embeddings.create(
        model="text-embedding-3-large",
        input=text
    ).data[0].embedding

# ===== DB HELPERS =====

def already_ingested(url):
    res = supabase.table("documents") \
        .select("id") \
        .eq("url", url) \
        .limit(1) \
        .execute()

    return len(res.data) > 0

def insert_chunk(title, url, content, embedding, published_at):
    supabase.table("documents").insert({
        "title": title,
        "url": url,
        "content": content,
        "embedding": embedding,
        "published_at": published_at
    }).execute()

# ===== MAIN =====

def ingest():
    print("Starting ingestion...")

    offset = 0
    limit = 20
    new_posts = 0

    while True:
        posts = fetch_posts(offset, limit)

        if not posts:
            break

        for post in posts:
            slug = post.get("slug")
            url = f"https://womenofabpoli.substack.com/p/{slug}"
            title = post.get("title")
            html = post.get("body_html", "")
            published = post.get("post_date")

            if already_ingested(url):
                print(f"Skipping (already ingested): {title}")
                continue

            print(f"Ingesting NEW post: {title}")

            text = clean_text(html)
            chunks = chunk_text(text)

            for chunk in chunks:
                emb = embed(chunk)
                insert_chunk(title, url, chunk, emb, published)
                time.sleep(0.2)  # rate limit safety

            new_posts += 1

        offset += limit

    print(f"Done! New posts added: {new_posts}")


if __name__ == "__main__":
    ingest()