\# WOABP RAG Backend



FastAPI backend for querying Substack content using OpenAI + Supabase.



\## Endpoints



POST /ask

{

&#x20; "question": "your question"

}



\## Deploy



\- Use Render

\- Add environment variables:

&#x20; - OPENAI\_API\_KEY

&#x20; - SUPABASE\_URL

&#x20; - SUPABASE\_KEY

