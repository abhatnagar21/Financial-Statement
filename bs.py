
import numpy as np
import faiss
from pypdf import PdfReader
from google import genai

# ==============================
# 1️⃣ Initialize Gemini Client
# ==============================
API_KEY = "API"   # <-- Put your API key here

client = genai.Client(api_key=API_KEY)

# ==============================
# 2️⃣ Extract Text from PDF
# ==============================
def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


# ==============================
# 3️⃣ Chunk Text
# ==============================
def chunk_text(text, chunk_size=500):
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i+chunk_size])
    return chunks


# ==============================
# 4️⃣ Create Embeddings
# ==============================
def create_embeddings(chunks, batch_size=50):

    all_embeddings = []

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]

        response = client.models.embed_content(
            model="models/gemini-embedding-001",
            contents=batch
        )

        batch_embeddings = [e.values for e in response.embeddings]
        all_embeddings.extend(batch_embeddings)

    return np.array(all_embeddings).astype("float32")


# ==============================
# 5️⃣ Build Vector Index
# ==============================
def build_faiss_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index


# ==============================
# 6️⃣ Retrieve Relevant Context
# ==============================
def retrieve(query, index, chunks, k=3):
    response = client.models.embed_content(
        model="text-embedding-004",
        contents=query
    )

    query_embedding = response.embeddings[0].values
    query_embedding = np.array([query_embedding]).astype("float32")

    distances, indices = index.search(query_embedding, k)
    retrieved_chunks = [chunks[i] for i in indices[0]]

    return "\n\n".join(retrieved_chunks)


# ==============================
# 7️⃣ Ask Gemini with Context
# ==============================
def ask_question(query, index, chunks):
    context = retrieve(query, index, chunks)

    prompt = f"""
    You are a CFA-level financial statement analysis expert.

    Use ONLY the context below to answer the question.

    Context:
    {context}

    Question:
    {query}
    """

    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=prompt
    )

    return response.text


# ==============================
# 8️⃣ Main Bot Function
# ==============================
def run_bot(pdf_path):
    print("📄 Reading Financial Statement...")
    text = extract_text_from_pdf(pdf_path)

    print("✂️ Chunking Text...")
    chunks = chunk_text(text)

    print("🧠 Creating Embeddings...")
    embeddings = create_embeddings(chunks)

    print("📊 Building Vector Index...")
    index = build_faiss_index(embeddings)

    print("\n✅ Financial Statement Bot Ready!")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("Ask a question: ")
        if query.lower() == "exit":
            break

        answer = ask_question(query, index, chunks)
        print("\n📌 Answer:\n", answer)
        print("\n" + "="*50 + "\n")


# ==============================
# Run Script
# ==============================
if __name__ == "__main__":
    pdf_path = input("Enter path to financial statement PDF: ")
    run_bot(pdf_path)
