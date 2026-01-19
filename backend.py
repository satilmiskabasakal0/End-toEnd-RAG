import os
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv
import utils  # Importing our new utils module

# --- CONFIGURATION ---
DB_PATH = "./chroma_db"
COLLECTION_NAME = "knowledge_base"
EMBEDDING_MODEL = "text-embedding-004"
GENERATION_MODEL = "gemini-2.5-flash"
DISTANCE_THRESHOLD = 0.75

class RAGPipeline:
    def __init__(self):
        """Initializes the RAG pipeline, setting up API clients and the Vector DB."""
        load_dotenv()
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("API Key not found! Please check your .env file.")
        
        # Initialize Google GenAI Client
        self.client = genai.Client(api_key=api_key)
        
        # Initialize ChromaDB (Vector Database)
        self.db_client = chromadb.PersistentClient(path=DB_PATH)
        self.collection = self.db_client.get_or_create_collection(name=COLLECTION_NAME)

    def ingest_pdf(self, uploaded_file) -> int:
        """
        Processes a PDF file: extracts text, chunks it, embeds it, and saves to DB.
        """
        # 1. Use utils to get text
        text = utils.extract_text_from_pdf(uploaded_file)
        if not text:
            return 0
            
        # 2. Use utils to chunk text
        chunks = utils.create_chunks(text, chunk_size=1000, overlap=50)
        
        # 3. Prepare Metadata
        file_name = uploaded_file.name
        ids = [f"{file_name}_{i}" for i in range(len(chunks))]
        metadatas = [{"source": file_name} for _ in range(len(chunks))]
        
        # 4. Generate Embeddings via API
        vectors = []
        for chunk in chunks:
            response = self.client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=chunk,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
            )
            vectors.append(response.embeddings[0].values)
            
        # 5. Save to ChromaDB
        self.collection.add(
            documents=chunks,
            embeddings=vectors,
            metadatas=metadatas,
            ids=ids
        )
        return len(chunks)

    def list_files(self) -> list[str]:
        """Returns a list of unique filenames currently in the database."""
        result = self.collection.get(include=['metadatas'])
        unique_files = set()
        for meta in result['metadatas']:
            if meta and 'source' in meta:
                unique_files.add(meta['source'])
        return list(unique_files)

    def delete_file(self, file_name: str):
        """Removes all chunks associated with a specific file."""
        self.collection.delete(where={"source": file_name})

    def query(self, user_question: str, chat_history: str) -> tuple[str, list[str]]:
        """
        The main RAG logic:
        1. Translates/Expands query.
        2. Retrieves relevant docs.
        3. Generates answer.
        """
        
        # Step A: Query Expansion (Cross-Lingual Search)
        expansion_prompt = f"""
        Act as a search engine optimizer.
        1. Translate the following text to English explicitly.
        2. Add 3-5 related technical keywords to improve vector matching.
        Output ONLY the final string.
        Original Text: {user_question}
        """
        trans_resp = self.client.models.generate_content(
            model=GENERATION_MODEL, contents=expansion_prompt
        )
        search_query = trans_resp.text.strip()

        # Step B: Embedding the Query
        query_embedding = self.client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=search_query,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
        ).embeddings[0].values

        # Step C: Retrieval
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=5,
            include=['documents', 'distances', 'metadatas']
        )

        # Step D: Filtering by Distance
        relevant_context = []
        sources = set()
        
        if results['documents']:
            for i, dist in enumerate(results['distances'][0]):
                if dist < DISTANCE_THRESHOLD:
                    relevant_context.append(results['documents'][0][i])
                    meta = results['metadatas'][0][i]
                    if meta and 'source' in meta:
                        sources.add(meta['source'])

        context_text = "\n\n".join(relevant_context) if relevant_context else "No relevant context found."

        # Step E: Generation
        system_instruction = f"""
        You are a helpful AI assistant. Use the provided Context to answer the User Question.
        - If the user asks in Turkish, answer in Turkish.
        - If the user asks in English, answer in English.
        - If the answer is not in the context, state that you do not know.
        
        CONTEXT:
        {context_text}
        
        CHAT HISTORY:
        {chat_history}
        """
        
        final_response = self.client.models.generate_content(
            model=GENERATION_MODEL,
            contents=f"{system_instruction}\nUser Question: {user_question}"
        )
        
        return final_response.text, list(sources)