import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

class ClinicalRetrievalModule:
    def __init__(self, data_dir="./data/medical_guidelines", db_dir="./chroma_db"):
        self.data_dir = data_dir
        self.db_dir = db_dir
        
        # Using a fast, free local embedding model
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

        os.makedirs(self.data_dir, exist_ok=True)

        # Initialize the database
        if not os.path.exists(self.db_dir) or not os.listdir(self.db_dir):
            print("\n[INFO] No existing Vector DB found. Building from PDF guidelines...")
            self.vectorstore = self._build_vector_db()
        else:
            print("\n[INFO] Loading existing Clinical Vector DB...")
            self.vectorstore = Chroma(persist_directory=self.db_dir, embedding_function=self.embeddings)

        # --- THE UPGRADE: Similarity Score Threshold ---
        # Filters out irrelevant matches if the AI asks about a disease not in the PDFs
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": 2,
                "score_threshold": 0.35 # You can tune this between 0.3 and 0.6
            }
        )

    def _build_vector_db(self):
        """Loads PDFs, chunks them, and embeds them into ChromaDB."""
        loader = PyPDFDirectoryLoader(self.data_dir)
        documents = loader.load()

        if not documents:
            print(f"[WARNING] No PDFs found in {self.data_dir}!")
            from langchain_core.documents import Document
            documents = [Document(page_content="PROTOCOL: Standard Triage. Action: Evaluate patient clinically.")]

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        chunks = text_splitter.split_documents(documents)
        print(f"[INFO] Sliced {len(documents)} PDF pages into {len(chunks)} searchable medical chunks.")

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.db_dir
        )
        print("[INFO] Vector DB successfully built and saved!")
        return vectorstore

    def retrieve_guideline(self, condition_query):
        """Searches the database for the clinical condition and returns the relevant protocol."""
        results = self.retriever.invoke(condition_query)
        
        # If the threshold filters out all chunks, gracefully fall back!
        if not results:
            print(f"[WARN] No high-confidence guidelines found for '{condition_query}'. Using fallback.")
            return "No specific guideline found matching this pathology. Proceed with standard hospital clinical evaluation."
            
        combined_guidelines = "\n\n--- NEXT PROTOCOL CHUNK ---\n".join([doc.page_content for doc in results])
        return combined_guidelines

if __name__ == "__main__":
    retriever = ClinicalRetrievalModule()
    print("\nTesting Query: 'Cardiomegaly'")
    print("-" * 40)
    print(retriever.retrieve_guideline("Cardiomegaly"))