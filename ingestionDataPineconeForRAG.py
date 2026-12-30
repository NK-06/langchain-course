from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
# from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv
import os

load_dotenv()

if __name__ == "__main__":
    print("Ingestion started")
    loader = UnstructuredLoader(
        file_path=os.path.expanduser("~/Desktop/mediumBlog.txt"),
        chunking_strategy = "basic",
        max_characters = 100000,
        )
    document = loader.load()

    print("splitting...")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    text = text_splitter.split_documents(document)

    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", 
    api_key=os.getenv("GOOGLE_API_KEY"))

    print("ingesting...")
    PineconeVectorStore.from_documents(
        documents=text,                         
        embedding=embeddings,
        index_name=os.environ["INDEX_NAME"],
    )
    print("done")