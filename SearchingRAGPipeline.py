from operator import itemgetter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import GoogleGenerativeAIEmbeddings, GoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv
import os

load_dotenv()

print("Ingestion started")
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", api_key=os.getenv("GOOGLE_API_KEY"))
llm = GoogleGenerativeAI(model="gemini-3.5-flash-lite", api_key=os.getenv("GOOGLE_API_KEY"))
# llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", api_key=os.getenv("GOOGLE_API_KEY"))

vectorstore = PineconeVectorStore(index_name=os.environ["INDEX_NAME"], embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

prompt = ChatPromptTemplate.from_template(
    """Answer the question based on the following context: {context}
    
    Question: {question}

    Provide a detailed answer.
    """
)

def format_docs(docs):
    """ Format retrieved documents into a single string. """
    return "\n\n".join(doc.page_content for doc in docs)

def get_answer(question):
    """ Get answer to a question based on the context fetched from vector store. """
    docs = retriever.invoke(question)
    context = format_docs(docs)
    return llm.invoke(prompt.format_messages(context=context, question=question))


def retrival_chain_without_lcel(query:str):
    """ Simple retrival chain without LCEL.
    Manually retrieves documents, format them and generate a response.

    Limitations:
    - Manual Step by step execution.
    - No built-in streaming support.
    - No async support without additional code.
    - Harder to compose with other chains.
    - More verbose and error prone.
    """
    # Step: 1: Retrieve relevant documents from vector store
    docs = retriever.invoke(query)
    # Step: 2: Format the documents into context string
    context = format_docs(docs)
    # Step: 3: Format the prompt with the context and question
    messages = prompt.format_messages(context=context, question=query)
    # Step: 4: Generate a response using the formatted prompt
    response = llm.invoke(messages)
    # Step: 5: Return the response
    return response
     
def retrival_chain_with_lcel():
    """
    Retrival chain with LangChain Expression Language (LCEL).
    Uses the retriever, formatter, prompt and LLM to generate a response.

    Limitations:
    - Less verbose and error prone.
    - More efficient and faster.
    - More composable with other chains.
    - More flexible and customizable.
    """
    retrival_chain = (
        RunnablePassthrough.assign(
            context = itemgetter("question") |retriever | format_docs
            )
         | prompt | llm | StrOutputParser())
    return retrival_chain

if __name__ == "__main__":
    print("Search started")

    #Query
    query ="what is pinecone in machine learning?"

    #Option 0 : Raw invocation w/o RAG
    # print("/n" + "="* 70)
    # print("Implemetation 0: Raw LLM invocation w/o RAG")
    # print("="* 70 + "\n")
    # print("Answer:")
    # result_raw = llm.invoke(query)
    # print(result_raw)

    #Option 1 : use implemetation without LCEL
    print("/n" + "="* 70)
    print("Implemetation 1: =w/o LCEL")
    print("="* 70 + "\n")
    print("Answer:")
    result_without_lcel = retrival_chain_without_lcel(query)
    print(result_without_lcel)

    #Option 2 : use implemetation without LCEL
    print("/n" + "="* 70)
    print("Implemetation 2: With LCEL : Better Approach")
    print("="* 70 + "\n")
    print("Why LCEL is better :")
    chain_with_lcel = retrival_chain_with_lcel()
    result_with_lcel = chain_with_lcel.invoke({"question": query})
    print(result_with_lcel)