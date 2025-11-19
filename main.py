import warnings
warnings.filterwarnings("ignore")

from langchain.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import Ollama
from langchain.chains import RetrievalQA


def build_vector_store():
    print("Loading speech.txt ...")
    loader = TextLoader("speech.txt")
    documents = loader.load()

    print("Splitting text into chunks ...")
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=300,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)

    print("Creating embeddings ...")
    embed = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    print("Saving to Chroma ...")
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embed,
        persist_directory="./chroma_store"
    )
    vectordb.persist()
    return vectordb


def load_or_create_vector_store():
    embed = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    try:
        vectordb = Chroma(
            persist_directory="./chroma_store",
            embedding_function=embed
        )
        print("Loaded existing Chroma DB.")
    except:
        vectordb = build_vector_store()

    return vectordb


def start_qa():
    vectordb = load_or_create_vector_store()
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})
    llm = Ollama(model="mistral")

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=False
    )

    print("\n AmbedkarGPT is ready!")
    print("Ask any question about the speech.\n")

    while True:
        q = input("Your Question: ")
        if q.lower() == "exit":
            break

        answer = chain.run(q)
        print("\nAnswer:", answer)
        print("-" * 50)


if __name__ == "__main__":
    start_qa()
