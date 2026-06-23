import os
from dotenv import load_dotenv
from typing import List
import chromadb
from chromadb.utils import embedding_functions
from datasets import load_dataset
from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()

# 环境参数读取
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 512))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 64))
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "./chroma_db")

def build_text_splitter() -> RecursiveCharacterTextSplitter:
    """构建文本切片器，配置块大小与重叠长度"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    return splitter

def load_hotpotqa_corpus(sample_limit: int = 40) -> List[dict]:
    """加载HotpotQA数据集，保证文档数量≥30"""
    dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train[:{}]".format(sample_limit))
    docs = []
    for idx, item in enumerate(dataset):
        title_list = item["context"]["title"]
        text_list = item["context"]["sentences"]
        for doc_title, sent_group in zip(title_list, text_list):
            full_doc_text = " ".join(sent_group)
            docs.append({
                "doc_id": f"doc_{idx}_{doc_title}",
                "content": full_doc_text,
                "min_role": "intern"
            })
    return docs

def init_chroma_vector_store():
    """初始化Chroma向量库与嵌入函数"""
    client = chromadb.PersistentClient(path=VECTOR_STORE_PATH)
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL_NAME
    )
    collection = client.get_or_create_collection(
        name="enterprise_corpus",
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}
    )
    return client, collection, embedding_fn

def run_ingestion_pipeline():
    """完整RAG数据入库流水线：加载数据集→切片→存入向量库"""
    print(f"[Ingestion] Chunk Size: {CHUNK_SIZE}, Overlap: {CHUNK_OVERLAP}")
    documents = load_hotpotqa_corpus(sample_limit=40)
    print(f"[Ingestion] Loaded {len(documents)} raw documents")

    text_splitter = build_text_splitter()
    all_chunks = []
    chunk_metadata = []
    chunk_ids = []

    chunk_counter = 0
    for doc in documents:
        chunks = text_splitter.split_text(doc["content"])
        for chunk in chunks:
            chunk_id = f"chunk_{chunk_counter}"
            all_chunks.append(chunk)
            chunk_metadata.append({
                "document_id": doc["doc_id"],
                "min_role": doc["min_role"]
            })
            chunk_ids.append(chunk_id)
            chunk_counter += 1

    _, collection, _ = init_chroma_vector_store()
    collection.add(
        ids=chunk_ids,
        documents=all_chunks,
        metadatas=chunk_metadata
    )
    print(f"[Ingestion] Successfully inserted {len(all_chunks)} chunks into Chroma DB")
    return collection

if __name__ == "__main__":
    run_ingestion_pipeline()