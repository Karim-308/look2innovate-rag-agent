import os
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.prebuilt import create_react_agent
import gradio as gr

docs = TextLoader('./data/look2innovate_products.txt', encoding='utf-8').load()
chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100).split_documents(docs)
db = Chroma(collection_name='look2innovate', embedding_function=OpenAIEmbeddings(model='text-embedding-3-small'), persist_directory='./chroma_db')

@tool
def search_products(query: str) -> str:
    """Search the Look2Innovate product catalog."""
    results = db.similarity_search_with_relevance_scores(query, k=3)
    relevant = [doc.page_content for doc, score in results if score >= 0.4]
    return "\n\n".join(relevant) if relevant else "NO_CONTEXT_FOUND"

web_search = DuckDuckGoSearchRun()
llm = ChatOpenAI(model='gpt-4o-mini', temperature=0.2)
system_prompt = """You are a Look2Innovate product assistant.
- If NOT about Look2Innovate products: introduce yourself and say what you can help with.
- If about products: call search_products first. If it returns NO_CONTEXT_FOUND, call web_search."""

agent = create_react_agent(llm, [search_products, web_search], prompt=system_prompt)

def chat(message, history):
    result = agent.invoke({'messages': [('human', message)]})
    return result['messages'][-1].content

gr.ChatInterface(
    fn=chat,
    title='Look2Innovate Product Assistant',
    examples=[
        'What is the price of the Style audioguide?',
        'What is the capital of France?',
        'Where can I buy Look2Innovate products in Egypt?',
    ],
).launch()
