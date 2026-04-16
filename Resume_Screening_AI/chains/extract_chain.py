from langchain_ollama import ChatOllama
from prompts.extract_prompt import extract_prompt

llm = ChatOllama(model="llama3")

def extract_chain(resume):
    prompt = extract_prompt.format(resume=resume)
    return llm.invoke(prompt).content