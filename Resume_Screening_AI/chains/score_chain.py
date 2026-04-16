from langchain_ollama import ChatOllama
from prompts.score_prompt import score_prompt

llm = ChatOllama(model="llama3")

def score_chain(match_data):
    prompt = score_prompt.format(match_data=match_data)
    return llm.invoke(prompt).content