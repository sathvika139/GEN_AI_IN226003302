from langchain_ollama import ChatOllama
from prompts.explain_prompt import explain_prompt

llm = ChatOllama(model="llama3")

def explain_chain(score, match_data):
    prompt = explain_prompt.format(
        score=score,
        match_data=match_data
    )
    return llm.invoke(prompt).content