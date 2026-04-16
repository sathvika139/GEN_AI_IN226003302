from langchain_ollama import ChatOllama
from prompts.match_prompt import match_prompt

llm = ChatOllama(model="llama3")

def match_chain(resume_data, job_description):
    prompt = match_prompt.format(
        resume_data=resume_data,
        job_description=job_description
    )
    return llm.invoke(prompt).content