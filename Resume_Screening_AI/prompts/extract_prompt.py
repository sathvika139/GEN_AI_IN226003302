from langchain_core.prompts import PromptTemplate

extract_prompt = PromptTemplate(
    input_variables=["resume"],
    template="""
You are an AI resume analyzer.

Extract ONLY:
- Skills
- Experience
- Tools

Rules:
- Do NOT assume anything

Resume:
{resume}

Output:
Skills: ...
Experience: ...
Tools: ...
"""
)