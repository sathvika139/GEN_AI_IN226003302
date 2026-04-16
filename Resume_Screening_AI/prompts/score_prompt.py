from langchain_core.prompts import PromptTemplate

score_prompt = PromptTemplate(
    input_variables=["match_data"],
    template="""
Assign a score from 0 to 100.

Rules:
- All skills match → 90–100
- Partial match → 50–80
- Few skills → 20–50
- No match → 0–20

Match Data:
{match_data}

Return only a number.
"""
)