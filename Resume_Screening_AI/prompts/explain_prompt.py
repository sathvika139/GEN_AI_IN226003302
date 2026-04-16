from langchain_core.prompts import PromptTemplate

explain_prompt = PromptTemplate(
    input_variables=["score", "match_data"],
    template="""
Explain the score.

Score:
{score}

Match Data:
{match_data}

Output:
Reason: ...
"""
)