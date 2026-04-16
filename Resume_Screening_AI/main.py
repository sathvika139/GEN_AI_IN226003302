from dotenv import load_dotenv
from chains.extract_chain import extract_chain
from chains.match_chain import match_chain
from chains.score_chain import score_chain
from chains.explain_chain import explain_chain

load_dotenv()

job_description = """
Looking for Data Scientist with:
- Python
- Machine Learning
- Pandas
- SQL
- Deep Learning
"""

resumes = {
    "Strong": """
    Python, Machine Learning, Deep Learning, SQL, Pandas
    3 years experience in Data Science
    """,

    "Average": """
    Python, SQL
    1 year experience
    """,

    "Weak": """
    HTML, CSS
    Fresher
    """
}

for level, resume in resumes.items():
    print(f"\n===== {level} Candidate =====")

    extracted = extract_chain(resume)
    matched = match_chain(extracted, job_description)
    score = score_chain(matched)
    explanation = explain_chain(score, matched)

    print("Score:", score)
    print("Explanation:", explanation)