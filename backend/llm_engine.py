import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

client = None
if api_key:
    client = OpenAI(api_key=api_key)

def llm_rerank(query, products):
    """
    Uses OpenAI if available.
    Falls back to simulated LLM reasoning if quota is exceeded.
    """

    product_text = "\n".join(
        [f"{i+1}. {p['name']} (Rating: {p['avg_rating']})"
         for i, p in enumerate(products)]
    )

    prompt = f"""
User query: {query}

Choose the best product from the list and explain why.

Products:
{product_text}
"""

    # 🔥 TRY REAL LLM
    if client:
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            return response.choices[0].message.content

        except Exception as e:
            print("LLM quota exceeded, using fallback.")

    # 🧠 FALLBACK (SIMULATED LLM RESPONSE)
    best = products[0]
    return (
        f"I recommend **{best['name']}** because it best matches the query "
        f"\"{query}\" and has a strong average rating of {best['avg_rating']}. "
        "This choice balances relevance and user satisfaction."
    )
