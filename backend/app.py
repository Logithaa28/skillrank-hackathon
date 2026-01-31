import os
from flask import Flask, render_template, request
from search import search
from llm_engine import llm_rerank

# Base directory (skillrank/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

@app.route("/", methods=["GET", "POST"])
def index():
    results = []
    query = ""
    llm_answer = None   # 🔥 NEW

    if request.method == "POST":
        query = request.form.get("query")

        if query:
            # 1️⃣ Retrieve relevant products (TF-IDF)
            results = search(query)

            # 2️⃣ Use LLM to reason over results
            if results:
                llm_answer = llm_rerank(query, results)

    return render_template(
        "index.html",
        query=query,
        results=results,
        llm_answer=llm_answer   # 🔥 NEW
    )

if __name__ == "__main__":
    app.run(debug=True)
