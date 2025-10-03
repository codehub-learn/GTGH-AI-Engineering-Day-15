# Using LangChain's evaluation chains (eval chains)

# Designing and creating a high-quality evaluation dataset

# LLM
import day_15.util.util  as util
llm = util.getOpenLLM() 


import pandas as pd
from langchain_core.prompts import PromptTemplate
from langchain_openai import OpenAI
from langchain.evaluation import load_evaluator

# ----------------------
# 1. Load dataset
# ----------------------
df = pd.read_csv("data/evaluation_dataset.csv")  # columns: id,input,reference

# ----------------------
# 2. Initialize LLM
# ----------------------
 

# ----------------------
# 3. Define evaluation criteria
# ----------------------
criteria = {
    "faithfulness": "Does the response contain only information supported by the reference?",
    "relevance": "Does the response directly answer the user’s question?"
}

# ----------------------
# 4. Load the evaluator
# ----------------------
evaluator = load_evaluator(
    "labeled_criteria",
    criteria=criteria,
    llm=llm
)

# ----------------------
# 5. Helper to convert yes/no to numeric
# ----------------------
def yes_no_to_score(value: str) -> int:
    return 1 if str(value).strip().lower() == "yes" else 0

# ----------------------
# 6. Run evaluation chain
# ----------------------
results = []

for idx, row in df.iterrows():
    user_input = row["input"]
    reference = row["reference"]

    # Generate model output
    prediction = llm.invoke(user_input).content

    # Evaluate using the evaluator (as an evaluation chain)
    eval_result = evaluator.evaluate_strings(
        input=user_input,
        prediction=prediction,
        reference=reference,
        return_type="dict"  # ensure structured output
    )

    # Extract scores
    faithfulness_val = eval_result.get("faithfulness", {}).get("value", "No")
    relevance_val = eval_result.get("relevance", {}).get("value", "No")

    results.append({
        "id": row["id"],
        "input": user_input,
        "reference": reference,
        "prediction": prediction,
        "faithfulness_value": faithfulness_val,
        "relevance_value": relevance_val,
        "faithfulness_score": yes_no_to_score(faithfulness_val),
        "relevance_score": yes_no_to_score(relevance_val)
    })

# ----------------------
# 7. Build DataFrame and compute metrics
# ----------------------
summary_df = pd.DataFrame(results)
avg_faithfulness = summary_df["faithfulness_score"].mean()
avg_relevance = summary_df["relevance_score"].mean()

print("Average Faithfulness:", avg_faithfulness)
print("Average Relevance:", avg_relevance)

# Save detailed results
summary_df.to_csv("data/eval_chain_results.csv", index=False)
print("✅ Evaluation completed and saved to eval_chain_results.csv")
