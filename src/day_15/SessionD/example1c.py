import os
import pandas as pd
from dotenv import load_dotenv
from langchain_openai import OpenAI
from langchain.evaluation import load_evaluator
from langsmith import Client

import uuid

# ----------------------
# 1️⃣ Load environment variables
# ----------------------
load_dotenv()
api_key = os.getenv("LANGSMITH_API_KEY")
if not api_key:
    raise ValueError("LANGSMITH_API_KEY not found in environment variables!")

# ----------------------
# 2️⃣ Initialize LangSmith client
# ----------------------
client = Client(api_key=api_key)

# ----------------------
# 3️⃣ Load evaluation dataset
# ----------------------
df = pd.read_csv("evaluation_dataset.csv")  # columns: id,input,reference

# ----------------------
# 4️⃣ Initialize LLM
# ----------------------
import day_15.util.util  as util
llm = util.getOpenLLM()   

# ----------------------
# 5️⃣ Load evaluator for faithfulness & relevance
# ----------------------
criteria = {
    "faithfulness": "Does the response only contain information supported by the reference?",
    "relevance": "Does the response directly answer the user’s question?"
}

evaluator = load_evaluator(
    "labeled_criteria",
    criteria=criteria,
    llm=llm
)

# ----------------------
# 6️⃣ Helper function to convert yes/no to numeric
# ----------------------
def yes_no_to_score(value: str) -> int:
    return 1 if str(value).strip().lower() == "yes" else 0

# ----------------------
# 7️⃣ Evaluation & LangSmith tracking
# ----------------------
results = []

for idx, row in df.iterrows():
    user_input = row["input"]
    reference = row["reference"]

    # Generate prediction
    prediction = llm.invoke(user_input).content

    # Evaluate prediction
    eval_result = evaluator.evaluate_strings(
        input=user_input,
        prediction=prediction,
        reference=reference,
        return_type="dict"
    )

    # Extract scores
    faithfulness_val = eval_result.get("faithfulness", {}).get("value", "No")
    relevance_val = eval_result.get("relevance", {}).get("value", "No")
    hallucination_val = "Yes" if faithfulness_val.lower() == "no" else "No"

    # Store metrics
    result = {
        "id": row["id"],
        "input": user_input,
        "reference": reference,
        "prediction": prediction,
        "faithfulness": faithfulness_val,
        "relevance": relevance_val,
        "hallucination": hallucination_val,
        "faithfulness_score": yes_no_to_score(faithfulness_val),
        "relevance_score": yes_no_to_score(relevance_val)
    }
    results.append(result)

    dataset_name = f"evaluation_pipeline_dataset_{uuid.uuid4().hex[:8]}"
    # Track example in LangSmith
    client.upload_dataframe(
        df=pd.DataFrame([result]),
        input_keys=["input"],
        output_keys=["prediction"],
        name=dataset_name,
        description="Tracking LLM outputs + evaluation metrics",
    )

# ----------------------
# 8️⃣ Compute final metrics
# ----------------------
summary_df = pd.DataFrame(results)
avg_faithfulness = summary_df["faithfulness_score"].mean()
avg_relevance = summary_df["relevance_score"].mean()
total_hallucinations = summary_df["hallucination"].value_counts().get("Yes", 0)

print(f"Average Faithfulness: {avg_faithfulness:.2f}")
print(f"Average Relevance: {avg_relevance:.2f}")
print(f"Total Hallucinations Detected: {total_hallucinations}")

# Save detailed results locally
summary_df.to_csv("eval_pipeline_results.csv", index=False)
print("✅ Evaluation and tracking complete. Results saved to eval_pipeline_results.csv")
