import os
import uuid
from dotenv import load_dotenv
import pandas as pd
from langchain_openai import OpenAI
from langsmith import Client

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
# 3️⃣ Initialize LLM
# ----------------------
# LLM
import day_15.util.util  as util
llm = util.getOpenLLM()  

# ----------------------
# 4️⃣ Prepare dataset (DataFrame)
# ----------------------
df = pd.DataFrame({
    "inputs": [
        "Explain why the sky is blue.",
        "What is 2 + 2?",
        "Who wrote '1984'?"
    ],
    "outputs": ["", "", ""],  # empty outputs initially
    "metadata": ["science", "math", "literature"]
})

# ----------------------
# 5️⃣ Interact with LLM and fill outputs
# ----------------------
for i, row in df.iterrows():
    prompt = row["inputs"]
    response = llm.invoke(prompt).content
    df.at[i, "outputs"] = response

# ----------------------
# 6️⃣ Upload dataset to LangSmith
# ----------------------
dataset = client.upload_dataframe(
    df=df,
    input_keys=["inputs"],
    output_keys=["outputs"],
    name="intro_langsmith_dataset" + str(uuid.uuid4())[:8],
    description="Demo dataset with LLM interactions"
)

print(f"✅ Dataset uploaded. ID: {dataset.id}")

# ----------------------
# 7️⃣ Retrieve last 5 examples from LangSmith
# ----------------------
examples = client.list_examples(dataset_id=dataset.id, limit=5)
for ex in examples:
    print(f"Example ID: {ex.id}")
    print(f"Input: {ex.inputs}")
    print(f"Output: {ex.outputs}")
    print(f"Metadata: {ex.metadata}")
    print("------")
