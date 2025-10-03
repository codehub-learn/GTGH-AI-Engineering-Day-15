import os
import uuid
from dotenv import load_dotenv
from langsmith import Client
import pandas as pd

# Load environment variables from .env
load_dotenv()

api_key = os.getenv("LANGSMITH_API_KEY")
if not api_key:
    raise ValueError("LANGSMITH_API_KEY is not set in the environment variables.")

# Initialize LangSmith client
client = Client(api_key=api_key)

# Define your dataset
data = {
    "inputs": ["What is the capital of France?", "What is 2 + 2?"],
    "outputs": ["Paris", "4"],
    "metadata": ["Geography", "Math"]
}

# Convert to DataFrame
df = pd.DataFrame(data)
print(df)

# Define input and output columns
input_keys = ["inputs"]
output_keys = ["outputs"]

# Upload the DataFrame as a dataset
dataset_name="demo_dataset"+ str(uuid.uuid4())[:8]
dataset = client.upload_dataframe(
    df=df,
    input_keys=input_keys,
    output_keys=output_keys,
    name = dataset_name,
    description="A sample dataset for demonstration purposes"
)

print(f"Dataset created with ID: {dataset.id} with dataset name {dataset_name}")
