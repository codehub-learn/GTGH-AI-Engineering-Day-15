import pandas as pd

# Step 1: Define evaluation samples
data = [
    {
        "id": 1,
        "input": "Who discovered penicillin?",
        "reference": "Penicillin was discovered by Alexander Fleming in 1928.",
        "category": "history_fact"
    },
    {
        "id": 2,
        "input": "What is the capital of France?",
        "reference": "The capital of France is Paris.",
        "category": "geography"
    },
    {
        "id": 3,
        "input": "Summarize the impact of climate change on polar bears.",
        "reference": "Climate change reduces sea ice, limiting polar bear hunting grounds and food supply.",
        "category": "summarization"
    },
    {
        "id": 4,
        "input": "Translate 'Good morning' to Spanish.",
        "reference": "Buenos días.",
        "category": "translation"
    },
    {
        "id": 5,
        "input": "What is 12 * 8?",
        "reference": "96",
        "category": "math"
    }
]

# Step 2: Convert to DataFrame
df = pd.DataFrame(data)

# Step 3: Save dataset
df.to_csv("evaluation_dataset.csv", index=False)
df.to_json("evaluation_dataset.json", orient="records", indent=2)

print("✅ Evaluation dataset created!")
print(df.head())
