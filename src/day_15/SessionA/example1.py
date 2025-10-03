# Introduction to LLM evaluation metrics (faithfulness, relevance)

from langchain.evaluation import load_evaluator

from day_15.util.util import getLLM
llm = getLLM()

 ##################################################################################################333



# Define evaluation criteria
criteria = {
    "faithfulness": "Does the answer only include information supported by the provided reference/context?",
    "relevance": "Does the answer directly address the user’s question?"
}

# Sample data
question = "Who discovered penicillin?"
reference = "Penicillin was discovered by Alexander Fleming in 1928."
prediction = "Penicillin was discovered by Alexander Fleming in 1928, and it helped develop antibiotics."

# Evaluator
evaluator = load_evaluator("labeled_criteria", criteria=criteria, llm=llm)

# Run evaluation
results = evaluator.evaluate_strings(
    input=question,
    prediction=prediction,
    reference=reference
)

 
print(results)
#reasoning, value, score