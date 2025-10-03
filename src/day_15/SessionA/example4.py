# Designing and creating a high-quality evaluation dataset

# LLM
import day_15.util.util  as util
client = util.getOpenClient()

def llm_response(input_question: str, context: str) -> str:
    """LLM response for a given question and context."""
    prompt = f"Context: {context}\nQuestion: {input_question}\nAnswer:"
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=100,
        temperature=0.7
    )
    return response.choices[0].message.content.strip()


############################################################################################################
import json
from typing import List, Dict, Any, Union

# ==============================================================================
# 1. High-Quality Evaluation Dataset Design
# ==============================================================================

with open("data/dataset.json", "r", encoding="utf-8") as file:
    EVAL_DATASET: List[Dict[str, Any]] = json.load(file)


def load_evaluation_dataset() -> List[Dict[str, Any]]:
    """Returns the pre-defined evaluation dataset."""
    return EVAL_DATASET

# ==============================================================================
# 2. LLM CANDIDATE GENERATION (This simulates the LLM answering your query)
#    * In a real system, you replace this with an API call to your LLM (e.g., Gemini).
# ==============================================================================

# def simulate_llm_response(input_question: str, context: str) -> str:
#     """
#     Simulates the LLM's API call to generate a response based on a query and context.
#     """
#     # NOTE: This function would contain your actual LLM API call (e.g., using a client.generate_content)
    
#     if "capital of France" in input_question:
#         return "paris"
#     elif "Rayleigh scattering" in input_question:
#         # Intentionally leaves out a keyword ("particles") to test the score
#         return "It is why the atmosphere looks blue, due to the way light gets scattered."
#     elif "2024 Summer Olympics" in context:
#         return "The 2024 Olympics were in Paris. Team USA won the medals."
#     else:
#         return "I am unable to generate a relevant response for this query."


# ==============================================================================
# 3. Metric-Based Evaluator Functions (The "Judge")
# ==============================================================================

def exact_match_check(model_output: str, ground_truth: str) -> bool:
    """Checks for exact string match (case-insensitive)."""
    return model_output.strip().lower() == ground_truth.strip().lower()
   

def keyword_presence_check(model_output: str, keywords: List[str]) -> bool:
    """Checks if ALL required keywords are present in the output."""
    output_lower = model_output.lower()
    return all(keyword.lower() in output_lower for keyword in keywords)

def evaluate_sample(sample: Dict[str, Any], model_output: str) -> Dict[str, Union[str, float, bool, Dict]]:
    """
    Evaluates a single sample using the defined metric and returns a dictionary.
    """
    criteria = sample["evaluation_criteria"]
    
    evaluation_result: Dict[str, Union[str, float, bool, Dict]] = {
        "sample_id": sample["id"],
        "task_type": sample["task"],
        "model_output": model_output,
        "ground_truth": sample.get("ground_truth_answer") or sample.get("ground_truth_summary"),
        "metric_used": criteria["metric"],
        "weight": criteria["weight"],
        "is_correct": False,
        "score": 0.0,
        "details": {}
    }

    if criteria["metric"] == "exact_match":
        is_correct = exact_match_check(model_output, str(evaluation_result["ground_truth"]))
        evaluation_result["is_correct"] = is_correct
        evaluation_result["score"] = 1.0 if is_correct else 0.0
        evaluation_result["details"] = {"match_type": "Exact Match"}
    
    elif criteria["metric"] == "keyword_presence":
        keywords_required = criteria["keywords"]
        is_correct = keyword_presence_check(model_output, keywords_required)
        
        evaluation_result["is_correct"] = is_correct
        
        # Calculate coverage score
        found_count = sum(1 for keyword in keywords_required if keyword.lower() in model_output.lower())
        coverage = found_count / len(keywords_required)
            
        evaluation_result["score"] = coverage
        evaluation_result["details"] = {
            "match_type": "Keyword Presence",
            "keywords_required": keywords_required,
            "coverage": f"{coverage:.2f}",
            "all_keywords_found": is_correct
        }
        
    return evaluation_result

# ==============================================================================
# 4. Aggregation of Results
# ==============================================================================

def aggregate_results(all_results: List[Dict[str, Any]]) -> Dict[str, Union[str, int, float]]:
    """Aggregates weighted scores from all evaluation samples."""
    total_weighted_score = 0.0
    total_weight = 0.0
    correct_count = 0
    
    for result in all_results:
        total_weighted_score += result["score"] * result["weight"]
        total_weight += result["weight"]
        if result["is_correct"]:
            correct_count += 1
        
    weighted_accuracy = total_weighted_score / total_weight if total_weight > 0 else 0.0
    total_count = len(all_results)
    
    summary = {
        "overall_weighted_accuracy": f"{weighted_accuracy:.4f}",
        "raw_pass_rate": f"{correct_count / total_count:.4f}",
        "correct_samples": correct_count,
        "total_samples": total_count,
        "total_weight_used": total_weight
    }
    
    return summary

# ==============================================================================
# 5. Execution Pipeline
# ==============================================================================

def run_evaluation_pipeline():
    """
    Executes the full LLM Response Generation (Simulated) and Evaluation pipeline.
    """
    
    dataset = load_evaluation_dataset()
    print(f"Dataset loaded with {len(dataset)} samples.")
    
    all_evaluation_results = []
    
    print("\n--- Individual Sample Processing ---")
    for sample in dataset:
        sample_id = sample["id"]
        
        # 1. LLM CALL (SIMULATED): Get the model's actual response to the query
        model_output = llm_response(
            input_question=sample.get("input_question", ""),
            context=sample.get("context", "") or sample.get("input_text", "")
        )
        
        # 2. EVALUATION: Judge the model's response using the metric
        result = evaluate_sample(sample, model_output)
        all_evaluation_results.append(result)
        
        # Print the structured dictionary output for verification
        print(f"\nProcessing {sample_id} ({result['metric_used']}):")
        print(f"  Input: {sample.get('input_question') or sample.get('input_text')[:40]}...")
        print(f"  Model Output: '{model_output}'")
        print(f"  Score: {result['score']:.2f}")
        
    # 3. Aggregate Results
    final_summary = aggregate_results(all_evaluation_results)

    print("\n--- Final Aggregated Summary (Full Dictionary Output) ---")
    # Print all results as a single, final dictionary
    final_output = {
        "summary": final_summary,
        "detailed_results": all_evaluation_results
    }
    print(json.dumps(final_output, indent=4))
    with open("data/evaluation_report.json", "w") as f:
        json.dump(final_output, f, indent=4)


if __name__ == "__main__":
    run_evaluation_pipeline()