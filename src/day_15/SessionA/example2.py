# Designing and creating a high-quality evaluation dataset


############################################################################################################

import json
from typing import List, Dict, Any, Union

# ==============================================================================
# 1. High-Quality Evaluation Dataset Design
# ==============================================================================

EVAL_DATASET: List[Dict[str, Any]] = [
    {
        "id": "QA_001",
        "task": "Question Answering",
        "input_question": "What is the capital of France?",
        "context": "Paris is the capital and most populous city of France.",
        "ground_truth_answer": "Paris",
        "evaluation_criteria": {
            "metric": "exact_match",
            "threshold": 1.0,
            "weight": 0.6
        }
    },
    {
        "id": "QA_002",
        "task": "Question Answering",
        "input_question": "Explain Rayleigh scattering in simple terms.",
        "context": "The sky is blue because of Rayleigh scattering, which causes shorter blue wavelengths of sunlight to be scattered more than longer red wavelengths.",
        "ground_truth_answer": "It's why the sky is blue. Blue light is scattered more than other colors by particles in the air.",
        "evaluation_criteria": {
            "metric": "keyword_presence",
            "keywords": ["blue light", "scattered", "particles"], # Required keywords for a pass
            "weight": 0.4
        }
    },
    {
        "id": "SUM_003",
        "task": "Summarization",
        "input_text": "The 2024 Summer Olympics were held in Paris, France, from July 26 to August 11. They featured 32 sports and 329 events. Team USA topped the medal table.",
        "ground_truth_summary": "Paris hosted the 2024 Summer Olympics (July 26 - Aug 11) featuring 32 sports. Team USA led the medal count.",
        "evaluation_criteria": {
            "metric": "keyword_presence",
            "keywords": ["Paris", "2024", "Team USA", "medal"],
            "weight": 0.5
        }
    }
]

def load_evaluation_dataset() -> List[Dict[str, Any]]:
    """Returns the pre-defined evaluation dataset."""
    return EVAL_DATASET

# ==============================================================================
# 2. Metric-Based Evaluator Functions
# ==============================================================================

def exact_match_check(model_output: str, ground_truth: str) -> bool:
    """
    Checks for exact string match (case-insensitive).
    """
    return model_output.strip().lower() == ground_truth.strip().lower()

def keyword_presence_check(model_output: str, keywords: List[str]) -> bool:
    """
    Checks if ALL required keywords are present in the output.
    """
    output_lower = model_output.lower()
    return all(keyword.lower() in output_lower for keyword in keywords)

def evaluate_sample(sample: Dict[str, Any], model_output: str) -> Dict[str, Union[str, float, bool, Dict]]:
    """
    Evaluates a single sample using the defined metric and returns a dictionary.
    
    The return value is MANDATED to be a dictionary for parsing.
    """
    criteria = sample["evaluation_criteria"]
    
    # Initialize base result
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
        is_correct = keyword_presence_check(model_output, criteria["keywords"])
        evaluation_result["is_correct"] = is_correct
        evaluation_result["score"] = 1.0 if is_correct else 0.0
        evaluation_result["details"] = {
            "match_type": "Keyword Presence",
            "keywords_required": criteria["keywords"],
            "all_keywords_found": is_correct
        }
        
    # Default for unsupported metrics
    else:
        evaluation_result["details"] = {"error": "Unsupported metric."}
    
    return evaluation_result

# ==============================================================================
# 3. Aggregation of Results
# ==============================================================================

def aggregate_results(all_results: List[Dict[str, Any]]) -> Dict[str, Union[str, int, float]]:
    """Aggregates scores from all evaluation samples."""
    total_weighted_score = 0.0
    total_weight = 0.0
    correct_count = 0
    
    for result in all_results:
        # We use the 'score' from the dictionary (1.0 or 0.0 for binary metrics)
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
# 4. Execution Pipeline
# ==============================================================================

def run_evaluation_pipeline():
    """Executes the full metric-based evaluation pipeline."""
    
    dataset = load_evaluation_dataset()
    print(f"Dataset loaded with {len(dataset)} samples.")
    
    # Simulated model outputs (Replace with your actual model's outputs)
    simulated_model_outputs = {
        "QA_001": "paris", # Correct
        "QA_002": "It is why the atmosphere looks blue, due to the way light gets scattered.", # Missing one key keyword
        "SUM_003": "The 2024 Olympics were in Paris. Team USA won the medals.", # Contains all required keywords
    }
    
    all_evaluation_results = []
    
    print("\n--- Individual Sample Evaluation Results (Dictionary Output) ---")
    for sample in dataset:
        sample_id = sample["id"]
        model_output = simulated_model_outputs.get(sample_id, "NO_RESPONSE")
        
        # The evaluator returns the crucial dictionary
        result = evaluate_sample(sample, model_output)
        all_evaluation_results.append(result)
        
        # Print the structured dictionary output for verification
        print(f"\nResult for {sample_id} ({result['metric_used']}):")
        print(json.dumps(result, indent=4))
        
    # Aggregate Results
    final_summary = aggregate_results(all_evaluation_results)

    print("\n--- Final Aggregated Summary ---")
    print(json.dumps(final_summary, indent=4))

if __name__ == "__main__":
    run_evaluation_pipeline()