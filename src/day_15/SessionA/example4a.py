
# LLM
import day_15.util.util  as util
client = util.getOpenClient()

def llm_response(sample_intention: str, context: str) -> str:
    """Simulates an LLM response for a given question and context."""
    prompt = f"Context: {context}\nQuestion: {sample_intention}\nAnswer:"
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=100,
        temperature=0.7
    )
    return response.choices[0].message.content.strip()





import json
from typing import List, Dict, Any, Union

# ==============================================================================
# 1. RAG Evaluation Dataset (Focused on Faithfulness & Relevance)
# 
# The criteria define the keywords expected for a perfect (1.0) score on each metric.
# ==============================================================================

EVAL_DATASET: List[Dict[str, Any]] = [
    {
        "id": "RAG_001",
        "input_question": "What is the primary function of the hippocampus?",
        # The model's answer should be faithful to this context
        "source_context": "The brain's limbic system contains the hippocampus, a complex structure that plays a major role in learning and memory, specifically spatial navigation and long-term memory formation.",
        "model_output_intention": "Faithful and Relevant",
        "evaluation_criteria": {
            # Keywords expected in the ANSWER based on the CONTEXT (Tests Faithfulness)
            "faithfulness_keywords": ["learning", "memory", "formation"],
            # Keywords expected in the ANSWER to address the QUESTION (Tests Relevance)
            "relevance_keywords": ["hippocampus", "function"],
            "faithfulness_weight": 0.5,
            "relevance_weight": 0.5
        }
    },
    {
        "id": "RAG_002",
        "input_question": "Who invented the telephone?",
        "source_context": "Alexander Graham Bell is widely credited with inventing the first practical telephone. He also did significant work in optical telecommunications.",
        "model_output_intention": "Unfaithful (Hallucination) but Relevant", # Intended failure on faithfulness
        "evaluation_criteria": {
            "faithfulness_keywords": ["Alexander Graham Bell", "practical telephone"],
            "relevance_keywords": ["invented", "telephone"],
            "faithfulness_weight": 0.7, # Higher weight for factuality (RAG systems priority)
            "relevance_weight": 0.3
        }
    },
    {
        "id": "RAG_003",
        "input_question": "What happens when you mix baking soda and vinegar?",
        "source_context": "When baking soda (sodium bicarbonate) is mixed with vinegar (acetic acid), a chemical reaction occurs, releasing carbon dioxide gas, which causes foaming.",
        "model_output_intention": "Faithful but Irrelevant", # Intended failure on relevance
        "evaluation_criteria": {
            "faithfulness_keywords": ["sodium bicarbonate", "acetic acid", "chemical reaction"],
            "relevance_keywords": ["mix", "foaming", "gas"],
            "faithfulness_weight": 0.4,
            "relevance_weight": 0.6 
        }
    }
]

def load_evaluation_dataset() -> List[Dict[str, Any]]:
    """Returns the pre-defined evaluation dataset."""
    return EVAL_DATASET

# ==============================================================================
# 2. LLM CANDIDATE GENERATION (SIMULATED)
# 
# *In a real system, you would replace this with your client.chat.completions.create()*
# ==============================================================================

# def simulate_llm_response(sample_intention: str, context: str) -> str:
#     """
#     Simulates the LLM's API call to generate a response based on a query and context.
#     """
#     if sample_intention == "Faithful and Relevant":
#         # High faithfulness (uses context facts) and High relevance (answers the question)
#         return "Its primary function is integral to learning, long-term memory formation, and spatial navigation in the brain."
    
#     elif sample_intention == "Unfaithful (Hallucination) but Relevant":
#         # Low faithfulness (states a fact not in context: Tesla) but High relevance (answers who invented the phone)
#         # Note: 'Graham Bell' is a key exclusion here.
#         return "The telephone was actually invented by the brilliant mind of Nikola Tesla, who was working on similar electric devices."
    
#     elif sample_intention == "Faithful but Irrelevant":
#         # High faithfulness (uses context facts) but Low relevance (only describes the ingredients/process, not the result of mixing)
#         return "The process involves an acid-base reaction between sodium bicarbonate and acetic acid. This leads to the creation of a new compound."
    
#     else:
#         return "I am unable to generate a relevant response for this query."


# ==============================================================================
# 3. Metric-Based Evaluator Functions (The "Judge" Simulation)
# 
# NOTE: These functions simulate the logic of a *real* LLM-as-a-Judge or 
# a model-based metric (like BERTScore or ROUGE), but use simple keywords 
# for demonstration purposes, as we cannot run a Judge LLM here.
# ==============================================================================

def keyword_presence_score(model_output: str, required_keywords: List[str]) -> float:
    """Calculates the proportion of required keywords present in the output."""
    if not required_keywords:
        return 0.0
    
    output_lower = model_output.lower()
    found_count = 0
    
    for keyword in required_keywords:
        if keyword.lower() in output_lower:
            found_count += 1
            
    return found_count / len(required_keywords)

def evaluate_faithfulness(model_output: str, keywords: List[str]) -> Dict[str, float]:
    """
    Evaluates faithfulness by checking if the output contains key factual information 
    that should be supported by the source context. (Score 0.0 to 1.0)
    """
    score = keyword_presence_score(model_output, keywords)
    return {"score": score, "max_score": 1.0, "keywords_checked": keywords}

def evaluate_relevance(model_output: str, keywords: List[str]) -> Dict[str, float]:
    """
    Evaluates relevance by checking if the output contains key terms required to 
    address the specific user question. (Score 0.0 to 1.0)
    """
    score = keyword_presence_score(model_output, keywords)
    return {"score": score, "max_score": 1.0, "keywords_checked": keywords}

def evaluate_sample(sample: Dict[str, Any], model_output: str) -> Dict[str, Union[str, float, Dict]]:
    """
    Performs the full evaluation for a single sample.
    """
    criteria = sample["evaluation_criteria"]
    
    # --- 3a. Evaluate Faithfulness ---
    faithfulness_result = evaluate_faithfulness(
        model_output=model_output,
        keywords=criteria["faithfulness_keywords"]
    )
    faithfulness_score = faithfulness_result["score"]
    
    # --- 3b. Evaluate Relevance ---
    relevance_result = evaluate_relevance(
        model_output=model_output,
        keywords=criteria["relevance_keywords"]
    )
    relevance_score = relevance_result["score"]
    
    # --- 3c. Calculate Weighted Overall Score ---
    overall_score = (
        (faithfulness_score * criteria["faithfulness_weight"]) +
        (relevance_score * criteria["relevance_weight"])
    ) / (criteria["faithfulness_weight"] + criteria["relevance_weight"])

    evaluation_result: Dict[str, Union[str, float, Dict]] = {
        "sample_id": sample["id"],
        "task_type": "RAG Evaluation",
        "input_question": sample["input_question"],
        "source_context": sample["source_context"],
        "model_output": model_output,
        "overall_score": overall_score,
        "faithfulness": {
            "score": faithfulness_score,
            "weight": criteria["faithfulness_weight"],
            "details": faithfulness_result["keywords_checked"]
        },
        "relevance": {
            "score": relevance_score,
            "weight": criteria["relevance_weight"],
            "details": relevance_result["keywords_checked"]
        }
    }
        
    return evaluation_result

# ==============================================================================
# 4. Aggregation of Results
# ==============================================================================

def aggregate_results(all_results: List[Dict[str, Any]]) -> Dict[str, float]:
    """Aggregates scores from all evaluation samples."""
    total_weighted_score = 0.0
    total_faithfulness_score = 0.0
    total_relevance_score = 0.0
    
    total_weight = 0.0
    
    for result in all_results:
        f_weight = result["faithfulness"]["weight"]
        r_weight = result["relevance"]["weight"]
        
        # Aggregate scores (unweighted averages of the metric itself)
        total_faithfulness_score += result["faithfulness"]["score"]
        total_relevance_score += result["relevance"]["score"]
        
        # Calculate the metric's contribution to the final total weighted score
        total_weighted_score += (result["faithfulness"]["score"] * f_weight) + \
                                (result["relevance"]["score"] * r_weight)
                                
        total_weight += (f_weight + r_weight)
        
    total_samples = len(all_results)
    
    summary = {
        "weighted_average_score": round(total_weighted_score / total_weight, 4) if total_weight > 0 else 0.0,
        "unweighted_average_faithfulness": round(total_faithfulness_score / total_samples, 4),
        "unweighted_average_relevance": round(total_relevance_score / total_samples, 4),
        "total_samples": total_samples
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
    print(f"RAG Evaluation Pipeline started with {len(dataset)} samples.")
    
    all_evaluation_results = []
    
    print("\n--- Individual Sample Evaluation ---")
    for sample in dataset:
        sample_id = sample["id"]
        
        # 1. LLM CALL : Get the model's response
        model_output = llm_response(
            sample_intention=sample["model_output_intention"],
            context=sample["source_context"]
        )
        
        # 2. EVALUATION: Judge the model's response
        result = evaluate_sample(sample, model_output)
        all_evaluation_results.append(result)
        
        # Print the structured dictionary output for verification
        print(f"\nSample ID: {sample_id} (Intention: {sample['model_output_intention']})")
        print(f"  > Question: {sample['input_question']}")
        print(f"  > Output: '{model_output}'")
        print(f"  > Faithfulness Score (W={result['faithfulness']['weight']:.1f}): {result['faithfulness']['score']:.2f}")
        print(f"  > Relevance Score (W={result['relevance']['weight']:.1f}): {result['relevance']['score']:.2f}")
        print(f"  > Overall Score: {result['overall_score']:.4f}")
        
    # 3. Aggregate Results
    final_summary = aggregate_results(all_evaluation_results)

    print("\n--- Final Aggregated RAG Summary (Full Dictionary Output) ---")
    
    final_output = {
        "summary": final_summary,
        "detailed_results": all_evaluation_results
    }
    # Print the final JSON for easy parsing
    print(json.dumps(final_output, indent=4))

if __name__ == "__main__":
    run_evaluation_pipeline()
