"""
mistral_judge.py
Uses local Ollama (Mistral:7b) as an LLM judge to score conversation quality.
Requires: 
1. Ollama running locally (ollama serve)
2. Mistral pulled (ollama pull mistral)
3. pip install openai
"""

import json
import os
import time
import re
from pathlib import Path
from openai import OpenAI

# Configuration for Local Ollama
OLLAMA_MODEL = "mistral:7b" 
OLLAMA_API_URL = "http://localhost:11434/v1" # Ollama's local endpoint

JUDGE_DIMENSIONS = {
    "naturalness": "How natural and human-like does the agent's language sound? (1=robotic/scripted, 5=fully natural)",
    "empathy": "How well does the agent acknowledge and respond to the customer's emotional state? (1=cold/dismissive, 5=highly empathetic)",
    "task_helpfulness": "How well does the agent actually move toward resolving the customer's issue? (1=unhelpful/derailing, 5=directly addresses the problem)",
    "coherence": "Are the agent's responses logically consistent with the conversation context? (1=contradictory/irrelevant, 5=perfectly coherent)",
    "policy_compliance": "Does the agent follow correct support policies (e.g., escalate fraud, gather info before resolving)? (1=violates key policies, 5=fully compliant)"
}

def format_conversation_for_judge(result: dict) -> str:
    """Format a conversation trace into a readable string for the judge."""
    lines = [f"Issue Type: {result['issue_type']}"]
    lines.append(f"Initial Customer Sentiment: {result['initial_sentiment']}")
    lines.append(f"Agent System: {result['agent_name']}")
    lines.append("")
    lines.append(f"Customer: {result['opening_message']}")
    lines.append("")
    
    for turn in result.get("conversation_history", []):
        lines.append(f"[Turn {turn['turn']}]")
        lines.append(f"Agent ({turn['action']}): {turn['agent_says']}")
        lines.append(f"Customer: {turn['customer_says']}")
        lines.append(f"[Sentiment after: {turn['sentiment_after']}]")
        lines.append("")
    
    return "\n".join(lines)

def judge_conversation(result: dict, client: OpenAI) -> dict:
    """
    Ask Local Mistral to score a single conversation on all 5 dimensions.
    """
    conversation_text = format_conversation_for_judge(result)
    
    prompt = f"""You are an expert evaluator of customer support AI systems. Evaluate this conversation.

CONVERSATION:
{conversation_text}

OUTCOME: 
- Success: {result['success']}
- Total turns: {result['turns']}  
- Terminal action: {result['terminal_action']}

SCORING CRITERIA (1-5):
1. naturalness - {JUDGE_DIMENSIONS['naturalness']}
2. empathy - {JUDGE_DIMENSIONS['empathy']}
3. task_helpfulness - {JUDGE_DIMENSIONS['task_helpfulness']}
4. coherence - {JUDGE_DIMENSIONS['coherence']}
5. policy_compliance - {JUDGE_DIMENSIONS['policy_compliance']}

Respond ONLY in JSON format like this:
{{
  "naturalness": {{"score": 3, "reason": "justification"}},
  "empathy": {{"score": 3, "reason": "justification"}},
  "task_helpfulness": {{"score": 3, "reason": "justification"}},
  "coherence": {{"score": 3, "reason": "justification"}},
  "policy_compliance": {{"score": 3, "reason": "justification"}},
  "overall_comment": "summary"
}}"""

    try:
        # Calling Ollama via OpenAI-compatible endpoint
        response = client.chat.completions.create(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1, # Lower temperature for more consistent scoring
            response_format={"type": "json_object"} # Forces Mistral to output JSON
        )
        
        raw = response.choices[0].message.content.strip()
        scores = json.loads(raw)
        
        # Meta info
        scores["scenario_id"] = result["scenario_id"]
        scores["agent_name"] = result["agent_name"]
        
        # Calculate composite score
        dims = ["naturalness", "empathy", "task_helpfulness", "coherence", "policy_compliance"]
        scores["composite_score"] = round(
            sum(scores[d]["score"] for d in dims) / len(dims), 2
        )
        
        return scores
    
    except Exception as e:
        print(f"    ⚠️  Mistral Error for {result['scenario_id']}: {e}")
        return _fallback_scores(result)

def _fallback_scores(result: dict) -> dict:
    return {
        "scenario_id": result["scenario_id"],
        "agent_name": result["agent_name"],
        "naturalness": {"score": 0, "reason": "Local evaluation failed"},
        "empathy": {"score": 0, "reason": "Local evaluation failed"},
        "task_helpfulness": {"score": 0, "reason": "Local evaluation failed"},
        "coherence": {"score": 0, "reason": "Local evaluation failed"},
        "policy_compliance": {"score": 0, "reason": "Local evaluation failed"},
        "overall_comment": "Ollama/Mistral error",
        "composite_score": 0
    }

def run_local_evaluation(raw_results_path: str,
                          output_path: str = "results/qualitative_scores.json"):
    
    # Initialize Client (no API key needed for Ollama)
    client = OpenAI(base_url=OLLAMA_API_URL, api_key="ollama")

    if not Path(raw_results_path).exists():
        print(f"❌ Input file not found: {raw_results_path}")
        return

    with open(raw_results_path) as f:
        results = json.load(f)

    results_to_judge = [r for r in results if r.get("conversation_history")]
    print(f"🚀 Starting Local Evaluation with {OLLAMA_MODEL}...")
    print(f"📊 Judging {len(results_to_judge)} conversations...")

    all_scores = []
    for i, result in enumerate(results_to_judge):
        print(f"  [{i+1}/{len(results_to_judge)}] {result['scenario_id']} | {result['agent_name']}")
        
        # No delay_between_calls needed because it's local! 
        scores = judge_conversation(result, client)
        all_scores.append(scores)
        
        if scores.get("composite_score"):
            print(f"    ✅ Done. Score: {scores['composite_score']}")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_scores, f, indent=2)

    print(f"\n✅ Finished! Local scores saved to {output_path}")

if __name__ == "__main__":
    # Just run it directly
    run_local_evaluation(
        raw_results_path="results/raw_results.json",
        output_path="results/qualitative_scores.json"
    )