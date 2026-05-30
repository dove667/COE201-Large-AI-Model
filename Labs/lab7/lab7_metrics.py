# Lab 7 Task 3: LLM Evaluation Pipeline [30 points]

import torch
import torch.nn.functional as F
import json
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
except ImportError:
    print("Please install transformers")
    exit(1)


def calculate_perplexity(model, tokenizer, text: str) -> float:
    """
    Calculate perplexity of text under the model.

    Perplexity = exp(average negative log-likelihood)
    Lower perplexity means the model is less "surprised" by the text.

    Args:
        model: HuggingFace causal LM model
        tokenizer: HuggingFace tokenizer
        text: Text to evaluate

    Returns:
        Perplexity value (float)
    """
    device = next(model.parameters()).device

    ### TODO: Implement perplexity calculation (20 pts)
    # Step 1: Tokenize the text into input_ids
    # Step 2: Forward pass to get logits
    # Step 3: Compute log probabilities using F.log_softmax
    # Step 4: For each position, select the log_prob of the actual next token
    #         (Hint: use logits[:, :-1] to predict tokens[1:])
    # Step 5: Calculate average negative log-likelihood
    # Step 6: Return exp(average NLL)

    # --- Your code starts here ---
    input_ids = tokenizer(text, return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits
        nll = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), input_ids[:, 1:].reshape(-1), reduction='mean')
        perplexity = torch.exp(nll).item()
    return perplexity

    # --- Your code ends here ---


def compute_log_likelihood(model, tokenizer, prompt: str, continuation: str) -> float:
    """
    Compute log-likelihood of continuation given prompt.

    This is useful for multiple-choice evaluation: compare likelihoods
    of different answer choices given the same question prompt.

    Args:
        model: HuggingFace causal LM model
        tokenizer: HuggingFace tokenizer
        prompt: The context/question
        continuation: The text to evaluate (e.g., answer choice)

    Returns:
        Log-likelihood value (float, negative)
    """
    device = next(model.parameters()).device

    ### TODO: Implement log-likelihood computation (10 pts)
    # Step 1: Tokenize prompt and continuation separately to find boundary
    # Step 2: Concatenate them and do forward pass
    # Step 3: Extract logits only for the continuation tokens
    # Step 4: Sum log probabilities of continuation tokens

    # --- Your code starts here ---
    prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    continuation_ids = tokenizer(continuation, return_tensors="pt")["input_ids"].to(device)
    input_ids = torch.cat([prompt_ids, continuation_ids], dim=1)
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits
        log_probs = F.log_softmax(logits, dim=-1)
        # 位置 t 的 log_prob 是预测 t+1 的 token
        continuation_log_probs = log_probs[:, prompt_ids.size(1)-1:-1, :] # [batch_size, continuation_length, vocab_size]
        # 从每个时间步的整个词表分布里，抽出真实答案那个 token 的分数
        # [batch_size, continuation_length]
        continuation_log_probs = continuation_log_probs.gather(2, continuation_ids.unsqueeze(-1)).squeeze(-1)
        total_log_likelihood = continuation_log_probs.sum().item()
    return total_log_likelihood
    # --- Your code ends here ---


def evaluate_multiple_choice(model, tokenizer, questions_path: str) -> dict:
    """
    Evaluate model on multiple-choice questions.

    For each question, compute log-likelihood of each answer choice
    given the question prompt, and select the one with highest likelihood.

    Args:
        model: HuggingFace causal LM model
        tokenizer: HuggingFace tokenizer
        questions_path: Path to JSON file with questions

    Returns:
        Dictionary with accuracy and per-question results
    """
    # Load questions
    with open(questions_path, 'r') as f:
        questions = json.load(f)

    results = []
    correct = 0

    for q in questions:
        question_text = q['question']
        choices = q['choices']  # List of answer strings
        correct_idx = q['answer']  # Index of correct answer

        ### TODO: Implement multiple-choice evaluation
        # For each choice, compute log-likelihood given the question
        # Select the choice with highest likelihood as prediction
        # Compare with correct answer

        # --- Your code starts here ---
        # Placeholder: predict choice 0 for all questions
        best_log_likelihood = float('-inf')
        predicted_idx = 0

        for i, choice in enumerate(choices):
            log_likelihood = compute_log_likelihood(model, tokenizer, question_text, choice)
            if log_likelihood > best_log_likelihood:
                best_log_likelihood = log_likelihood
                predicted_idx = i
        # --- Your code ends here ---

        is_correct = predicted_idx == correct_idx
        if is_correct:
            correct += 1

        results.append({
            'question': question_text,
            'predicted': choices[predicted_idx],
            'correct': choices[correct_idx],
            'is_correct': is_correct
        })

    accuracy = correct / len(questions)
    return {
        'accuracy': accuracy,
        'total': len(questions),
        'correct': correct,
        'results': results
    }


def main():
    print("=" * 60)
    print("Lab 7 Task 3: LLM Evaluation Pipeline")
    print("=" * 60)

    # Load model
    model_name = "Qwen2.5-0.5B"  # Local path
    print(f"\nLoading {model_name}...")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")
    except Exception as e:
        print(f"Failed to load model. Error: {e}")
        return

    model.eval()

    # --- Test Perplexity ---
    print("\n" + "-" * 40)
    print("Part 1: Perplexity Calculation")
    print("-" * 40)

    test_texts = [
        "The capital of France is Paris.",
        "Python is a programming language.",
        "asdfghjkl random text qwerty",  # Should have higher perplexity
    ]

    for text in test_texts:
        ppl = calculate_perplexity(model, tokenizer, text)
        print(f"Text: {text[:40]}...")
        print(f"Perplexity: {ppl:.2f}")
        print()

    # --- Test Multiple Choice Evaluation ---
    print("\n" + "-" * 40)
    print("Part 2: Multiple Choice Benchmark")
    print("-" * 40)

    benchmark_path = "mini_benchmark.json"

    try:
        eval_results = evaluate_multiple_choice(model, tokenizer, benchmark_path)
        print(f"\nAccuracy: {eval_results['accuracy']:.2%}")
        print(f"Correct: {eval_results['correct']}/{eval_results['total']}")

        # Show some results
        print("\nSample results:")
        for r in eval_results['results'][:3]:
            status = "Correct" if r['is_correct'] else "Wrong"
            print(f"  [{status}] Q: {r['question'][:50]}...")
            print(f"       Predicted: {r['predicted']}, Correct: {r['correct']}")
    except FileNotFoundError:
        print(f"Benchmark file not found: {benchmark_path}")
        print("Make sure mini_benchmark.json exists in the current directory.")

    print("\n" + "=" * 60)
    print("Task 3 execution finished!")
    print("=" * 60)


if __name__ == "__main__":
    main()