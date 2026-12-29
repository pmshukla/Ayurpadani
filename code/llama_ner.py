import json
import time
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

JSON_PATH = "Final_Data.json"

OUTPUT_PATH = "Llama_evaluation.json"

MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"

LABELS = ["DRAVYA", "DOSHA", "VYADHI", "O"]

MAX_RETRIES = 1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", DEVICE)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("Loading dataset...")

with open(JSON_PATH, "r", encoding="utf-8") as f:
    dataset = json.load(f)

print("Total verses:", len(dataset))


# Validate dataset

for i, record in enumerate(dataset):

    tokens = record["tokens"]
    gold_tags = record["tags"]

    if len(tokens) != len(gold_tags):
        raise ValueError(
            f"Verse {i+1}: Token count and gold tag count mismatch."
        )

    invalid_gold = [
        tag for tag in gold_tags
        if tag not in LABELS
    ]

    if invalid_gold:
        raise ValueError(
            f"Verse {i+1}: Invalid gold labels: {invalid_gold}"
        )


# ============================================================
# 3. LOAD LLAMA MODEL
# ============================================================

print("Loading Llama model...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=(
        torch.float16 if torch.cuda.is_available()
        else torch.float32
    ),
    device_map="auto"
)

model.eval()

print("Llama model loaded successfully.")

if hasattr(model, "hf_device_map"):
    print("Device map:", model.hf_device_map)

print(
    "First parameter device:",
    next(model.parameters()).device
)


# ============================================================
# 4. CREATE PROMPT
# ============================================================

def create_prompt(tokens):

    prompt = f"""
You are an expert Sanskrit Named Entity Recognition classifier.

Classify every input token into exactly one of these four categories:

DRAVYA:
Medicinal substances, plants, herbs, drugs, ingredients,
and other material substances.

DOSHA:
Ayurvedic doshas such as Vata, Pitta and Kapha.

VYADHI:
Diseases, disorders and pathological conditions.

O:
Tokens that do not belong to any of the above categories.

STRICT INSTRUCTIONS:

1. Classify every input token.
2. Assign exactly one label to each token.
3. Preserve the original token order.
4. Do not add, remove, split or combine tokens.
5. Use only the four permitted labels.
6. Do not provide explanations or reasoning.
7. Do not include markdown code fences.
8. Return only a JSON object with the key "tags".

INPUT TOKENS:

{json.dumps(tokens, ensure_ascii=False)}

The number of tags must be exactly {len(tokens)}.

Expected JSON structure:

{{"tags": ["O", "DRAVYA", "O"]}}
"""

    return prompt


# ============================================================
# 5. EXTRACT JSON
# ============================================================

def extract_json(response):

    decoder = json.JSONDecoder()

    for position, character in enumerate(response):

        if character != "{":
            continue

        try:

            parsed, _ = decoder.raw_decode(
                response[position:]
            )

            if (
                isinstance(parsed, dict)
                and "tags" in parsed
            ):
                return parsed

        except json.JSONDecodeError:
            continue

    return None


# ============================================================
# 6. PREDICT USING LLAMA
# ============================================================

def predict_llama(tokens, prompt=None):

    if prompt is None:
        prompt = create_prompt(tokens)

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    # Prepare model inputs as BatchEncoding
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    )

    input_device = model.get_input_embeddings().weight.device

    inputs = {
        key: value.to(input_device)
        for key, value in inputs.items()
    }

    # Generate response
    start_time = time.time()

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=max(256, len(tokens) * 12),
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    inference_time = time.time() - start_time

    # Extract only newly generated tokens
    input_length = inputs["input_ids"].shape[-1]

    generated_tokens = outputs[0][input_length:]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    # Parse JSON
    parsed = extract_json(response)

    if parsed is None:

        return (
            None,
            response,
            inference_time,
            "JSON extraction failed"
        )

    predicted_tags = parsed["tags"]

    if not isinstance(predicted_tags, list):

        return (
            None,
            response,
            inference_time,
            "Tags are not a list"
        )

    # Validate tag count
    if len(predicted_tags) != len(tokens):

        return (
            None,
            response,
            inference_time,
            (
                f"Tag count mismatch: "
                f"expected {len(tokens)}, "
                f"received {len(predicted_tags)}"
            )
        )

    # Validate labels
    invalid_labels = [
        tag for tag in predicted_tags
        if tag not in LABELS
    ]

    if invalid_labels:

        return (
            None,
            response,
            inference_time,
            f"Invalid labels: {invalid_labels}"
        )

    return (
        predicted_tags,
        response,
        inference_time,
        None
    )


# ============================================================
# 7. RETRY INVALID PREDICTIONS
# ============================================================

def predict_with_retry(tokens):

    total_time = 0

    last_response = None
    last_error = None

    for attempt in range(MAX_RETRIES + 1):

        if attempt == 0:

            prompt = create_prompt(tokens)

        else:

            prompt = f"""
Your previous response did not follow the required format.

Classify these Sanskrit tokens into:
DRAVYA, DOSHA, VYADHI or O.

Input tokens:

{json.dumps(tokens, ensure_ascii=False)}

Return ONLY a JSON object with the key "tags".

Requirements:
- Exactly {len(tokens)} labels.
- Preserve token order.
- Use only the four permitted labels.
- No explanation.
- No markdown.

Expected structure:
{{"tags": ["O", "DRAVYA", "O"]}}
"""

            print(
                f"Retrying invalid prediction. "
                f"Attempt {attempt + 1}"
            )

        (
            predicted_tags,
            response,
            inference_time,
            error
        ) = predict_llama(tokens, prompt)

        total_time += inference_time

        last_response = response
        last_error = error

        if predicted_tags is not None:

            return {
                "predicted_tags": predicted_tags,
                "valid": True,
                "inference_time": total_time,
                "raw_response": response,
                "error": None
            }

    return {
        "predicted_tags": None,
        "valid": False,
        "inference_time": total_time,
        "raw_response": last_response,
        "error": last_error
    }


# ============================================================
# 8. EVALUATE MODEL
# ============================================================

def evaluate_model(dataset):

    all_gold = []
    all_predicted = []

    verse_results = []

    valid_count = 0
    invalid_count = 0

    total_inference_time = 0

    for index, record in enumerate(dataset):

        tokens = record["tokens"]

        # Gold tags are used only for evaluation.
        # They are NOT passed to the model.
        gold_tags = record["tags"]

        print(
            f"\nProcessing verse "
            f"{index + 1}/{len(dataset)}"
        )

        prediction = predict_with_retry(tokens)

        total_inference_time += prediction["inference_time"]

        if prediction["valid"]:

            predicted_tags = prediction["predicted_tags"]

            valid_count += 1

            all_gold.extend(gold_tags)

            all_predicted.extend(predicted_tags)

            print("Status: VALID")

        else:

            predicted_tags = None

            invalid_count += 1

            print("Status: INVALID")
            print("Error:", prediction["error"])

            print(
                "Raw response:",
                prediction["raw_response"]
            )

        verse_results.append({

            "verse_id": index + 1,

            "verse": record["verse"],

            "tokens": tokens,

            "gold_tags": gold_tags,

            "predicted_tags": predicted_tags,

            "valid": prediction["valid"],

            "error": prediction["error"],

            "raw_response": prediction["raw_response"],

            "inference_time": prediction["inference_time"]

        })

    # ========================================================
    # 9. CHECK VALID PREDICTIONS
    # ========================================================

    if len(all_gold) == 0:

        # Save diagnostic results even if all predictions fail.

        diagnostic_output = {

            "model": MODEL_NAME,

            "total_verses": len(dataset),

            "valid_verses": valid_count,

            "invalid_verses": invalid_count,

            "coverage": 0,

            "verse_results": verse_results

        }

        with open(
            OUTPUT_PATH,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                diagnostic_output,
                f,
                ensure_ascii=False,
                indent=4
            )

        raise RuntimeError(
            "No valid predictions were obtained. "
            f"Diagnostic results saved to {OUTPUT_PATH}"
        )

    # ========================================================
    # 10. CALCULATE METRICS
    # ========================================================

    coverage = valid_count / len(dataset)

    # Macro metrics across all four labels

    precision_macro, recall_macro, f1_macro, _ = (
        precision_recall_fscore_support(
            all_gold,
            all_predicted,
            labels=LABELS,
            average="macro",
            zero_division=0
        )
    )

    # Micro metrics across all four labels

    precision_micro, recall_micro, f1_micro, _ = (
        precision_recall_fscore_support(
            all_gold,
            all_predicted,
            labels=LABELS,
            average="micro",
            zero_division=0
        )
    )

    # Entity-only metrics

    entity_labels = [
        "DRAVYA",
        "DOSHA",
        "VYADHI"
    ]

    entity_precision, entity_recall, entity_f1, _ = (
        precision_recall_fscore_support(
            all_gold,
            all_predicted,
            labels=entity_labels,
            average="macro",
            zero_division=0
        )
    )

    # Class-wise classification report

    report = classification_report(
        all_gold,
        all_predicted,
        labels=LABELS,
        output_dict=True,
        zero_division=0
    )

    # Confusion matrix

    cm = confusion_matrix(
        all_gold,
        all_predicted,
        labels=LABELS
    ).tolist()

    # ========================================================
    # 11. SUMMARY
    # ========================================================

    summary = {

        "model": MODEL_NAME,

        "total_verses": len(dataset),

        "valid_verses": valid_count,

        "invalid_verses": invalid_count,

        "coverage": coverage,

        "total_inference_time": total_inference_time,

        "average_inference_time": (
            total_inference_time / len(dataset)
        ),

        "evaluated_tokens": len(all_gold),

        "macro_precision": precision_macro,

        "macro_recall": recall_macro,

        "macro_f1": f1_macro,

        "micro_precision": precision_micro,

        "micro_recall": recall_micro,

        "micro_f1": f1_micro,

        "entity_macro_precision": entity_precision,

        "entity_macro_recall": entity_recall,

        "entity_macro_f1": entity_f1

    }

    # ========================================================
    # 12. SAVE RESULTS
    # ========================================================

    output = {

        "summary": summary,

        "classification_report": report,

        "confusion_matrix": {

            "labels": LABELS,

            "matrix": cm

        },

        "verse_results": verse_results

    }

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            output,
            f,
            ensure_ascii=False,
            indent=4
        )

    # ========================================================
    # 13. PRINT RESULTS
    # ========================================================

    print("\n========== LLAMA EVALUATION ==========")

    print("Total verses:", len(dataset))

    print("Valid verses:", valid_count)

    print("Invalid verses:", invalid_count)

    print("Coverage:", round(coverage, 4))

    print("\nMacro Precision:", precision_macro)

    print("Macro Recall:", recall_macro)

    print("Macro F1:", f1_macro)

    print("\nMicro Precision:", precision_micro)

    print("Micro Recall:", recall_micro)

    print("Micro F1:", f1_micro)

    print("\nEntity Macro Precision:", entity_precision)

    print("Entity Macro Recall:", entity_recall)

    print("Entity Macro F1:", entity_f1)

    print("\nTotal inference time:", total_inference_time)

    print("\nClassification Report:")

    print(
        classification_report(
            all_gold,
            all_predicted,
            labels=LABELS,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")

    print(cm)

    print("\nResults saved to:", OUTPUT_PATH)

    return summary, report, cm, verse_results


# ============================================================
# 14. MAIN
# ============================================================

if __name__ == "__main__":

    summary, report, cm, verse_results = evaluate_model(dataset)

