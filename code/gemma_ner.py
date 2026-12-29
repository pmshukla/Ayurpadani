import json
import re
import time
import torch
import numpy as np

from sklearn.metrics import (
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

LABELS = ["DRAVYA", "DOSHA", "VYADHI", "O"]
ENTITY_LABELS = ["DRAVYA", "DOSHA", "VYADHI"]


# --------------------------------------------------
# 1. Read gold-standard dataset
# --------------------------------------------------

JSON_PATH = "Final_Data.json"

with open(JSON_PATH, "r", encoding="utf-8") as f:
    dataset = json.load(f)

print("Total verses:", len(dataset))


# --------------------------------------------------
# 2. Construct zero-shot prompt
# --------------------------------------------------

def create_prompt(tokens):

    token_string = json.dumps(
        tokens,
        ensure_ascii=False
    )

    return f"""
You are an expert Sanskrit NLP researcher
specializing in Ayurveda.

Perform token-level Named Entity Recognition.

Entity labels:

DRAVYA: Medicinal substances, herbs, plants
and formulations.

DOSHA: Vata, Pitta, Kapha and their variations.

VYADHI: Diseases and medical conditions.

O: All other words.

Instructions:
1. Classify every token independently in the given order.
2. Do not add, remove, split or merge tokens.
3. Preserve the original token sequence.
4. Identify only explicitly mentioned entities.
5. Do not infer or invent entities.
6. Assign O to tokens that are not named entities.
7. Return exactly one label for each input token.
8. Return valid JSON only.

Input tokens:
{token_string}

Expected output format:

{{
    "tags": [
        "DRAVYA",
        "O",
        "DRAVYA"
    ]
}}

The number of predicted tags MUST be exactly
the number of input tokens.
"""


# --------------------------------------------------
# 3. Extract predictions from the model
# --------------------------------------------------

def predict_tags(model, tokenizer, tokens):
    print("Predicting....")
    prompt = create_prompt(tokens)

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )

    # Handle device_map="auto"
    input_device = model.get_input_embeddings().weight.device

    if input_device.type == "meta":
        raise RuntimeError(
            "Input embedding is on meta device. "
            "Check model loading and device map."
        )

    inputs = {
        key: value.to(input_device)
        for key, value in inputs.items()
    }

    start = time.perf_counter()

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=max(128, len(tokens) * 8),
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    inference_time = time.perf_counter() - start

    generated_tokens = outputs[0][
        inputs["input_ids"].shape[-1]:
    ]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    # Remove optional Markdown code fences
    response = re.sub(
        r"```(?:json)?",
        "",
        response
    ).strip()

    response = response.replace("```", "").strip()

    # Parse JSON
    match = re.search(
        r"\{.*\}",
        response,
        re.DOTALL
    )

    if not match:
        return None, response, inference_time

    try:
        result = json.loads(match.group())

        predicted_tags = result["tags"]

        # Validate number of predictions
        if len(predicted_tags) != len(tokens):
            raise ValueError(
                f"Expected {len(tokens)} tags, "
                f"received {len(predicted_tags)}"
            )

        # Validate label vocabulary
        invalid_labels = [
            label for label in predicted_tags
            if label not in LABELS
        ]

        if invalid_labels:
            raise ValueError(
                f"Invalid labels: {invalid_labels}"
            )

        return predicted_tags, response, inference_time

    except (json.JSONDecodeError, KeyError, ValueError) as e:

        return None, str(e) + "\n" + response, inference_time


# --------------------------------------------------
# 4. Evaluate one model
# --------------------------------------------------

def evaluate_model(model, tokenizer, dataset, model_name):

    y_true = []
    y_pred = []

    verse_results = []

    total_time = 0
    valid_verses = 0
    invalid_verses = 0

    for index, record in enumerate(dataset):

        tokens = record["tokens"]
        gold_tags = record["tags"]

        if len(tokens) != len(gold_tags):
            raise ValueError(
                f"Gold token/tag mismatch in verse {index + 1}"
            )

        predicted_tags, raw_response, inference_time = (
            predict_tags(model, tokenizer, tokens)
        )

        total_time += inference_time

        if predicted_tags is None:
            invalid_verses += 1

            verse_results.append({
                "verse_id": index + 1,
                "verse": record["verse"],
                "tokens": tokens,
                "gold_tags": gold_tags,
                "predicted_tags": None,
                "valid": False,
                "raw_response": raw_response,
                "inference_time": inference_time
            })

            print(
                f"{model_name}: Verse {index + 1} "
                f"INVALID PREDICTION"
            )

            continue

        valid_verses += 1

        y_true.extend(gold_tags)
        y_pred.extend(predicted_tags)

        verse_results.append({
            "verse_id": index + 1,
            "verse": record["verse"],
            "tokens": tokens,
            "gold_tags": gold_tags,
            "predicted_tags": predicted_tags,
            "valid": True,
            "inference_time": round(inference_time, 3)
        })

        print(
            f"{model_name}: Verse {index + 1}/{len(dataset)} "
            f"completed"
        )

    # Metrics on valid predictions only
    if not y_true:
        raise RuntimeError(
            f"{model_name}: No valid predictions."
        )

    # All four labels
    p_macro, r_macro, f_macro, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=LABELS,
            average="macro",
            zero_division=0
        )
    )

    p_micro, r_micro, f_micro, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=LABELS,
            average="micro",
            zero_division=0
        )
    )

    # Entity-only metrics, excluding O
    p_entity, r_entity, f_entity, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=ENTITY_LABELS,
            average="macro",
            zero_division=0
        )
    )

    class_report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        target_names=LABELS,
        zero_division=0,
        output_dict=True
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    summary = {
        "model": model_name,
        "total_verses": len(dataset),
        "valid_verses": valid_verses,
        "invalid_verses": invalid_verses,
        "coverage": valid_verses / len(dataset),
        "macro_precision_all_labels": p_macro,
        "macro_recall_all_labels": r_macro,
        "macro_f1_all_labels": f_macro,
        "micro_precision_all_labels": p_micro,
        "micro_recall_all_labels": r_micro,
        "micro_f1_all_labels": f_micro,
        "entity_macro_precision": p_entity,
        "entity_macro_recall": r_entity,
        "entity_macro_f1": f_entity,
        "total_inference_time": total_time,
        "average_inference_time": total_time / len(dataset)
    }

    return summary, class_report, cm, verse_results


# --------------------------------------------------
# 5. Save evaluation results
# --------------------------------------------------

def save_results(
    model_name,
    summary,
    class_report,
    cm,
    verse_results
):

    safe_name = model_name.replace("/", "_")

    output = {
        "summary": summary,
        "class_report": class_report,
        "confusion_matrix": {
            "labels": LABELS,
            "matrix": cm.tolist()
        },
        "verse_predictions": verse_results
    }

    filename = f"{safe_name}_evaluation.json"

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(
            output,
            f,
            ensure_ascii=False,
            indent=4
        )

    print(f"Saved: {filename}")


from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

def load_causal_model(model_id):

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    model.eval()

    return model, tokenizer

MODEL_IDS = {
    # "Qwen": "Qwen/Qwen2.5-3B-Instruct",
    "DeepSeek": (
        "deepseek-ai/"
        "DeepSeek-R1-Distill-Qwen-1.5B"
    ),
    "Llama": "meta-llama/Llama-3.2-3B-Instruct",
    "Gemma": "google/Gemma-4-E4B-it"
}


all_summaries = []

for model_name, model_id in MODEL_IDS.items():

    print("\nLoading:", model_name)

    model, tokenizer = load_causal_model(model_id)
    try:

        summary, report, cm, predictions = evaluate_model(
            model,
            tokenizer,
            dataset,
            model_name
        )

        save_results(
            model_name,
            summary,
            report,
            cm,
            predictions
        )

        all_summaries.append(summary)

        del model
        del tokenizer

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except RuntimeError:
        continue