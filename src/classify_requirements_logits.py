import pandas as pd
import json
from tqdm import tqdm
try:
    from src.model import RequirementClassifierModel
except ModuleNotFoundError:
    from model import RequirementClassifierModel



INPUT_FILE = "data/processed/val.csv"
OUTPUT_FILE = "outputs/finetuned/lora_validation_classification_logits_results.csv"
ADAPTER_PATH = "checkpoints/qwen2_1.5b_lora_val_run1/adapter"





LABELS = [
    "Functional", 
    "Availability", 
    "Legal", 
    "Look & Feel", 
    "Maintainability", 
    "Operability", 
    "Performance", 
    "Scalability", 
    "Security", 
    "Usability", 
    "Fault Tolerance", 
    "Portability"
]

label_mapping = {
    "Functional": "F",
    "Availability": "A",
    "Legal": "L",
    "Look & Feel": "LF",
    "Maintainability": "MN",
    "Operability": "O",
    "Performance": "PE",
    "Scalability": "SC",
    "Security": "SE",
    "Usability": "US",
    "Fault Tolerance": "FT",
    "Portability": "PO"
}
SHORT_LABELS = list(label_mapping.values())
reverse_label_mapping = {v: k for k, v in label_mapping.items()}

def main():
    classifier = RequirementClassifierModel(adapter_path=ADAPTER_PATH)
    test_df = pd.read_csv(INPUT_FILE)

    print("Running logit-based classification...")

    results = []

    for index, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Classifying requirements"):
        requirement_text = row['RequirementText']
        true_label = row['_class_']

        predicted_code, msp_confidence, entropy, all_probabilities = classifier.classify_logits(requirement_text, SHORT_LABELS)
        predicted_label_text = reverse_label_mapping.get(predicted_code, predicted_code)

        results.append({
            "RequirementText": requirement_text,
            "TrueLabel": true_label,
            "PredictedLabel": predicted_code,
            "PredictedLabelText": predicted_label_text,
            "Confidence": msp_confidence,
            "Entropy": entropy,
            "AllProbabilities": json.dumps(all_probabilities)
        })

    df_results = pd.DataFrame(results)
    df_results.to_csv(OUTPUT_FILE, index=False)

    print(f"Classification completed. Results saved to {OUTPUT_FILE}.")


if __name__ == "__main__":
    main()