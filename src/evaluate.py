import ast

import pandas as pd
import numpy as np
import torch
from torchmetrics.classification import MulticlassCalibrationError
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

from src.classify_requirements_logits import LABELS, SHORT_LABELS, label_mapping

INPUT_FILE = "outputs/finetuned/lora_validation_classification_logits_results.csv"
OUTPUT_FILE = "outputs/finetuned/qwen_lora_validation_logits_accuracy_f1_metrics.csv"

df_data = pd.read_csv(INPUT_FILE)




predicted_labels = df_data['PredictedLabel']
true_labels = df_data['TrueLabel']
confidence_scores = df_data['Confidence']
all_entropies = df_data['Entropy']
raw_probs = df_data['AllProbabilities'].apply(ast.literal_eval)



accuracy = accuracy_score(true_labels, predicted_labels)
macro_f1 = f1_score(true_labels, predicted_labels, average='macro')

df_data['Correct'] = (predicted_labels == true_labels)
mean_msp_overall = confidence_scores.mean()
mean_msp_correct = confidence_scores[df_data['Correct']].mean()
mean_msp_incorrect = confidence_scores[~df_data['Correct']].mean()
mean_entropy_overall = all_entropies.mean()


mapped_labels = [label_mapping[lbl] for lbl in LABELS]
label_to_idx = {short_lbl: idx for idx, short_lbl in enumerate(mapped_labels)}

probabilities_list = []
for p in raw_probs:
    if isinstance(p, dict):
        probabilities_list.append([p.get(short_lbl, 0.0) for short_lbl in SHORT_LABELS])
    else:
        probabilities_list.append(p)

all_probabilities_tensor = torch.tensor(probabilities_list, dtype=torch.float32)
true_labels_encoded = [label_to_idx[lbl] for lbl in true_labels]

calibration_error = MulticlassCalibrationError(
    num_classes=len(LABELS),
    n_bins=10,
    norm="l1",
)

calibration_error_value = calibration_error(
    all_probabilities_tensor,
    torch.tensor(true_labels_encoded, dtype=torch.long)

).item()



print("===============================================================")
print("        LOGIT CLASSIFICATION EVALUTION RESULTS       ")
print("===============================================================")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1 Score: {macro_f1:.4f}")
print(f"Mean MSP (Overall): {mean_msp_overall:.4f}")
print(f"Mean MSP (When Correct): {mean_msp_correct:.4f}")
print(f"Mean MSP (When Incorrect): {mean_msp_incorrect:.4f}")
print(f"Mean Entropy (Overall): {mean_entropy_overall:.4f}")
print(f"Calibration Error: {calibration_error_value:.4f}")



print ("--- Classification Report F1 per Class ---")
print(classification_report(true_labels, predicted_labels, zero_division=0))

print ("--- Confusion Matrix ---")
print(confusion_matrix(true_labels, predicted_labels))

df_metrics = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Macro F1 Score",
        "Mean MSP (Overall)",
        "Mean MSP (When Correct)",
        "Mean MSP (When Incorrect)",
        "Mean Entropy (Overall)",
        "Calibration Error"
    ],
    "Value": [
        accuracy,
        macro_f1,
        mean_msp_overall,
        mean_msp_correct,
        mean_msp_incorrect,
        mean_entropy_overall,
        calibration_error_value
    ]
    

})
df_metrics.to_csv(OUTPUT_FILE, index=False)
print(f"Summary of metrics saved to {OUTPUT_FILE}.")


report_dict = classification_report(true_labels, predicted_labels, zero_division=0, output_dict=True)
df_per_class = pd.DataFrame(report_dict).transpose()
per_class_output_file = "outputs/finetuned/qwen_lora_validation_logits_per_class_metrics.csv"
df_per_class.to_csv(per_class_output_file)
print(f"Per-class metrics saved to {per_class_output_file}.")


cm = confusion_matrix(true_labels, predicted_labels)
unique_labels = sorted(list(set(true_labels)))
df_cm = pd.DataFrame(cm, index=unique_labels, columns=unique_labels)
cm_output_file = "outputs/finetuned/qwen_lora_validation_logits_confusion_matrix.csv"
df_cm.to_csv(cm_output_file)
print(f"Confusion matrix saved to {cm_output_file}.")













