"""Evaluation of the fully connected baseline."""

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from gene_editing_detection.evaluation.plots import plot_evaluation


def print_evaluations(model, test_dataloader, device , step , do_log=True):
    print("EVALUATING MODEL")
    test_acc, test_avg_loss, test_prec, test_rec, test_f1, test_ROC_AUC, test_PR_AUC = evaluate_model(
        model, test_dataloader, device, step)
    print(f"Test Accuracy: {test_acc:.4f}, Test Loss: {test_avg_loss:.4f}")
    print(f"Test Precision: {test_prec:.4f}, Recall: {test_rec:.4f}, F1: {test_f1:.4f}")
    print(f"Test ROC AUC: {test_ROC_AUC:.4f}, PR AUC: {test_PR_AUC:.4f}")


    return test_avg_loss


def evaluate_model(model, test_dataloader, device, step, thresholds_for_confusion_mat=[0.3 , 0.4 , 0.5 , 0.6 , 0.7]):
    model.eval()  # Set the model to evaluation mode

    all_labels = []
    all_probabilities = []

    criterion = nn.BCELoss()

    with torch.no_grad():
        losses = []

        for genes, labels, contigs, bacteria_names, _gene_anots in test_dataloader:
            genes = genes.to(device)
            labels = labels.to(device)

            output = model(genes)
            loss = criterion(output.flatten(), labels)
            losses.append(loss.item())

            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(output.cpu().numpy())

    all_probabilities = np.array(all_probabilities)

    # Best threshold
    all_predictions = (all_probabilities >= 0.5).astype(int)

    # Acccuracy
    accuracy = accuracy_score(all_labels, all_predictions)

    # AVg loss
    average_loss = np.mean(np.array(losses))

    # Precision + recall
    precision = precision_score(all_labels, all_predictions)
    recall = recall_score(all_labels, all_predictions)

    # F1
    f1 = f1_score(all_labels, all_predictions)

    #Plotting evaluation metrics
    roc_auc , pr_auc = plot_evaluation(np.array(all_labels), all_probabilities, thresholds_for_confusion_mat, step)

    return accuracy, average_loss, precision, recall, f1 , roc_auc , pr_auc
