"""Transformer evaluation metrics."""

import os
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from gene_editing_detection.evaluation.plots import plot_evaluation


EMBEDDING_SIZE = 302


NUM_MA_HEADS = 2


DROP_PROB = 0.1


BLOCK_SIZE = 5


def log_evaluations(model, criterion, test_dataloader, device , step , lr="not_specified"):
	test_acc, test_avg_loss, test_prec, test_rec, test_f1, test_ROC_AUC, test_PR_AUC = evaluate_model(model,
																									  criterion,
																									  test_dataloader,
																									  device, step)

	print(f"Step: {step}, Learning rate: {lr}")
	print(f"Test loss: {test_avg_loss:.4f}, Accuracy: {test_acc:.4f}")
	print(f"Precision: {test_prec:.4f}, Recall: {test_rec:.4f}, F1: {test_f1:.4f}")
	print(f"AUROC: {test_ROC_AUC:.4f}, AUPRC: {test_PR_AUC:.4f}")

	return test_avg_loss


def evaluate_model(model, criterion, test_dataloader, device, step, thresholds_for_confusion_mat=[0.2,0.3, 0.4 ,0.45, 0.5 ,0.55, 0.6]):
	model.eval()  # Set the model to evaluation mode

	all_labels = []
	all_probabilities = []


	with torch.no_grad():
		losses = []

		for genes, labels, contigs, bacteria_names , gene_anots in test_dataloader:
			genes = genes.to(device)
			labels = labels.to(device)

			output = model(genes)
			loss = criterion(output.flatten(), labels)
			losses.append(loss.item())

			all_labels.extend(labels.cpu().numpy())
			all_probabilities.extend(output.cpu().numpy())

	all_probabilities = np.array(all_probabilities)

	# calc prediction using threshold
	all_predictions = (all_probabilities >= 0.5).astype(int)

	# Acccuracy
	accuracy = accuracy_score(all_labels, all_predictions)

	# Avg loss
	average_loss = np.mean(np.array(losses))

	# Precision + recall
	precision = precision_score(all_labels, all_predictions)
	recall = recall_score(all_labels, all_predictions)

	# F1
	f1 = f1_score(all_labels, all_predictions)

	now = datetime.now()
	plot_dir = os.path.join("plots", now.strftime("%d.%m.%Y.%H:%M"))

	#Plotting evaluation metrics
	roc_auc , pr_auc = plot_evaluation(np.array(all_labels), all_probabilities, thresholds_for_confusion_mat, step, plot_dir)

	return accuracy, average_loss, precision, recall, f1 , roc_auc , pr_auc
