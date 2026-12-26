"""Shared evaluation plotting functions."""

import os

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)


def plot_evaluation(y_true, y_prob, thresholds, step, output_dir="plots"):
    os.makedirs(output_dir, exist_ok=True)

    # Calculate ROC curve and AUC
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    # Calculate Precision-Recall curve and AUC
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall, precision)

    # Plot Precision-Recall curve
    plot_curve(recall, precision, 'blue', f'PR curve (area = {pr_auc:.2f})', 'Recall', 'Precision',
               'Precision-Recall Curve', os.path.join(output_dir, 'precision_recall_curve.svg'), step)

    # Plot ROC curve
    plot_curve(fpr, tpr, 'red', f'ROC curve (area = {roc_auc:.2f})', 'False Positive Rate', 'True Positive Rate',
               'ROC Curve', os.path.join(output_dir, 'roc_curve.svg'), step)

    # Plot and log histogram of y_prob
    plot_histogram(y_prob, os.path.join(output_dir, 'probability_histogram'), step)

    # Calculate and plot Confusion Matrix
    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        plot_confusion_matrix(cm, threshold, output_dir, step)


    print("Plots saved in the directory:", output_dir)
    return roc_auc , pr_auc


def plot_curve(x, y, color, label, xlabel, ylabel, title, file_path, step):
    plt.figure(figsize=(8, 6))
    plt.plot(x, y, color=color, lw=2, label=label)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(loc='lower left')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.savefig(file_path, format='svg', dpi=2400)
    plt.close()


def plot_confusion_matrix(cm, threshold, output_dir, step):
    plt.figure(figsize=(4, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.title(f"Confusion Matrix for threshold {threshold}")
    plt.xticks([0.5, 1.5], ["Negative" , "Positive"])
    plt.yticks([0.5, 1.5], ["Negative" , "Positive"])

    cm_path = os.path.join(output_dir, f'confusion_matrix_{threshold}.svg')
    plt.savefig(cm_path, format='svg', dpi=2400)

    png_path = os.path.join(output_dir, f'confusion_matrix_{threshold}.png')
    plt.savefig(png_path, format='png')

    plt.close()


def plot_histogram(probas, output_file_path_without_file_type, step):
    plt.figure(figsize=(8, 6))
    plt.hist(probas, bins=50)
    plt.xlabel("Probabilities")
    plt.ylabel("Frequencies")
    plt.title("Predicated Probabilities Histogram")

    output_file_path_svg =output_file_path_without_file_type + ".svg"
    output_file_path_png = output_file_path_without_file_type + ".png"

    plt.savefig(output_file_path_svg, format='svg', dpi=2400)

    plt.savefig(output_file_path_png, format='png')
    plt.close()
