"""Sequence-level analysis utilities."""

import numpy as np
import pandas as pd
import torch


def gene_list_to_dataframe(data):
	# Split each string in the sublists by comma and strip whitespace
	processed_data = [
		[item.strip() for item in sublist[0].split(',')]
		for sublist in data
	]

	# Create the DataFrame
	df = pd.DataFrame(
		processed_data,
		columns=['gene_1', 'gene_2', 'gene_3', 'gene_4', 'gene_5']
	)

	return df


def get_probs_for_gene_seqs(model, criterion, test_dataloader, device, threshold=0.9):
	model.eval()  # Set the model to evaluation mode

	all_probabilities = []
	all_contigs = []
	all_genes = []

	with torch.no_grad():
		losses = []

		for genes, labels, contigs, bacteria_names , gene_anots in test_dataloader:
			all_genes.extend(gene_anots)
			genes = genes.to(device)
			labels = labels.to(device)

			output = model(genes)
			loss = criterion(output.flatten(), labels)
			losses.append(loss.item())

			all_probabilities.extend(output.cpu().numpy())
			all_contigs.extend(contigs)

	all_probabilities = np.array(all_probabilities)

	if all_probabilities.ndim == 2:
		all_probabilities = all_probabilities.flatten()

	all_contigs = np.array(all_contigs)
	all_genes = np.array(all_genes)

	df = gene_list_to_dataframe(all_genes)
	df["prob"] = all_probabilities

	high_prob_gene_sequences = df[df['prob'] > threshold]

	print(f"\nHigh probability gene sequences with score over {threshold}: \n")
	print(high_prob_gene_sequences)
	return high_prob_gene_sequences


def check_sequence(words, genes):
	return all(word == gene for word, gene in zip(words, genes))


def get_gene_seq_info(gene_seqs_df , gene_features_with_locations_as_words_df):
	gene_columns = ['gene_1', 'gene_2', 'gene_3', 'gene_4', 'gene_5']
	word_series = gene_features_with_locations_as_words_df['word']
	results = []

	# Iterate through each row in gene_seqs_df
	for idx, row in gene_seqs_df.iterrows():
		genes = row[gene_columns].tolist()

		# Use rolling window to check for consecutive matches

		for i in range(len(word_series) - 4):
			if check_sequence(word_series.iloc[i:i + 5], genes):
				results.append({
					'gene_seq_index': idx,
					'start': gene_features_with_locations_as_words_df.loc[i , 'start'],
					'end': gene_features_with_locations_as_words_df.loc[i+4, 'end'],
					'prob': row["prob"],
					'feature_1': gene_features_with_locations_as_words_df.loc[i , 'feature'],
					'feature_2': gene_features_with_locations_as_words_df.loc[i+1 , 'feature'],
					'feature_3': gene_features_with_locations_as_words_df.loc[i + 2 , 'feature'],
					'feature_4': gene_features_with_locations_as_words_df.loc[i + 3 , 'feature'],
					'feature_5': gene_features_with_locations_as_words_df.loc[i + 4 , 'feature'],
					'word_1': gene_features_with_locations_as_words_df.loc[i, 'word'],
					'word_2': gene_features_with_locations_as_words_df.loc[i + 1, 'word'],
					'word_3': gene_features_with_locations_as_words_df.loc[i + 2, 'word'],
					'word_4': gene_features_with_locations_as_words_df.loc[i + 3, 'word'],
					'word_5': gene_features_with_locations_as_words_df.loc[i + 4, 'word'],
				})
				break  # Move to the next row in gene_seqs_df

	# Convert results to a DataFrame
	results_df = pd.DataFrame(results)

	return results_df
