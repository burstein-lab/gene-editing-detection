"""Transformer classifier architecture and positional encoding."""

import math

import torch
from torch import nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer


sen_len = 5


class ClassificationTransformerGene2VecEmbeddings(nn.Module): #Using https://pytorch.org/tutorials/beginner/transformer_tutorial.html
	def __init__(self, nhead=2, d_hid=302, nlayers=1, d_embeddings=302, dropout=0.1, do_positional_embeddings=False):
		super().__init__()
		self.d_embeddings = d_embeddings
		self.do_positional_embeddings = do_positional_embeddings

		if do_positional_embeddings:
			self.pos_encoder = PositionalEncoding(d_embeddings, dropout)

		encoder_layers = TransformerEncoderLayer(d_model = d_embeddings,
												 nhead = nhead,
												 dim_feedforward = d_hid,
												 dropout = dropout,
												 batch_first =True)

		self.transformer_encoder = TransformerEncoder(encoder_layers, nlayers)

		half_d_embeddings = int(0.5 * d_embeddings)

		# Concat Transformer output
		concated_sen_length = sen_len*d_embeddings

		self.classifier_layers = nn.Sequential(
			nn.Linear(in_features= concated_sen_length, out_features=d_embeddings),
			nn.ReLU(),
			nn.Linear(in_features=d_embeddings, out_features=half_d_embeddings),
			nn.ReLU(),
			nn.Linear(in_features=half_d_embeddings, out_features=1)
		)

		self.sigmoid = nn.Sigmoid()

	def forward(self , src):
		# Input is Danielle's embeddings
		embedded = src

		if self.do_positional_embeddings:
			embedded = self.pos_encoder(embedded)

		# Pass through transformer
		transformer_output = self.transformer_encoder(embedded)

		# Concat the transformer output for each sample
		batch_size, block_size, embedding_size = src.shape
		concatenated_transformer_output = transformer_output.view(batch_size, -1)

		# Pass through classification head
		classifier_layers_output = self.classifier_layers(concatenated_transformer_output)
		final_output = self.sigmoid(classifier_layers_output)

		return final_output


class PositionalEncoding(nn.Module):
	def __init__(self, d_model, dropout=0.1, max_len=20):
		super().__init__()
		self.dropout = nn.Dropout(p=dropout)
		position = torch.arange(max_len).unsqueeze(1)
		div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
		pe = torch.zeros(1, max_len, d_model)
		pe[:, 0::2] = torch.sin(position * div_term)
		pe[:, 1::2] = torch.cos(position * div_term)
		self.register_buffer('pe', pe)

	def forward(self, x):
		x = x + self.pe[:, :x.size(1)] # x: Tensor, shape ``[batch_size, seq_len, embedding_dim]
		return self.dropout(x)
