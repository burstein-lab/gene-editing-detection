"""Fully connected neural network architecture."""

import torch.nn as nn


class GenomicFCNN(nn.Module):
    def __init__(self, input_size, hidden_size=1024, num_hidden_layers=5, output_size=1):
        super(GenomicFCNN, self).__init__()
        layers = [nn.Linear(input_size, hidden_size), nn.ReLU()]
        for i in range(num_hidden_layers):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden_size, output_size))

        self.layers = nn.Sequential(*layers)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        We assume that the input is of shape (batch_size, seq_length, embeddings_size)
        In FCNN, we flatten the sequence to a single vector that looks like:
        concat(first_vector_embeddings, second_vector_embeddings, ...)
        """
        x = x.reshape(x.shape[0], -1)
        x = self.layers(x)
        x = self.sigmoid(x)
        return x


def init_fcnn(input_size, hidden_size, num_hidden_layers, output_size):
    return GenomicFCNN(input_size, hidden_size, num_hidden_layers, output_size)
