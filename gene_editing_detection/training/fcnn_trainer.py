"""Training loop for the fully connected baseline."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

from gene_editing_detection.models.fcnn import init_fcnn
from gene_editing_detection.training.utils import EarlyStopper
from gene_editing_detection.evaluation.fcnn_metrics import print_evaluations


def initialize_and_train_network(train_dataloader, test_dataloader, num_epochs, learning_rate , device, sentence_size, model_filepath):
    log_interval = 2000
    test_interval = 20000
    save_interval = 100000

    model = init_fcnn(input_size=sentence_size * 301, hidden_size=1024, num_hidden_layers=5, output_size=1)

    # Move to GPU
    model = model.to(device)

    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = ReduceLROnPlateau(optimizer)

    # Early Stopper
    early_stopper = EarlyStopper(patience=2, min_delta=0.1)
    step = 0

    for curr_epoch in range(num_epochs):
        test_loss = None
        iter = 0
        model.train()

        for genes, labels, contigs, bacteria_names, _gene_anots in train_dataloader:
            genes = genes.to(device)
            labels = labels.to(device)

            output = model(genes)
            loss = criterion(output.flatten(), labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if iter % log_interval == 0:
                print(f"Epoch: {curr_epoch}, Iter: {iter}, Training loss: {loss.item():.4f}")

            if step % test_interval == 0 and step != 0:
                # Evaluate Model
                test_loss = print_evaluations(model, test_dataloader, device, step)

                # Adjust learning rate
                scheduler.step(test_loss)

            if step % save_interval == 0 and step != 0:
                torch.save(model, model_filepath)
                print(f"Saved model at {model_filepath}, Epoch: {curr_epoch}, Iter: {iter}")

            iter += 1
            step += 1

        # Evaluate if no periodic evaluation occurred this epoch.
        if test_loss is None:
            test_loss = print_evaluations(model, test_dataloader, device, step)
            scheduler.step(test_loss)

        # Early stop if necessary
        if early_stopper.early_stop(test_loss):
            print(f"Early stopping at {curr_epoch} epochs")
            break

    # Evaluate model
    print("EVALUATING FINAL MODEL")
    print_evaluations(model, test_dataloader, device , step , do_log=True)

    return model
