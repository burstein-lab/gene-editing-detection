"""Transformer training and training/evaluation orchestration."""

import torch
from torch import nn

from src.models.transformer import (
    ClassificationTransformerGene2VecEmbeddings,
)
from src.training.utils import EarlyStopper, return_gpu_device
from src.data.transformer_dataset import load_transformer_data
from src.evaluation.transformer_metrics import log_evaluations


def train_transformer(device, n_encoder_layers, num_ma_heads , num_epochs, train_dataloader, num_iters_per_epoch,
                                          test_dataloader , output_filepath , learning_rate, pretrained_filepath =None,
                                          num_of_layers_to_freeze=2, initial_model=None):

        if initial_model is not None or pretrained_filepath is not None:
                model = initial_model if initial_model is not None else torch.load(pretrained_filepath)


                if num_of_layers_to_freeze > 0:
                        print(f"Freezing parameters for the first {num_of_layers_to_freeze} transformer encoder layer(s):")
                        for i in range(num_of_layers_to_freeze):
                                print(f"Freezing params for layer {i}")
                                for param in model.transformer_encoder.layers[i].parameters():
                                        param.requires_grad = False

        else:
                model = ClassificationTransformerGene2VecEmbeddings(nhead = num_ma_heads, nlayers=n_encoder_layers)

        model.to(device)
        criterion = nn.BCELoss()
        model_optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        print(f"{num_iters_per_epoch} iterations per epoch, {num_iters_per_epoch * num_epochs} iterations for cosine decay")
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(model_optimizer, T_max=num_epochs * num_iters_per_epoch, eta_min=5*1e-7)

        log_interval = 10000
        test_interval = 100000
        save_interval = 100000
        step = 0
        model.train()

        # Early Stopper
        early_stopper = EarlyStopper(patience=1, min_delta=0.05)

        for epoch in range(num_epochs):
                test_loss = None

                iter = 0

                for genes, labels, contigs, bacteria_names , gene_anots in train_dataloader:
                        genes = genes.to(device)
                        labels = labels.to(device)

                        output = model(genes)
                        loss = criterion(output.flatten(), labels)

                        model_optimizer.zero_grad()
                        loss.backward()
                        model_optimizer.step()
                        scheduler.step()

                        if iter % log_interval == 0:
                                print(f"Epoch: {epoch}, Iter: {iter}, Training loss: {loss.item():.4f}")

                        if step % test_interval == 0 and step != 0:
                                # Evaluate Model
                                test_loss = log_evaluations(model, criterion, test_dataloader, device, step, get_last_learning_rate(model_optimizer, scheduler))
                                print(f"Average Test Loss = {test_loss}")

                        if step % save_interval == 0  and step != 0:
                                torch.save(model, output_filepath)
                                print(f"Saved model at {output_filepath}, Epoch: {epoch}, Iter: {iter}")

                        iter += 1
                        step += 1

                # Short epochs may not reach the periodic evaluation interval.
                had_periodic_evaluation = test_loss is not None

                if not had_periodic_evaluation:
                        test_loss = log_evaluations(model, criterion, test_dataloader, device, step, get_last_learning_rate(model_optimizer, scheduler))

                if early_stopper.early_stop(test_loss):
                        print(f"Early stopping at {epoch} epochs")
                        break

                # Evaluate model if not already evaluated at the end of the epoch.
                if had_periodic_evaluation:
                        log_evaluations(model, criterion, test_dataloader, device, step, get_last_learning_rate(model_optimizer, scheduler))

        torch.save(model , output_filepath)
        return model


def get_last_learning_rate(optimizer, scheduler):
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                return optimizer.param_groups[0]["lr"]
        return scheduler.get_last_lr()[0]


def transformer_pipeline(train_data_filepath , test_data_filepath , model_filepath, num_encoder_layers , num_ma_heads ,
                                                 epochs , lr, just_test=False, pretrained_filepath=None, num_layers_to_freeze=0):

        device = return_gpu_device()

        print("LOADING DATA")
        if just_test:
                print("JUST TEST")
                test_dataloader = load_transformer_data(train_data_filepath, test_data_filepath, just_test=just_test)
                print("FINISHED LOADING DATA, TESTING MODEL")

                print("LOADING MODEL FROM FILE")
                model = torch.load(model_filepath).to(device)
                criterion = nn.BCELoss()
                log_evaluations(model, criterion, test_dataloader, device, step=1, lr=None)

        else:
                train_dataloader, test_dataloader , num_iters = load_transformer_data(train_data_filepath, test_data_filepath)
                print("FINISHED LOADING DATA, TRAINING MODEL")
                train_transformer(device=device, n_encoder_layers=num_encoder_layers, num_ma_heads=num_ma_heads,
                                                  num_epochs=epochs, train_dataloader=train_dataloader, num_iters_per_epoch=num_iters,
                                                  test_dataloader=test_dataloader, output_filepath=model_filepath, learning_rate=lr,
                                                  pretrained_filepath=pretrained_filepath, num_of_layers_to_freeze=num_layers_to_freeze)
