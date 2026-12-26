"""Shared training utilities."""

import torch


class EarlyStopper:
    def __init__(self, patience=2, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = float('inf')

    def early_stop(self, validation_loss):
        if validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
        elif validation_loss >= (self.min_validation_loss + self.min_delta):
            print(f"{self.counter} epochs getting worse, will early stop in {self.patience - self.counter} epochs.")
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


def return_gpu_device():
    if torch.cuda.is_available()== False:
        print("ERROR! NO GPU CONNECTED")
        return "cpu"
    else:
        print("Found GPU")
        return torch.device("cuda:0")
