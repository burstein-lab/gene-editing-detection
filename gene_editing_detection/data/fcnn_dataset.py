"""Data loading for the fully connected baseline."""

import pandas as pd
from torch.utils.data import DataLoader, RandomSampler

from gene_editing_detection.data.dataset import (
    GenomicSentenceDataset,
    custom_collate_fn,
    get_embeddings_for_all_words,
)


TRAIN_FP = None


TEST_FP = None


def load_data(simulation_data_filepath , train_contigs_fp = TRAIN_FP, test_contigs_fp = TEST_FP,
              batch_size=32, num_workers=4):
    if train_contigs_fp is None:
        train_contigs_fp = TRAIN_FP

    if test_contigs_fp is None:
        test_contigs_fp = TEST_FP

    if not train_contigs_fp or not test_contigs_fp:
        raise ValueError(
            "Both training and test contig list paths must be provided."
        )

    # Get genomic sentences
    toy_data = pd.read_csv(simulation_data_filepath, sep='\t',
                           index_col=0)
    # Turn each word to an embedding
    toy_data = get_embeddings_for_all_words(toy_data)

    # Get names of contigs for the train set and names of contigs for the test set
    with open(train_contigs_fp) as f:
        train_contigs = f.read().split('\n')
    with open(test_contigs_fp) as f:
        test_contigs = f.read().split('\n')

    # Split the data to train and test
    train_data = toy_data[toy_data['contig'].isin(train_contigs)]
    test_data = toy_data[toy_data['contig'].isin(test_contigs)]

    train_dataset = GenomicSentenceDataset(train_data)
    test_dataset = GenomicSentenceDataset(test_data)

    train_dataloader = DataLoader(train_dataset, num_workers=num_workers, batch_size=batch_size,
                                  collate_fn=custom_collate_fn, sampler=RandomSampler(train_dataset))
    test_dataloader = DataLoader(test_dataset, num_workers=num_workers, batch_size=batch_size,
                                 collate_fn=custom_collate_fn)

    return train_dataloader, test_dataloader


def print_status(msg, do_print):
    if do_print:
        print(msg)


def load_data_for_seperate_train_and_test_files(train_data_filepath , test_data_filepath,  batch_size=32, num_workers=4 , do_print=True, shuffle_train_data = True):
    train_data = pd.read_csv(train_data_filepath , sep='\t' , index_col=0)
    test_data = pd.read_csv(test_data_filepath , sep='\t' , index_col=0)

    if shuffle_train_data:
        print_status(" \n Shuffling train dataframe:" , do_print)
        train_data = train_data.sample(frac=1).reset_index(drop=True)
        print_status(" \n Done shuffling data." , do_print)

    print_status(" \nFinished loading dataframe. Create GenomicSentenceDataset: \n" , do_print)

    train_dataset = GenomicSentenceDataset(train_data)
    test_dataset = GenomicSentenceDataset(test_data)

    print_status("Finished creating GenomicSentenceDataset, Create Dataloader: \n" , do_print)

    train_dataloader = DataLoader(train_dataset, num_workers=num_workers, batch_size=batch_size,
                                  collate_fn=custom_collate_fn, sampler=RandomSampler(train_dataset))
    test_dataloader = DataLoader(test_dataset, num_workers=num_workers, batch_size=batch_size,
                                 collate_fn=custom_collate_fn)
    return train_dataloader, test_dataloader


def load_data_for_test_only(test_data_filepath,  batch_size=32, num_workers=4 , do_print=True):
    test_data = pd.read_csv(test_data_filepath, sep='\t', index_col=0)

    print_status(" \nFinished reading CSV. Create GenomicSentenceDataset: \n" , do_print)

    test_dataset = GenomicSentenceDataset(test_data)

    print_status("Finished creating GenomicSentenceDataset, Create Dataloader: \n" , do_print)

    test_dataloader = DataLoader(test_dataset, num_workers=num_workers, batch_size=batch_size,
                                 collate_fn=custom_collate_fn)

    return test_dataloader
