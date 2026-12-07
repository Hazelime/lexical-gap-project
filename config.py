"""
List of configurations for experiment runs.

Each experiment run is for one source language at a time. 

run_name: Name of the experiment run (NON-GAP, FULL-VOCAB, ...)
src_language: Source language for experiment (swedish, english)
pct_train: Percent of source words to use in training set
csls_k: Number of neighbors to use for CSLS calculation
num_iters: Number of random seeds to run
c: Regularization strength
full_vocab_flag: Whether to include all dataset words in the target vocabularies or only
    non-gap words (as in the original study) 
"""
run_name = "FULL-VOCAB" # "NON-GAP" or "FULL-VOCAB"
if run_name == "FULL-VOCAB":
    c = 1.0
    full_vocab_flag = True
else: # e.g. NON-GAP
    c = 0.1
    full_vocab_flag = False

CONFIG = {
    # Run parameters (percent train/test split, csls neighbors, number of seeds).
    "run_name": run_name,
    "src_language": "english",
    "pct_train": 0.8,
    "csls_k": 10,
    "num_iters": 100,
    "c": c,
    "full_vocab_flag": full_vocab_flag
}