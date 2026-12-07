from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.preprocessing import normalize
from sklearn.metrics import roc_auc_score
from config import CONFIG

suffix = "_" + CONFIG["run_name"] if CONFIG["run_name"] else ""
# Manually change language in config.py so both directions are covered
src_language = CONFIG["src_language"] 
tgt_language = {"swedish": "english", "english": "swedish"}[src_language]


def center_and_normalize(vectors: np.ndarray, train_mean: np.ndarray) -> np.ndarray:
    """
    Centers and normalizes a 2D array of embedding vectors.

    Parameters:
        vectors: np.ndarray
            2D array of embedding vectors, shape (n_samples, n_features)
        train_mean: np.ndarray
            1D array of feature means, shape (n_features,)
    Returns:
        np.ndarray
            vectors but centered and L2-normalized row by row.
    """
    # Normalize uses L2 (ridge) normalization by default.
    return normalize(vectors - train_mean, axis = 1)


def compute_csls(cs: np.ndarray, k: int) -> np.ndarray:
    """
    Computes CSLS score matrix based on cosine similarity matrix. Corrects CS for hubness.
    2·cos(x,y) - cs_K(x) - cs_K(y)
    where cs_K() is the mean cosine similarity to the k-nearest neighbors in the other space

    Parameters:
        cs: np.ndarray
            matrix of pairwise cosine similarities
        k: int
            number of neighbors for CSLS partition
    Returns:
        np.ndarray
            CSLS score matrix
    """       
    # Calculate mean CS of source word to k nearest target words
    # np.partition partially sorts an array so that the specified elements (top k in this
    # case) end up in the correct places. The rest of the elements are not guaranteed to be
    # sorted, but we don't care about them. Axis = 1 tells NumPy to partition/average each
    # row independently.
    mean_cs_src_to_tgt = np.mean(np.partition(cs, -k, axis = 1)[:, -k:], axis = 1)

    # Calculate mean cs of target word to k nearest source words
    mean_cs_tgt_to_src = np.mean(np.partition(cs.T, -k, axis = 1)[:, -k:], axis = 1)

    # (2 * raw cosine similarity) - (1 * source hubness penalty) - (1 * target hubness penalty)
    # [:, None] turns the (n_src,) array into a (n_src, 1) column vector, and
    # [None, :] turns the (n_tgt,) array into a (1, n_tgt) row vector.
    # Then we subtract the (n_src, n_tgt) array by the column and row vector using
    # NumPy broadcasting, where the column vector is broadcast across all target columns
    # and the row vector is broadcast across all source rows. 
    return 2 * cs - mean_cs_src_to_tgt[:, None] - mean_cs_tgt_to_src[None, :]


def run_evaluations(
        X_words: np.ndarray,
        X_words_translation: np.ndarray,
        Y_words: np.ndarray,
        csls_sim: np.ndarray,
        cs_sim: np.ndarray,
        eval_type: np.ndarray
    ) -> list[dict]:
    """
    For each word in the source set, compute the following metrics:
        - actual_translation_rank_csls: Rank of actual target based on highest CSLS score
        - neighbor_1_csls: CSLS score for closest neighbor
        - actual_translation_rank_cs: Rank of actual target based on highest CS score
        - neighbor_1_cs: CS score for closest neighbor
    CSLS metrics used for all analysis, neighbor_1_cs used for precision@1 comparison only.
    Also extract the nearest neighbor (the actual word) for linguistic analysis.

    Parameters:
        X_words: np.ndarray
            train, test, and gap source words
        X_words_translation: np.ndarray
            train and test translations of source words + None for gap word.
        Y_words: np.ndarray
            train and test target words, deduplicated (search space)
        csls_sim: np.ndarray
            pairwise CSLS score matrix
        cs_sim: np.ndarray
            pairwise CS score matrix
        eval_type: np.ndarray
            train, test, or gap assignment ("train", "test", "gap")
    Returns:
        list[dict]
            List of dictionaries for eval type, word, nearest neighbor by CSLS, and
            associated metrics. To be concatenated into final dataframe across experiments.
    Raises:
        AssertionError: ensures no duplicate target words found for a source word
        (redundant check).
    """     
    
    rows = []
    
    # for each source word
    for i, word in enumerate(X_words):      

        # Sort indices of target words by descending CSLS similarity
        neighborhood_idx_csls = np.argsort(-csls_sim[i])
        # First index (most similar)
        neighbor_1_idx_csls = neighborhood_idx_csls[0]
        # CSLS score for most similar
        neighbor_1_csls = csls_sim[i, neighbor_1_idx_csls]

        # Sort indices of target words by descending CS similarity
        neighborhood_idx_cs = np.argsort(-cs_sim[i])
        # First index (most similar)
        neighbor_1_idx_cs = neighborhood_idx_cs[0]
        # CS score for most similar
        neighbor_1_cs = cs_sim[i, neighbor_1_idx_cs]        

        # If has known translation
        t = X_words_translation[i]
        has_translation = isinstance(t, str) and len(t) > 0
        if has_translation:
            # Index of known translation in target universe.
            # np.where() returns a tuple of one index array per dimension of the input.
            # Since Y_words is one-dimensional, the tuple contains just one array, which
            # we then extract with [0].
            actual_translation_idxs = np.where(Y_words == X_words_translation[i])[0]
            # Redundant check on duplicates and missing translations.
            assert len(actual_translation_idxs) == 1, (
                f"Expected unique target word, got {len(actual_translation_idxs)} "
                f"for '{X_words_translation[i]}'"
            )
            actual_translation_idx = actual_translation_idxs[0]

            # Rank of known translation across all target word CSLS scores
            # The first [0] extracts the index array from the tuple returned by np.where
            # The second [0] extracts the first element of that array.
            # We add 1 since Python uses zero-based indexing.
            actual_translation_rank_csls = \
                int(np.where(neighborhood_idx_csls == actual_translation_idx)[0][0] + 1)

            # Rank of known translation across all target word CS scores
            actual_translation_rank_cs = \
                int(np.where(neighborhood_idx_cs == actual_translation_idx)[0][0] + 1)
          
        else:
            # Otherwise (if gap word), translation word metrics are None.
            actual_translation_rank_csls = actual_translation_rank_cs = None
        
        # Append dictionary to output list
        row = {
            "eval_type": eval_type[i],
            "src_word": word,
            "neighbor_1_word_csls": Y_words[neighbor_1_idx_csls],
            "actual_translation_rank_csls": actual_translation_rank_csls,
            "neighbor_1_csls": neighbor_1_csls,
            "actual_translation_rank_cs": actual_translation_rank_cs,
            "neighbor_1_cs": neighbor_1_cs 
        }
        rows.append(row)

    return rows


def auc_gap_vs_control(gap_metric_values: np.ndarray, test_metric_values: np.ndarray) -> float:
    """
    Computes AUC (area under the curve) score for distribution of gap and test metrics,
    treating test metrics as positive class (higher AUC = gap words have lower CSLS score
    than test words).

    Parameters:
        gap_metric_values: np.ndarray
            Metric values (CSLS or Cosine Similarity) of gap words
        test_metric_values: np.ndarray
            Metric values (CSLS or Cosine Similarity) of test_words
    Returns:
        float
            AUC score for distribution
    """       
    
    metric_values = np.concatenate([gap_metric_values, test_metric_values])

    # AUC is probability that gap word metric < test word metric 
    # (test words are 1, gap words are 0)
    labels = np.concatenate([
        np.zeros(len(gap_metric_values)),
        np.ones(len(test_metric_values))
    ])

    # Compute AUC score for test and gap word distribution
    return roc_auc_score(labels, metric_values)


def compute_aucs(df_trials: pd.DataFrame) -> pd.DataFrame: 
    """
    Computes AUC score for each gap/test metric distribution, for each combination of parameters.

    Parameters:
        df_trials: pd.DataFrame
            DataFrame hosting all trial parameters, gap and test words, and metric values
    Returns:
        DataFrame of all experiment configurations and AUCs    
    """        
    rows = []

    # For each unique trial
    for keys, df_trial in \
        df_trials.groupby(["model_name", "src_language", "vector_type", "random_seed"]):
        auc = auc_gap_vs_control(
            gap_metric_values = df_trial[df_trial.eval_type == "gap"]["neighbor_1_csls"].values,
            test_metric_values = df_trial[df_trial.eval_type == "test"]["neighbor_1_csls"].values) 
        # Append configuration and random seed number to output dictionary
        rows.append({
            **dict(zip(["model_name", "src_language", "vector_type", "random_seed"], keys)),
            "metric": "neighbor_1_csls",
            "auc": auc})
    df_auc = pd.DataFrame(rows)

    return df_auc



if __name__ == "__main__":
    """
    Main experiment loop: iterate over all experiment configurations and trial seeds.

    The experiment explores a combination of configurations:
    1. Random seed train-test split, n = 100
    2. Model family + vector type (sentence-bert-swedish-cased sent_vector, ...), n = 4
    3. CSLS based neighborhood metrics (similarity)

    Results are stored into single dataframe and saved.
    """
    # Load dataframes.
    DF_MAP = pd.read_pickle("./dataframes/df_map.pkl")
    DF_GAP = pd.read_pickle("./dataframes/df_gap.pkl")
    DF_VOCAB = pd.read_pickle("./dataframes/df_vocab.pkl")

    # Ensure that each source word maps to only one target word.
    DF_MAP = DF_MAP[DF_MAP.is_only_tgt_word].copy()

    # Run one source language per experiment
    DF_MAP = DF_MAP[DF_MAP.src_language == src_language].copy()
    DF_GAP = DF_GAP[DF_GAP.src_language == src_language].copy()

    output_rows = []

    model_name = "sentence-bert-swedish-cased"
    vector_types = ["vector_zero", "vector_first", "vector_last", "vector_lastfour", "vector_sent"]
    for vector_type in vector_types:
        # Filter by model name, vector type, and language.
        df_map = DF_MAP[(DF_MAP.model_name == model_name)
                      & (DF_MAP.vector_type == vector_type)].copy()
        df_gap = DF_GAP[(DF_GAP.model_name == model_name)
                      & (DF_GAP.vector_type == vector_type)].copy()
        df_vocab = DF_VOCAB[(DF_VOCAB.model_name == model_name)
                          & (DF_VOCAB.vector_type == vector_type)
                          & (DF_VOCAB.language == tgt_language)].copy()
        
        # Make sure we have enough data for evaluation.
        if df_gap.empty:
            raise ValueError("No gap words available for evaluation.")
        if df_map.empty:
            raise ValueError("No non-gap words available for evaluation.")
        
        # Deduplicate source words for train-test split
        unique_src_words = sorted(df_map.src_word.unique())
        # Assertions:
        #   Source (src) words: no duplicates in df_map + df_gap
        #   Target (tgt) words: if duplicates (e.g. different source words map to the same
        #       target word), all embedding vectors for same word are equal
        #   Vocab words: No duplicates, and all known translations are included
        all_src = pd.concat([df_map.src_word, df_gap.src_word])
        assert len(all_src) == all_src.nunique(), \
            "Src words: duplicate src words across map and gap"
        for _, g in df_map.groupby("tgt_word"):
            if len(g) > 1:
                V = np.stack(g.tgt_vec.values)
                assert (V == V[0]).all(), \
                    "Tgt words: non-equal embedding vectors for same tgt word"
        assert df_vocab["word"].is_unique, \
            "Duplicate words in target vocabulary"
        assert set(df_map["tgt_word"]).issubset(set(df_vocab["word"])), \
            "Some known translations are missing from target vocabulary"

        # Create target vocabularies (note that the original study does this differently,
        # see further ahead)
        if CONFIG["full_vocab_flag"]:
            Y_staging = np.stack(df_vocab["vec"].values)
            Y_words = df_vocab["word"].to_numpy()

        # For each of n random train/test splits
        for seed in range(CONFIG["num_iters"]):
            df_map_iter = df_map.copy()

            # Create seed specific train/test split
            # Unique shuffle for source words
            shuffled_src_words = np.random.RandomState(seed).permutation(unique_src_words)
             # N source words to include in train set (floor if decimal)
            n_train = int(len(unique_src_words) * CONFIG["pct_train"])
            # Grab first N shuffled source words for train set
            train_words = set(shuffled_src_words[:n_train])
            # Append assignment to dataframe in column 'split'
            df_map_iter['split'] = df_map_iter.src_word.apply(
                lambda w: 'train' if w in train_words else 'test')
            
            # Sort for deterministic row order.
            df_map_iter.sort_values(['split', 'src_word', 'tgt_word', 'model_name'],
                                    kind = 'mergesort',
                                    inplace = True)

            # Collect training source and target vectors to calculate train means
            # ("test" and "gap" mappings are excluded)
            src_train = np.stack(df_map_iter[df_map_iter.split == 'train'].src_vec.values)
            tgt_train = np.stack(df_map_iter[df_map_iter.split == 'train'].tgt_vec.values)
            src_mean = src_train.mean(axis = 0)
            tgt_mean = tgt_train.mean(axis = 0)

            # The original study only included non-gap words in the target vocabularies
            if not CONFIG["full_vocab_flag"]:
                # Deduplicate tgt universe (unique combined train and test target words)
                all_tgt_vecs = np.stack(df_map_iter.tgt_vec.values)
                all_tgt_words = np.array(df_map_iter.tgt_word)
                _, keep_idx = np.unique(all_tgt_words, return_index = True)
                keep_idx = np.sort(keep_idx)
                Y_staging = all_tgt_vecs[keep_idx]
                Y_words = all_tgt_words[keep_idx]

            # Build X staging as concatenation of df_map + df_gap
            X_staging = np.vstack([np.stack(df_map_iter.src_vec), np.stack(df_gap.src_vec)])
            # Save evaluation assignment ("train" or "test" from df_map, "gap" from df_gap) 
            eval_type = np.concatenate([df_map_iter.split.values, ["gap"] * len(df_gap)])
            # All words for evaluation
            X_words = np.concatenate([df_map_iter.src_word, df_gap.src_word])
            X_words_translation = np.array(
                list(df_map_iter.tgt_word.values) + [None] * len(df_gap), dtype = object)   

            # Center and normalize
            X = center_and_normalize(X_staging, src_mean)
            Y = center_and_normalize(Y_staging, tgt_mean)
        
            assert np.isfinite(X).all() and np.isfinite(Y).all(), \
                'Non-finite values in projected embeddings'
            # Make sure the vectors have a direction so that we don't divide by zero in the 
            # cosine similarity calculations (where we divide by the norms)
            assert (np.linalg.norm(X, axis = 1) > 1e-6).all() \
                and (np.linalg.norm(Y, axis = 1) > 1e-6).all(), \
                'Near-zero row norm after projection'               
            
            # Compute CS and CSLS pairwise similarity matrices for all source and target words
            # X @ Y.T is enough for CS since we have already L2-normalized the embeddings
            # (so the denominator is 1)
            cs_all = X @ Y.T
            assert cs_all.shape[0] > CONFIG["csls_k"] and cs_all.shape[1] > CONFIG["csls_k"], \
                f"CSLS requires n_src > k and n_tgt > k"
            csls_all = compute_csls(cs_all, CONFIG["csls_k"])
            
            # Run evaluation across all X_words and append assignment per word
            df_eval = pd.DataFrame(
                run_evaluations(
                    X_words = X_words, 
                    X_words_translation = X_words_translation,
                    Y_words = Y_words,
                    csls_sim = csls_all,
                    cs_sim = cs_all,
                    eval_type = eval_type))
                            
            # Save results to staging output df
            df_eval.insert(0, 'random_seed', seed)
            df_eval.insert(0, 'vector_type', vector_type)
            df_eval.insert(0, 'model_name', model_name)
            df_eval.insert(0, 'src_language', src_language)
        
            output_rows.append(df_eval)
    

    # Save
    language = src_language.lower()
    Path(f"./results/{language}").mkdir(parents = True, exist_ok = True)
    
    # Combine all trial run observations and save
    DF_TRIALS = pd.concat(output_rows, ignore_index = True)    
    DF_TRIALS.to_pickle(f"./results/{language}/df_trials{suffix}.pkl")

    # Compute trial-metric AUCs across all random seeds
    DF_AUC = compute_aucs(DF_TRIALS)
    DF_AUC.to_pickle(f"./results/{language}/df_aucs{suffix}.pkl")