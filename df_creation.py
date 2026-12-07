from pathlib import Path

import pickle
import pandas as pd
import numpy as np
import torch

# ---Create DF_MAP---
# DataFrame of all source words along with the embedding vectors, target translations,
# and the target translation vectors.
paired_embeddings = torch.load("./embeddings/paired_embeddings.pt",
                               map_location = torch.device('cpu'))
model_name = "sentence-bert-swedish-cased"
vector_types = ["vector_zero", "vector_first", "vector_last", "vector_lastfour", "vector_sent"]

# Flatten paired_embeddings. 
records = []
for (src_language, src_word), entry in paired_embeddings.items():
    for tgt_word, tgt_embeddings in entry["translations"].items():
        for v in vector_types:
            records.append({
                "model_name": model_name,
                "vector_type": v,
                "src_language": src_language,
                "src_word": src_word,
                "tgt_word": tgt_word,
                "src_vec": entry[v].float().cpu().numpy(),
                "tgt_vec": tgt_embeddings[v].float().cpu().numpy()
            })
DF_MAP = pd.DataFrame(records)

# Remove any vectors which contain null values.
DF_MAP = DF_MAP[DF_MAP["src_vec"].map(lambda x: np.isfinite(x).all())
              & DF_MAP["tgt_vec"].map(lambda x: np.isfinite(x).all())]

# Add additional columns for downstream tasks.
group_cols = ["model_name", "vector_type", "src_language", "src_word"]
DF_MAP["n_tgt_words"] = (DF_MAP.groupby(group_cols)["tgt_word"].transform("nunique")) # int
DF_MAP["is_only_tgt_word"] = (DF_MAP["n_tgt_words"] == 1) # bool

# Inspect target vocabularies as the original study constructs them.
"""for language in ["swedish", "english"]:
    targets = (DF_MAP.loc[(DF_MAP["src_language"] == language)
                                  & DF_MAP["is_only_tgt_word"],
                          "tgt_word"].drop_duplicates().sort_values())
    print(f"\n{language} → target non-gap vocabulary:")
    print(targets.to_list())"""


# ---Create DF_GAP---
# DataFrame of all source words and embedding vectors with no known translations.
# This is used for AUC analysis and model training.
gap_embeddings = torch.load("./embeddings/gap_embeddings.pt",
                            map_location = torch.device('cpu'))
# Reuse the same model_name and vector_types as for DF_MAP

# Flatten gap_embeddings.
records = []
for (src_language, src_word), entry in gap_embeddings.items():
     for v in vector_types:
            records.append({
                "model_name": model_name,
                "vector_type": v,
                "src_language": src_language,
                "src_word": src_word,
                "src_vec": entry[v].float().cpu().numpy()
            })
DF_GAP = pd.DataFrame(records)

# Remove any null vectors.
DF_GAP = DF_GAP[DF_GAP["src_vec"].map(lambda x: np.isfinite(x).all())]

# Remove all gap words from DF_MAP.
# Unlike the original authors, who match only by word, I match by both word and language.
# Otherwise, I could accidentally remove an English entry while actually trying to remove
# a Swedish one, or vice versa. Since Korean and English do not share the same alphabet,
# this was not a problem in the original study.
# Multiindex creates a sequence of tuple-like keys for the two columns.
gap_keys = pd.MultiIndex.from_frame(DF_GAP[["src_language", "src_word"]])
map_keys = pd.MultiIndex.from_frame(DF_MAP[["src_language", "src_word"]])
DF_MAP = DF_MAP[~map_keys.isin(gap_keys)]


# ---Create DF_VOCAB---
# DataFrame for all words in the dataset and their embedding vectors
# This is used to construct the target-language search vocabularies. 
# (The original study only includes non-gap words in the search vocabularies!)
embeddings = torch.load("./embeddings/embeddings.pt",
                        map_location = "cpu", weights_only = True)
# Reuse the same model_name and vector_types as for DF_MAP
records = []
for (language, word), entry in embeddings.items():
    for v in vector_types:
        records.append({
            "model_name": model_name,
            "vector_type": v,
            "language": language,
            "word": word,
            "vec": entry[v].float().cpu().numpy()
        })
DF_VOCAB = pd.DataFrame(records)

# Remove any null vectors.
DF_VOCAB = DF_VOCAB[DF_VOCAB["vec"].map(lambda x: np.isfinite(x).all())]


# ---Save---
Path("./dataframes").mkdir(parents = True, exist_ok = True)
DF_MAP.to_pickle("./dataframes/df_map.pkl")
DF_GAP.to_pickle("./dataframes/df_gap.pkl")
DF_VOCAB.to_pickle("./dataframes/df_vocab.pkl")