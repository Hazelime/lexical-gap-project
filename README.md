# Identifying Lexical Gaps with Embeddings: A Replication in the Swedish-English Kinship Domain
This repository replicates Jung et al. (2026) in the context of Swedish and English kinship nouns. Large parts of the code are adapted from their public repository. The dataset is an extension of the Swedish and English subsets of KinDiv (Khishigsuren, 2022), and the embedding model I use is KBLab's sentence-bert-swedish-cased (Rekathati, 2023) -- a Swedish BERT model turned bilingual via fine-tuning.

## Using the repository
I recommend reading/using the scripts in this order:
1. **extract_embeddings.py** -- Downloads the embedding model, takes the words in **Clean_KinDiv.xlsx**, encloses them in a minimal frame, feeds the frames into the embedding model, and extracts five types of embeddings for each word. These are saved in a new folder **./embeddings**.
2. **df_creation.py** -- Creates separate dataframes for gap words, non-gap words, and all words, each containing their source language, associated embeddings, and translation (if any). These are saved in a new folder **./dataframes**.
3. **config.py** -- Regulates settings for the main pipeline, including hyperparameters (train/test split proportions, CSLS neighborhood size k, number of trial runs num_iters, regularization strength C), language direction (swedish/english as the source language), and neighbor target pool restrictions (FULL-VOCAB for no restrictions and NON-GAP for only non-gap words).
4. **pipeline.py** -- Runs the unsupervised evaluation. Across all five embedding types and num_iters random train/test splits, finds the nearest foreign-language neighbor for each gap and test non-gap word in the joint embedding space using cosine similarity and CSLS (a version of cosine similarity), and measures how dissimilar the CSLS distributions of the two groups of words are by ROC AUC. These results are saved in a new folder **./results**. 
5. **analysis.py** -- Runs the supervised evaluation (via **logistic_regression_functions.py**) and produces various tables and figures that summarize and visualize the results. The figures are saved in a new folder **./analysis/plots**; the other results are printed in stdout. (For comparability, the figures and tables are numbered according to their equivalents in the original study.)
6. **logistic_regression_functions.py** -- Runs Leave-One-Out Cross-Validation (LOOCV) on logistic-regression models that predict the probability of a word being a gap word by its median CSLS values in the trial runs for each of the five embedding types in **pipeline.py**, and then measures how consistently the classifiers assigned higher gap probabilities to gap words than non-gap words by ROC AUC.

NOTE THAT **PIPELINE.PY** ONLY RUNS IN ONE LANGUAGE DIRECTION AT A TIME; YOU NEED TO MANUALLY CHANGE THE SETTINGS IN **CONFIG.PY** TO GET RESULTS FOR BOTH LANGUAGE DIRECTIONS.

## Reproducing the report
To reproduce all the results in the report, you need to do one NON-GAP and one FULL-VOCAB run in each language direction by manually changing **config.py** and running **pipeline.py**, then run **analysis.py** for both NON-GAP or FULL-VOCAB (again after manually changing the settings in **config.py**).

## Dataset description
**Clean_KinDiv.xlsx** contains four columns:
1. **Subdomain** -- The subdomain for the concept (cousins, grandchildren, grandparents, nephews and nieces, siblings, uncles and aunts, kins (extended), or marriage-related kins).
2. **Concept** -- An English description of the concept.
3. **Swedish** -- A Swedish word for the concept (or many, separated by ;), or GAP if there is none.
4. **English** -- An English word for the concept (or many, separated by ;), or GAP if there is none.

The sheet name is "KinDiv changes", and the rows are color-coded:
1. **Green** means a 1-to-1 mapping.
2. **Yellow** means at least one 1-to-many mapping in at least one direction (such mappings are excluded from the pipeline).
3. **Blue** means at least one 1-to-GAP mapping.

## Package requirements
torch, sentence-transformers, scikit-learn, pandas, numpy, scipy, matplotlib, seaborn.

## References
Yoonwon Jung, Aaron S. Cohen, and Benjamin K. Bergen. 2026. Discovering lexical gaps using embeddings from multilingual LLMs. In Proceedings of the 30th Conference on Computational Natural Language Learning, pages 641–660, San Diego, California, USA. Association for Computational Linguistics.

Temuulen Khishigsuren, Gábor Bella, Khuyagbaatar Batsuren, Abed Alhakim Freihat, Nandu Chandran Nair, Amarsanaa Ganbold, Hadi Khalilia, Yamini Chandrashekar, and Fausto Giunchiglia. 2022. Using linguistic typology to enrich multilingual lexicons: the case of lexical gaps in kinship. In Proceedings of the Thirteenth Language Resources and Evaluation Conference, pages 2798–2807, Marseille, France. European Language Resources Association.

Faton Rekathati. 2023. Swedish Sentence Transformer 2.0. https://kb-labb.github.io/posts/2023-01-16-sentence-transformer-20/. (See also https://huggingface.co/KBLab/sentence-bert-swedish-cased)
