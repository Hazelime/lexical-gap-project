# Identifying Lexical Gaps with Embeddings: A Replication in the Swedish-English Kinship Domain
This repository replicates Jung et al. (2026) in the context of Swedish and English kinship nouns. Large parts of the code are adapted from their public repository. The dataset is an extension of the Swedish and English subsets of KinDiv (Khishiguren, 2022), and the embedding model I use is KBLab's sentence-bert-swedish-cased (Rekathati, 2023) -- a Swedish BERT model turned bilingual via fine-tuning.

## Using the repository
I recommend reading/using the scripts in this order:
1. **Extract_embeddings.py** -- Takes the words in **Clean_KinDiv.xlsx**, encloses them in a minimal frame, feeds the frames into the embedding model, and extracts five types of embeddings for each word. These are saved in the folder **./embeddings**.
2. **Df_creation.py** -- Creates separate dataframes for gap words, non-gap words, and all words, each containing their source language, associated embeddings, and translation (if any). These are saved in the folder **./dataframes**.
3. **Config.py** -- Regulates settings for the main pipeline, including hyperparameters (train/test split proportions, CSLS neighborhood size k, number of trial runs num_iters, regularization strength C), language direction (swedish/english as the source language), and neighbor target pool restrictions (FULL-VOCAB for no restrictions and NON-GAP for only non-gap words).
4. **Pipeline.py** -- Runs the unsupervised evaluation. Across all five embedding types and num_iters random train/test splits, finds the nearest foreign-language neighbor for each gap and test non-gap word in the joint embedding space using cosine similarity and CSLS (a version of cosine similarity), and measures how dissimilar the CSLS distributions of the two groups of words are by ROC AUC. These results are saved in the folder **./results**. 
5. **Analysis.py** -- Runs the supervised evaluation (via **logistic_regression_functions.py**) and produces various tables and figures that summarize and visualize the results. The figures are saved in the folder **./analysis/plots**; the other results are printed in stdout.
6. **Logistic_regression_functions.py** -- Runs Leave-One-Out Cross-Validation (LOOCV) on logistic-regression models that predict the probability of a word being a gap word by its median AUCs in the trial runs for each of the five embedding types in **pipeline.py**, and then measures how consistently the classifiers assigned higher gap probabilities to gap words than non-gap words by ROC AUC.

NOTE THAT **PIPELINE.PY** ONLY RUNS IN ONE LANGUAGE DIRECTION AT A TIME; YOU NEED TO MANUALLY CHANGE THE SETTINGS IN **CONFIG.PY** TO GET RESULTS FOR BOTH LANGUAGE DIRECTIONS.

## References
Yoonwon Jung, Aaron S. Cohen, and Ben Bergen. 2026. Discovering lexical gaps using embeddings from multilingual LLMs. In Proceedings of the 30th Conference on Computational Natural Language Learning, pages 641–660, San Diego, California, USA. Association for Computational Linguistics.

Temuulen Khishigsuren, Gábor Bella, Khuyagbaatar Batsuren, Abed Alhakim Freihat, Nandu Chandran Nair, Amarsanaa Ganbold, Hadi Khalilia, Yamini Chandrashekar, and Fausto Giunchiglia. 2022. Using linguistic typology to enrich multilingual lexicons: the case of lexical gaps in kinship. In Proceedings of the Thirteenth Language Resources and Evaluation Conference, pages 2798–2807, Marseille, France. European Language Resources Association.

Faton Rekathati. 2023. Swedish Sentence Transformer 2.0. https://kb-labb.github.io/posts/2023-01-16-sentence-transformer-20/. (See also https://huggingface.co/KBLab/sentence-bert-swedish-cased)
