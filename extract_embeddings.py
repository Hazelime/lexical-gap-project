from functools import cache
from pathlib import Path

from sentence_transformers import SentenceTransformer
import pandas as pd
import torch

@cache
def get_embedding(word: str,
                  language: str,
                  model: SentenceTransformer) -> dict:
    """
    Returns token and sentence embeddings from the given model after tokenizing a set frame 
    containing the given word:
        Swedish: "Jag är deras [word]."
        English: "I am their [word]."
    
    Parameters:
        word: str
            The word to embed.
        language: str
            The language of the word to embed.
        model: SentenceTransformer
            The model from which to extract the embeddings.
    Returns:
        dict
            A dict containing these embeddings: "vector_zero", "vector_first", "vector_last",
            "vector_lastfour", "vector_sent".
    """
    # ---Split up the model into parts---
    # Sentence-bert-swedish-cased is a BERT model followed by mean pooling. Mean pooling is
    # only used for sentence embeddings.
    transformer = model[0]
    tokenizer = transformer.tokenizer
    bert = transformer.auto_model
    pooling = model[1]

    # ---Tokenize---
    # "Jag är deras partner." -> ['[CLS]', 'Jag', 'är', 'deras', 'partner', '.', '[SEP]'].
    # "I am their partner." -> ['[CLS]', 'I', 'am', 'the', '##ir', 'partner', '.', '[SEP]'].
    frames = {"swedish": ("Jag är deras ", 4), "english": ("I am their ", 5)}
    frame, prefix_length = frames[language]
    inputs = tokenizer(frame + word + ".", return_tensors = "pt")
    
    # ---Extract hidden states---
    # Get the embeddings without computing gradients (no backpropagation).
    with torch.no_grad():
        outputs = bert(**inputs, output_hidden_states = True)
        # For BERT (and the EXAONE model used as an example by the original authors),
        # outputs.hidden_states[0] is the embedding layer and outputs.hidden_states[1]
        # is the first hidden layer. The original study used outputs.hidden_states[0] but
        # called it the first hidden layer for some reason. 
        zeroth_hidden_state = outputs.hidden_states[0]
        first_hidden_state = outputs.hidden_states[1]
        last_hidden_state = outputs.hidden_states[-1]
        avg_last_four_hidden_states = torch.stack(outputs.hidden_states[-4:]).mean(dim = 0)

    # ---Extract token embeddings---
    # Use slicing to get the embeddings for the token(s) corresponding to the source word
    # only. Mean.(dim = 0) is used to mean-pool embeddings of multi-token words (which the
    # original authors delayed until prepare_vec() in df_creation.py).
    if last_hidden_state[0, prefix_length:-2, :].shape[0] == 0:
        raise ValueError(f"No tokens found for '{word}' in '{language}'.")
    zero_embed = zeroth_hidden_state[0, prefix_length:-2, :].mean(dim = 0)
    first_embed = first_hidden_state[0, prefix_length:-2, :].mean(dim = 0)
    last_embed = last_hidden_state[0, prefix_length:-2, :].mean(dim = 0)
    avg_last_four_embed = avg_last_four_hidden_states[0, prefix_length:-2, :].mean(dim = 0)
    
    # ---Extract sentence embedding---
    features = {"token_embeddings": outputs.last_hidden_state,
                "attention_mask": inputs["attention_mask"]}
    sentence_embed = pooling(features)["sentence_embedding"][0]

    return {
        "vector_zero" : zero_embed.cpu(),
        "vector_first": first_embed.cpu(),
        "vector_last": last_embed.cpu(),
        "vector_lastfour": avg_last_four_embed.cpu(),
        "vector_sent": sentence_embed.cpu()
    }

def assign_embeddings(source_words: list[str],
                      target_words: list[str],
                      source_language: str,
                      target_language: str,
                      embeddings: dict,
                      gap_embeddings: dict,
                      nongap_embeddings: dict,
                      paired_embeddings: dict) -> None:
    """
    Assigns embeddings to the appropriate dictionaries based on their properties.

    Parameters:
        source_words: list[str]
            The words to use as source words for the paired mappings.
        target_words: list[str]
            The words to use as target words for the paired mappings.
        source_language: str
            The language of the source words.
        target_language: str
            The languag of the target words.
        embeddings: dict
            The pre-computed embeddings.
        gap_embeddings: dict
            The to-be-filled dict of embeddings for words that map to a target-language gap.
        nongap_embeddings: dict
            The to-be-filled dict of embeddings for words that map to a single
            target-language word.
        paired_embeddings: dict
            The to-be-filled dict of mappings of nongap-embeddings for both directions.
    """
    if not target_words: # = Target-language gap
        for word in source_words:
            key = (source_language, word)
            gap_embeddings[key] = embeddings[key]
    # Only store non-gap embeddings that map to a single term in the other language.
    elif len(target_words) == 1:
        target = target_words[0]
        target_key = (target_language, target)
        for word in source_words:
            key = (source_language, word)

            nongap_embeddings[key] = embeddings[key]

            # Construct translation mappings.
            if key not in paired_embeddings:
                # New dictionary so we don't mess with the original embeddings dictionary.
                paired_embeddings[key] = {**embeddings[key], "translations": {}}
            paired_embeddings[key]["translations"][target] = embeddings[target_key]

if __name__ == '__main__':
    # Load the data.
    df = pd.read_excel("./Clean_KinDiv.xlsx", sheet_name = "KinDiv changes")

    # Load the model.
    model = SentenceTransformer('KBLab/sentence-bert-swedish-cased')
    # Set the model to evaluation mode to disable dropout and other training-specific layers.
    # The original study did not do this, though sentence_transformers may do this
    # automatically when loading a model.
    model.eval()
    
    embeddings, nongap_embeddings, gap_embeddings, paired_embeddings = {}, {}, {}, {}

    for row in df.itertuples():
        # Extract the semicolon-separated Swedish and English non-gap terms for each row.
        swedish_words = [term.strip() for term in row.Swedish.split(";")
                         if term.strip() and term.strip() != "GAP"]
        english_words = [term.strip() for term in row.English.split(";")
                         if term.strip() and term.strip() != "GAP"]

        # Each unique word is embedded only once thanks to a get_embedding @cache decorator.
        for swe in swedish_words:
            embeddings[("swedish", swe)] = get_embedding(swe, "swedish", model)
        for eng in english_words:
            embeddings[("english", eng)] = get_embedding(eng, "english", model)

        # Assign the embeddings to the appropriate dictionaries.
        assign_embeddings(swedish_words, english_words, "swedish", "english",
                          embeddings, gap_embeddings, nongap_embeddings, paired_embeddings)
        assign_embeddings(english_words, swedish_words, "english", "swedish",
                          embeddings, gap_embeddings, nongap_embeddings, paired_embeddings)

    # Save the embedding dictionaries to files for future use.
    Path("./embeddings").mkdir(parents = True, exist_ok = True)
    torch.save(embeddings, "./embeddings/embeddings.pt")
    torch.save(nongap_embeddings, "./embeddings/nongap_embeddings.pt")
    torch.save(gap_embeddings, "./embeddings/gap_embeddings.pt")
    torch.save(paired_embeddings, "./embeddings/paired_embeddings.pt")
    """
    Dictionary structures:

    embeddings, nongap_embeddings, and gap_embeddings = {
        ("swedish", "kusin"): {
            "vector_zero": tensor(...),
            "vector_first": tensor(...),
            "vector_last": tensor(...),
            "vector_lastfour": tensor(...),
            "vector_sent": tensor(...)
        },
        ("english", "cousin"): {
            "vector_zero": tensor(...),
            "vector_first": tensor(...),
            "vector_last": tensor(...),
            "vector_lastfour": tensor(...),
            "vector_sent": tensor(...)
        },
        ...
    }
    
    paired_embeddings = {
        ("swedish", "barnbarn"): {
            "vector_zero": tensor(...),
            "vector_first": tensor(...),
            "vector_last": tensor(...),
            "vector_lastfour": tensor(...),
            "vector_sent": tensor(...),
            "translations": {
                "grandchild": {
                    "vector_zero": tensor(...),
                    "vector_first": tensor(...),
                    "vector_last": tensor(...),
                    "vector_lastfour": tensor(...),
                    "vector_sent": tensor(...)
                }, 
                "grandkid": {
                    "vector_zero": tensor(...),
                    "vector_first": tensor(...),
                    "vector_last": tensor(...),
                    "vector_lastfour": tensor(...),
                    "vector_sent": tensor(...)
                }, 
            }
        },
        ...
    }
    
    """

