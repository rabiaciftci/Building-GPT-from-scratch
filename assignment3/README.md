# Blockseminar: Building GPT from scratch
# Assignment 3 - A Neural n-gram Language Model

## Contribution table

 
|           Name            |  Student number  |                        Tasks                                                | Share |
|---------------------------|------------------|--------------------------------------------------------------|----------------|
| Siadati, Seyedamirhossein | 1006276          | Task 1: Review, testing and debugging / Task 2: Review and testing           | 25%  |

| Ciftci, Rabia             | 1020861          | Task 3: Review of training and evaluation / Task 4: Review of experiments results                                                                                                                       | 25%  |

| Degirmenci, Bicem         | 1018976          | Task 1–5: Main implementation, training, evaluation, experiments, model comparison,    WSJ evaluation and generation, this README.md file                                                                            | 50%  |



- **Degirmenci, Bicem:** 

Implemented the neural n-gram language model. This included the NeuralNGramLM class with the embedding, hidden and output layers, the forward pass and cross-entropy loss, as well as log_prob and next_token_log_probs. I also implemented the n-gram batch generation and training functions using AdamW, including validation loss evaluation and training history. Completed the required experiments, including different vocabulary sizes and hyperparameters, comparison with the count-based model, WSJ evaluation and text generation.


- **Siadati, Seyedamirhossein:** 

Reviewed the neural n-gram implementation and checked the model training and evaluation results. Tested the training setup and loss values, checked the required model interface and outputs, and helped identify and correct issues in the implementation and experiments.


- **Ciftci, Rabia:** 

Reviewed the neural n-gram model and its experimental results. Checked the perplexity and model comparison results, reviewed the hyperparameter experiments and WSJ evaluation, and contributed to testing, debugging, and correcting issues where needed.




  ## Run details

## Total Run Time & Environment

* **Total Notebook Run Time:** ~27 seconds (~0.45 minutes) for a complete run.
* **Machine Specifications:**
  * **OS:** macOS
  * **CPU:** Apple M4
  * **RAM:** 16 GB
  * **Device:** CPU
  * **Python Version:** Python 3.11 +



## AI assistance

An AI assistant (Claude) was used to review `neural_ngram.py`, 
to identify gaps against the required tasks (missing shape-printing / 
manual checks for Tasks 1–2, and a redundant
double-training of the neural n-gram).


## Files
- `assignment3.ipynb` 
- `neural_ngram.py`