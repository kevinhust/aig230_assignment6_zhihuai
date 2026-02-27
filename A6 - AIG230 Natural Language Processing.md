# AIG230 Natural Language Processing

| Assignment 56 | Prof: David Quispe | Winter 2026 |
| :---: | :---: | :---: |
| **Due Date: March 2  @ 11:59 PM** | **Seneca Polytechnic** | Max Grade: 100 points |

## Instructions

## Part D: Data Preparation

Use the Brown corpus from NLTK. It is (1) directly available in NLTK, (2) already sentence-segmented, and (3) easy to convert into token IDs for a PyTorch RNN.

Dataset (single source for both Part A and Part B)

* NLTK Brown corpus, category: news  
* NLTK access: nltk.corpus.brown.sents(categories='news')  
* Output format: list of sentences, each sentence is a list of tokens  
* Works cleanly for:  
* n-gram LM training and perplexity (NLTK)  
* sequence batching for RNN LM (PyTorch)

**Rule: Both tasks must use the exact same processed token stream, vocabulary, and data split.**  
**D0. Load and preprocess (one pipeline only)**

1. Load sentences: `brown.sents(categories='news')`  
2. Preprocess tokens:  
   * lowercase  
   * remove punctuation-only tokens (keep words like “don’t” as tokens)  
   * keep stopwords (required for language modeling)  
3. Add special tokens:  
   * `<bos>` at the start of every sentence  
   * `<eos>` at the end of every sentence  
   * `<unk>` for unknown words (needed for PyTorch and for robust evaluation)

**D1. Split (same split used for both models)**

Split by sentence (not by token) to avoid leakage:

* 80% train  
* 10% validation  
* 10% test

Report:

* number of sentences in each split  
* number of tokens in each split  
* vocabulary size (built from train only)

**D2. Vocabulary (shared)**

Build vocabulary from **training split only** with:

* `min_freq` (e.g., 2 or 3\)  
* all other words map to `<unk>`

Report:

* chosen `min_freq`  
* final vocab size  
* top 20 most frequent tokens

## Part A – Statistical n-gram Language Model (**OPTIONAL**)

Build and evaluate a trigram language model using existing Python libraries. In this section, you must use **NLTK or another established Python library** for n-gram modeling. You are **NOT required** to implement n-gram counting or probability estimation from scratch.

You may use:

* `nltk.lm` (recommended)  
* `nltk.util.ngrams`  
* `collections.Counter`  
* Any built-in smoothing utilities provided by NLTK

Your focus should be on:

* Understanding how n-gram models work  
* Applying smoothing correctly  
* Interpreting perplexity  
* Analyzing results

**A1. Train a Trigram Language Model**

Using NLTK’s language modeling tools:

Train a trigram model:

You may use one of the following:

* `MLE` (Maximum Likelihood Estimation)  
* `Laplace` (Add-1 smoothing)  
* `Lidstone` (Add-k smoothing)

Report:

* Which model you used  
* Which smoothing method (if any)  
* Why smoothing is necessary

**A2. Evaluate with Perplexity**

Compute perplexity on the validation and test set.

Report:

* Validation and test perplexity  
* Interpretation: Is it high or low relative to your expectations?  
* What factors affect perplexity?

**A4. Text Generation**

Generate 3 short text samples (at least 30 tokens each).

Briefly comment:

* Are they grammatical?  
* Are they coherent?  
* What limitations do you observe?

## Part B – Neural Language Model with RNN (**100%**) (**MANDATORY**)

Train a simple RNN language model on the same tokenized dataset and vocabulary. You may use:

* PyTorch (recommended)   
* TensorFlow (if comfortable)  
* The **NLTK Brown corpus (category: `news`)**  
* The **same preprocessing pipeline**  
* The **same train/validation/test split**  
* The **same vocabulary rules**

You are provided with a **starter notebook** that contains structured TODO blocks.

[aig230-nlp-seneca/assignment\_6\_aig230](https://github.com/aig230-nlp-seneca/assignment_6_aig230)

 Your task is to complete all **TODO** sections and produce the required outputs.

**B1 – Numericalization and Training Example Creation (40%)**  
Objective: Prepare the data so the RNN can learn: Given previous tokens, predict the next token. You must complete the following steps in the notebook:

Step 1 – Numericalization

Convert each token in every sentence into its corresponding integer ID using the shared vocabulary.

* Use the provided `stoi` dictionary  
* Map unknown tokens to `<unk>`

You must complete the `numericalize_sentence()` function.

After implementation, demonstrate:

* One example sentence (tokens)  
* Its corresponding numericalized version (IDs)

Step 2 – Build Token Streams

For each split (train, validation, test):

* Concatenate all numericalized sentences into a single long list of token IDs  
* This is called the **token stream**

You must print:

* Length of train stream  
* Length of validation stream  
* Length of test stream

Step 3 – Create Input/Target Pairs

Using the **next-token prediction format**, create a dataset where:

* Input: `stream[i : i+T]`  
* Target: `stream[i+1 : i+T+1]`

Where:

* `T = seq_len` (from configuration)

You must complete:

* `__len__`  
* `__getitem__`

inside the `NextTokenStreamDataset` class.

After implementation, show:

* One batch from the DataLoader  
* Shape of `x_batch` and `y_batch`  
* Confirm both are `(batch_size, seq_len)`

**B2 – Build the RNN Language Model (20%)**

Objective: Implement a simple RNN language model using PyTorch. Your model must include:

* `nn.Embedding`  
* `nn.RNN` (with `batch_first=True`)  
* `nn.Linear` output layer projecting to `vocab_size`

You must complete:

* The `__init__()` method  
* The `forward()` method

The forward method must return:

`logits of shape (B, T, V)`

Where:

* B \= batch size  
* T \= sequence length

* V \= vocabulary size

After implementation, report:

* Total number of model parameters  
* Your chosen hyperparameters:  
  * embedding dimension  
  * hidden dimension  
  * number of layers  
  * learning rate  
  * sequence length

**B3 – Training and Validation (30%)**

Objective: Train the model and evaluate validation perplexity.

Step 1 – Define Loss and Optimizer

You must:

* Use `nn.CrossEntropyLoss()`  
* Use `torch.optim.Adam`

Step 2 – Training Loop

In each training step:

1. Zero gradients  
2. Forward pass  
3. Reshape logits to `(B*T, V)`  
4. Reshape targets to `(B*T,)`  
5. Compute loss  
6. Backpropagate  
7. Clip gradients (recommended)  
8. Optimizer step

You must complete:

* `train_one_epoch()`  
* `evaluate_perplexity()`

Step 3 – Report Metrics

You must:

* Train for multiple epochs  
* Print training loss per epoch  
* Print validation perplexity per epoch  
* Include a plot of training loss

**B4 – Test Perplexity and Text Generation**

Objective: Evaluate your trained model and generate text.

Step 1 – Test Perplexity

Compute perplexity on the test set.

Report:

* Final test perplexity  
* Briefly comment:  
* Is it lower or higher than your n-gram model?  
* Why?

Step 2 – Text Generation

Complete the generation functions:

* `Sample_next_token`  
* `Generate_text`

Generation process:

1. Start with `<bos>`  
2. Feed tokens into model  
3. Take last timestep logits  
4. Sample next token  
5. Append and repeat  
6. Stop at `<eos>` or max length

Generate:

* 1 sample  
* At least 30 tokens each

Comment briefly:

* Grammaticality  
* Coherence  
* Repetition  
* Any long-range dependency behavior

## Deliverables

You must submit the following on Blackboard:

* **One GitHub repository** containing:  
  * All completed notebooks clearly stating the sections presented in the instructions  
  * All the answer to the questions on the instructions  
  * README with a report that summarizes all your answers and findings

###  **Submission Instructions**

1. Upload your completed work to a GitHub repository  
2. On **Blackboard**, submit:  
   * A link to your GitHub repository  
3. Add the instructor as a **collaborator** on your GitHub repository

**Late submissions may not be accepted, as this is an in-class lab.**

## Academic Integrity

All submitted work must be your own. You may use Generative AI tools but the final code needs to be written by you. I will check what percentage of your code was created by GenAI tools. Maximum permitted percentage is 5% for this assignment. All the content submitted must reflect your individual work unless explicitly stated otherwise.

