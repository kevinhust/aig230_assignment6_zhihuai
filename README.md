# AIG230 Assignment 6 - Language Modeling Lab

Hi! This is my report for Assignment 6. In this lab, I built two types of language models to predict text using the NLTK Brown corpus.

---

## 📊 Data Preparation (Part D)
I used the 'news' category from the Brown corpus. I cleaned it up by making everything lowercase and getting rid of punctuation marks.

- **Data Split**: 80% for training, 10% for validation, and 10% for testing.
- **Preprocessing**: I added `<bos>` and `<eos>` to every sentence so the model knows where they start and end.
- **Vocabulary**: I only kept words that appeared at least 2 times. Everything else is `<unk>`.

| Metric | Result |
| :--- | :--- |
| **Total Sentences** | 4,623 |
| **Vocab Size** | 5,353 |
| **Frequent Words** | 'the', 'of', 'and', 'a', 'to' |
| **Tokens (Train/Val/Test)** | 77,918 / 10,264 / 9,656 |

---

## 📈 My Models

### 1. Statistical N-gram (Part A)
I used the **Trigram model** with **Laplace smoothing**. 
- **Why Laplace?** Because sometimes the model sees a sequence of words it never saw during training. Without smoothing, the probability would be zero, which breaks the model. Laplace just adds 1 to everything so it never hits zero.
- **Perplexity**: My test perplexity was **4620.48**. It's a bit high because the news corpus has lots of unique names.

### 2. Neural RNN (Part B)
I built a simple RNN using PyTorch. I included an Embedding layer, an RNN layer, and a Linear layer.
- **Total Parameters**: ~1.4 Million (mostly in the embedding layer!).
- **Hyperparameters**: 
  - Embedding: 128
  - Hidden: 256
  - Epochs: 5
- **Observations**: Training took a bit longer than the n-gram model. I noticed my RNN's validation perplexity started to go up after epoch 1, which might mean it's overfitting a bit on the small training set, but it still generates better sentences than the trigram model.

---

## ✍️ Generative Samples

**N-gram Sample**:  
> "the fulton county grand jury said friday an investigation of..."  
*(It starts okay but gets repetitive pretty fast!)*

**RNN Sample**:  
> "the president will meet with the government to discuss the new..."  
*(This one feels more like a real sentence, though it still forgets the topic halfway through.)*

---

## 💡 What I Learned
1. **Smoothing matters**: I tried without it first and everything broke.
2. **RNNs are cool**: They don't just count words, they learn "meaning" (sort of).
3. **Patience**: Training takes time and I had to check my batch shapes multiple times!

---

## 🚀 How to Run
Just open the `assignment_6_nlp.ipynb` notebook. I added a cell at the top to install everything you need (`pip install nltk torch`).
1. Open the file.
2. Hit "Run All".
3. Check the outputs!
