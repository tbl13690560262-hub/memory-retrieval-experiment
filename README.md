# Memory Retrieval Experiment

## 1. Project Overview

This project compares two memory retrieval methods:

- Keyword retrieval using Jaccard similarity.
- Semantic retrieval using a pretrained sentence embedding model.

The dataset contains 12 fictional memories and 12 queries, including 6 development queries and 6 test queries. Each query has one correct memory ID. This is a self-created toy dataset, not an independent benchmark. No data or retrieval settings were changed after inspecting the test results.

Both methods are evaluated using Hit@1 and Recall@3, separately for the development and test sets.

This project focuses only on memory retrieval and does not implement a complete RAG or LongPilot system.

## 2. Project Files

| File | Description | Related task |
| --- | --- | --- |
| `Task1.py` | Basic PyTorch experiment: cosine similarity, tensor shapes, normalization, and top-k retrieval. | Task 1 |
| `data_task3_4_5.py` | Creates and saves the dataset, implements both retrieval methods, and evaluates the results. | Tasks 3–5 |
| `task5_erroranalysis.py` | Analyzes retrieval errors and representative cases. | Task 5 |
| `dataset.json` | Fixed memories, queries, ground-truth labels, and data splits. | Task 3 |
| `predictions.csv` | Top-three retrieved IDs and scores for both methods (24 prediction records). | Task 5 |
| `requirements.txt` | Python dependencies and versions. | Task 6 |
| `README.md` | Project information, instructions for reproducing the experiment, and AI assistance disclosure. | Task 6 |

A separate short report discusses the six questions in Task 6, including the findings and limitations. The background reading for Task 2 includes [Sentence-BERT](https://arxiv.org/abs/1908.10084) and [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401).

## 3. Environment

The experiment was conducted using the following environment:

- Operating system: Windows
- Python: 3.11.18
- PyTorch: 2.15.0+cpu
- Transformers: 5.26.0
- Device: CPU

## 4. Retrieval Settings

### 4.1 Keyword Retrieval

- Tokenization: convert text to lowercase and split on whitespace using `lower().split()`, then create a set of words.
- Punctuation is not removed, and word forms are not changed.
- Similarity metric: Jaccard similarity (intersection size divided by union size).
- An empty union receives a score of zero.
- Memories are ranked by decreasing similarity, and ties are broken by memory ID in ascending order.

### 4.2 Semantic Retrieval

- Model name: `sentence-transformers/all-MiniLM-L6-v2` ([model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2))
- Model revision (recorded from local cache): `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- Tokenizer: `AutoTokenizer`
- Model loader: `AutoModel`
- Embedding dimension: 384
- Inference: CPU, `model.eval()` and `torch.no_grad()`

Tokenizer settings:

- `padding=True`
- `truncation=True`
- `max_length=256`
- `return_tensors="pt"`

Inputs exceeding 256 tokens are truncated. Mean pooling is applied using the attention mask to exclude padding tokens. The sentence embeddings are then L2-normalized before cosine similarity is calculated using matrix multiplication. Memories are ranked using `torch.topk`.

The script loads the model by its name rather than explicitly pinning a revision. The recorded revision above identifies the local model used for the original experiment.

## 5. How to Run

Open a terminal in the project directory and activate a Python 3.11 environment.

### Step 1: Install dependencies

```bash
python -m pip install -r requirements.txt
```

The pretrained model must be available locally or downloaded when it is first loaded.

### Step 2: Run the basic PyTorch experiment (Task 1)

```bash
python Task1.py
```

### Step 3: Run the retrieval experiment (Tasks 3–5)

```bash
python data_task3_4_5.py
```

This script writes `dataset.json`, evaluates both methods on the development and test sets, prints Hit@1 and Recall@3, and saves the retrieval results to `predictions.csv`. Running it again regenerates these output files.

### Step 4: Run the error analysis (Task 5)

```bash
python task5_erroranalysis.py
```

This script reads `predictions.csv` and `dataset.json` and analyzes retrieval errors. Notes on the three representative cases are included in the source code comments.

## 6. AI Assistance

I used ChatGPT throughout this project to help me understand the tasks, break them down into smaller steps, learn the relevant concepts, write and debug Python code, analyze experimental results, organize the task-based code comments, and draft and revise the report and README.

After completing the implementation, I reviewed the code and tested my understanding of the main concepts. I can now explain the basic principles of cosine similarity, Jaccard similarity, sentence embeddings, top-k retrieval, and evaluation metrics. I can also perform mean pooling calculations manually, discuss retrieval errors, and explain the limitations of the experiment.

However, I still rely on AI assistance for some implementation details, particularly tensor dimensions, broadcasting, `unsqueeze()`, `expand()`, attention-mask-aware mean pooling, and the use of `model.eval()` and `torch.no_grad()`. I also need further practice with some Python operations used in the evaluation and error analysis scripts.

I can explain the logic behind simple modifications, such as changing Top-3 retrieval to Top-2 or adding a distractor memory, but I have not yet independently implemented and verified all corresponding changes across the project.
