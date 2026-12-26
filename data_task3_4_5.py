#Task 3: Create a Small Retrieval Dataset
# This is a self-created toy dataset, not an independent benchmark.
# I did not adjust the data or retrieval methods after inspecting test results.
import csv
import json
memories={"M01":"Alex prefers drinking tea in the morning.",
          "M02":"Emma prefers drinking coffee in the morning.",
          "M03":"Alex studies Python every evening",
          "M04": "Emma studies C++ every evening.",
          "M05": "Alex enjoys jogging at sunrise.",
          "M06":"Emma enjoys swimming after work.",
          "M07":"Alex plans to visit Japan next summer.",
          "M08":"Emma plans to visit Italy next summer.",
          "M09":"Alex is allergic to peanuts.",
          "M10":"Emma is allergic to seafood.",
          "M11":"Alex keeps important documents in a blue folder.",
          "M12":"Emma keeps important documents in a red folder."
          }
dev_queries = [
    {
        "query": "What does Alex drink in the morning?",
        "ground_truth": "M01"
    },
    {
        "query": "What programming language does Emma study every evening?",
        "ground_truth": "M04"
    },
    {
        "query": "What physical activity does Alex enjoy at daybreak?",
        "ground_truth": "M05"
    },
    {
        "query": "Which country is Emma planning to travel to?",
        "ground_truth": "M08"
    },
    {
        "query": "Which food must Alex avoid because of an allergy?",
        "ground_truth": "M09"
    },
    {
        "query": "What color is Emma's folder for important documents?",
        "ground_truth": "M12"
    }
]
test_queries = [
    {
        "query": "What does Emma drink in the morning?",
        "ground_truth": "M02"
    },
    {
        "query": "What programming language does Alex study every evening?",
        "ground_truth": "M03"
    },
    {
        "query": "What physical activity does Emma enjoy after finishing her job?",
        "ground_truth": "M06"
    },
    {
        "query": "Which country is Alex planning to travel to?",
        "ground_truth": "M07"
    },
    {
        "query": "Which food must Emma avoid because of an allergy?",
        "ground_truth": "M10"
    },
    {
        "query": "What color is Alex's folder for important documents?",
        "ground_truth": "M11"
    }
]
dataset = {
    "memories": memories,
    "dev_queries": dev_queries,
    "test_queries": test_queries
}

with open("dataset.json", "w", encoding="utf-8") as f:
    json.dump(dataset, f, indent=4)
#Task 4.1: Keyword-Based Retrieval
def keyword_retrieval(query, memories):
    
    query_set=set(query.lower().split())
    results=[]
    for memory_id, memory in memories.items():
        memory_set = set(memory.lower().split())
        insertion=query_set & memory_set
        union=query_set | memory_set
        if len(union)==0:
            score=0
        else:
            score=len(insertion)/len(union)
        results.append((memory_id,score))


    results = sorted(results, key=lambda x: (-x[1], x[0]))
    return results
#Task 4.2: Semantic Retrieval
# Understanding note: I understand the overall retrieval process and can
# calculate masked mean pooling by hand. I still need assistance with
# tensor dimensions, unsqueeze(), expand(), broadcasting, and explaining
# model.eval() and torch.no_grad() independently.
from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F
def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]

    input_mask_expanded = attention_mask.unsqueeze(-1).expand(
        token_embeddings.size()
    ).float()

    return torch.sum(
        token_embeddings * input_mask_expanded, 1
    ) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)


model_name = "sentence-transformers/all-MiniLM-L6-v2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name).to("cpu")
model.eval()

def semantic_retrieval(query, memories):
    memory_id = list(memories.keys())
    memory = list(memories.values())

    sentences = [query] + memory

    # Inputs exceeding 256 tokens are truncated.
    encoded_input = tokenizer(
        sentences,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt"
    )

    # Compute token embeddings
    with torch.no_grad():
        model_output = model(**encoded_input)

    # Perform pooling
    sentence_embeddings = mean_pooling(
        model_output, encoded_input["attention_mask"]
    )

    # Normalize embeddings
    sentence_embeddings = F.normalize(
        sentence_embeddings, p=2, dim=1
    )

    print("input_ids:", encoded_input["input_ids"].shape)
    print("attention_mask:", encoded_input["attention_mask"].shape)
    print("Token embeddings:", model_output[0].shape)
    print("Sentence embeddings:", sentence_embeddings.shape)
    # Separate query and memory embeddings
    query_embedding = sentence_embeddings[0]
    memory_embeddings = sentence_embeddings[1:]

    # Calculate similarity scores
    scores = query_embedding @ memory_embeddings.T
    values, indices = torch.topk(scores, k=len(memories))
    results = []

    for i, score in zip(indices, values):
        results.append((memory_id[i.item()], score.item()))

    return results
query = dev_queries[0]["query"]
#Task 4.3: Check Both Retrieval Methods

print(semantic_retrieval(query, memories))
print(keyword_retrieval(query, memories))
#Task 5: Single-Query Verification
# Hand check for dev1 using the saved keyword retrieval results:
# Ground truth = M01; top three = [M01, M02, M11].
# The correct memory is first, so Hit@1 = 1.
# It is also in the top three, so Recall@3 = 1.
query = dev_queries[0]["query"]
ground_truth = dev_queries[0]["ground_truth"]

results = keyword_retrieval(query, memories)
top3 = results[:3]
predicted_ids = []

for memory_id, score in top3:
    predicted_ids.append(memory_id)
if predicted_ids[0] == ground_truth:
    hit1 = 1
else:
    hit1 = 0
if ground_truth in predicted_ids:
    recall3 = 1
else:
    recall3 = 0
print("Ground truth:", ground_truth)
print("Top 3:", predicted_ids)
print("Hit@1:", hit1)
print("Recall@3:", recall3)
#Task 5: Compare Methods on Development and Test Sets
predictions = []

def evaluate(queries, memories, retrieval_func, split, method):
    hit1_count = 0
    recall3_count = 0 
    for i, item in enumerate(queries, start=1):
        query_id = split + str(i)
        query = item["query"]
        ground_truth = item["ground_truth"]

        results = retrieval_func(query, memories)
        top3 = results[:3]
        predictions.append({
            "query_id": query_id,
            "split": split,
            "method": method,
            "correct_memory_id": ground_truth,
            "top1_id": top3[0][0],
            "top1_score": top3[0][1],
            "top2_id": top3[1][0],
            "top2_score": top3[1][1],
            "top3_id": top3[2][0],
            "top3_score": top3[2][1]
        })

        predicted_ids = []

        for memory_id, score in top3:
            predicted_ids.append(memory_id)
        if predicted_ids[0] == ground_truth:
            hit1_count += 1

        if ground_truth in predicted_ids:
            recall3_count += 1
        total = len(queries)

    print("Hit@1:", hit1_count, "/", total, "=", hit1_count / total)
    print("Recall@3:", recall3_count, "/", total, "=", recall3_count / total)
print("Keyword - Dev")
evaluate(dev_queries, memories, keyword_retrieval, "dev", "keyword")

print("Semantic - Dev")
evaluate(dev_queries, memories, semantic_retrieval, "dev", "semantic")

print("Keyword - Test")
evaluate(test_queries, memories, keyword_retrieval, "test", "keyword")

print("Semantic - Test")
evaluate(test_queries, memories, semantic_retrieval, "test", "semantic")
#Task 5: Save Predictions
with open("predictions.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=predictions[0].keys())
    writer.writeheader()
    writer.writerows(predictions)
print(len(predictions))
print(predictions[0])