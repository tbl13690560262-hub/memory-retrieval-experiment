import torch
query=torch.tensor([1.0,2.0])
memories=torch.tensor([[1.0,3.0],
                      [2.0,4.0],
                      [3.0,1.0]])
result1=torch.dot(query,memories[0])
result2=torch.dot(query,memories[1])
result3=torch.dot(query,memories[2])
query_length=torch.norm(query)
memory1_length=torch.norm(memories[0])
memory2_length=torch.norm(memories[1])
memory3_length=torch.norm(memories[2])
cosine_similarity1=result1/(memory1_length*query_length)
cosine_similarity2=result2/(memory2_length*query_length)
cosine_similarity3=result3/(memory3_length*query_length)
print(cosine_similarity1)
print(cosine_similarity2)
print(cosine_similarity3)
import torch.nn.functional as F

query_normalized = F.normalize(query, dim=0)
memories_normalized = F.normalize(memories, dim=1)
similarities=query_normalized@memories_normalized.T
print(similarities)
print(query.shape)
print(memories.shape)
print(similarities.shape)
top1 = torch.topk(similarities, k=1)
top3 = torch.topk(similarities, k=3)

print(top1.indices)
print(top3.indices)