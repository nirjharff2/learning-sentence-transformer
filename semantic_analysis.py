!pip install sentence-transformers

from sentence_transformers import SentenceTransformer, util
import numpy as np

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

sentences = ["I am good at writing",
             "Cows eat grass usually.",
             "They are usually with the tribe of east.",
             "He is gonna write a book."]
em = model.encode(sentences)
em.shape

s1 = util.cos_sim(em[0], em[1])
s2 = util.cos_sim(em[0], em[2])
s3 = util.cos_sim(em[0], em[3])

s1.item(), s2.item(), s3.item()


q = "Ricky is from east"
qem = model.encode(q)

sim = util.cos_sim(qem, em)[0]

top_k = 4
ind = np.argsort(-sim)[:top_k]

for i in ind:
  print(f"{sentences[i]} = {sim[i].item()}")
