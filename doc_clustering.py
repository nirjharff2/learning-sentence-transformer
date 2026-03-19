!pip install sentence-transformers

corpus = [
    "Rain is expected tomorrow.",
    "Stock prices are fluctuating a lot.",
    "Today is sunny and warm.",
    "A sunny day with clear skies.",
    "The weather is nice and bright today.",
    "Heavy rain is predicted for the weekend.",
    "The stock market is experiencing volatility.",
    "Tomorrow will bring more sunshine.",
    "A beautiful day to go for a walk.",
    "It's getting cloudy, might rain soon.",
    "I love sunny days at the beach.",
    "The forecast indicates possible thunderstorms.",
    "Investors are worried about market trends.",
    "It feels great to be outside on such a lovely day.",
    "There might be a chance of rain later.",
    "Prices are rising due to market instability.",
    "A perfect day for a picnic in the park.",
    "Don't forget your umbrella, just in case.",
    "The sun is shining, and it's quite warm.",
    "There will be sunny spells throughout the day.",
    "It's a good day for outdoor activities."
]


from sklearn.cluster import AgglomerativeClustering
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

em = model.encode(corpus, convert_to_tensor=True)
em_np = em.cpu().numpy()

em_np


cl_model = AgglomerativeClustering(n_clusters=3)
cl_label = cl_model.fit_predict(em_np)

cl_label

cl_sentences = {}
for sid, cid in enumerate(cl_label):
  if cid not in cl_sentences:
    cl_sentences[cid] = []
  cl_sentences[cid].append(corpus[sid])

cl_sentences
