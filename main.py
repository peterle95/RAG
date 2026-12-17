from FlagEmbedding import BGEM3FlagModel

model = BGEM3FlagModel('BAAI/bge-m3',  se_fp16=True)

sentences = ["Hello, how are you?", "This is a test sentence for embedding generation.", 
             "FlagEmbedding is a powerful tool for generating embeddings."]

embeddings = model.encode(sentences)['dense_vecs']

print(embeddings)