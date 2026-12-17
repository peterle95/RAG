from FlagEmbedding import BGEM3FlagModel
import numpy as np
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity


def cosine_similarity_matrix(embeddings):
    """Return pairwise cosine similarities for a 2-D embedding array."""
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be a 2-D array")
    return cosine_similarity(embeddings)


def reduce_embeddings_with_tsne(embeddings):
    """Reduce embeddings to two dimensions with t-SNE."""
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be a 2-D array")

    if len(embeddings) == 1:
        return np.zeros((1, 2), dtype=float)

    perplexity = min(30, len(embeddings) - 1)
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=42,
    )
    return tsne.fit_transform(embeddings)


if __name__ == "__main__":
    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)

    sentences = [
        "Hello, how are you?",
        "This is a test sentence for embedding generation.",
        "FlagEmbedding is a powerful tool for generating embeddings.",
    ]

    embeddings = model.encode(sentences)["dense_vecs"]
    similarities = cosine_similarity_matrix(embeddings)
    tsne_coordinates = reduce_embeddings_with_tsne(embeddings)

    print("Embeddings:")
    print(embeddings)
    print("\nCosine similarity matrix:")
    print(similarities)
    print("\nSentence coordinates (t-SNE):")
    for sentence, coordinates in zip(sentences, tsne_coordinates):
        print(f"{sentence}: {coordinates}")