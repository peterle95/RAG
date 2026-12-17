from FlagEmbedding import BGEM3FlagModel
import numpy as np
import matplotlib.pyplot as plt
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


def plot_tsne_coordinates(coordinates, sentence_labels, query_label):
    """Display 2-D t-SNE coordinates in an interactive Matplotlib window."""
    if len(coordinates) != len(sentence_labels) + 1:
        raise ValueError("coordinates must contain one point per sentence plus the query")

    plt.figure(figsize=(10, 7))
    sentence_coordinates = coordinates[:-1]
    query_coordinates = coordinates[-1:]

    plt.scatter(
        sentence_coordinates[:, 0],
        sentence_coordinates[:, 1],
        c="tab:blue",
        label="Sentences",
    )
    plt.scatter(
        query_coordinates[:, 0],
        query_coordinates[:, 1],
        c="tab:red",
        s=100,
        marker="*",
        label="Query",
    )

    for (x, y), label in zip(sentence_coordinates, sentence_labels):
        plt.annotate(label, (x, y), fontsize=9)

    query_x, query_y = query_coordinates[0]
    plt.annotate(query_label, (query_x, query_y), fontsize=9, fontweight="bold")

    plt.legend()

    plt.title("Visualizzazione degli Embeddings con t-SNE")
    plt.xlabel("Dimensione 1")
    plt.ylabel("Dimensione 2")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def save_results(embeddings, similarities, tsne_coordinates, query_scores):
    """Save NumPy arrays used by the query and visualization."""
    np.save("embeddings.npy", embeddings)
    np.save("cosine_similarity.npy", similarities)
    np.save("tsne_coordinates.npy", tsne_coordinates)
    np.save("query_scores.npy", query_scores)


if __name__ == "__main__":
    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)

    query = "How does text embedding work?"

    sentences = [
        "Hello, how are you?",
        "This is a test sentence for embedding generation.",
        "FlagEmbedding is a powerful tool for generating embeddings.",
        "Embeddings can be used in various NLP tasks such as semantic search and clustering.",
    ]

    embeddings = model.encode(sentences + [query])["dense_vecs"]
    document_embeddings = embeddings[:-1]
    query_embedding = embeddings[-1:]

    similarities = cosine_similarity_matrix(embeddings)
    query_scores = cosine_similarity_matrix(
        np.vstack([document_embeddings, query_embedding])
    )[-1, :-1]
    ranking = sorted(
        zip(sentences, query_scores),
        key=lambda item: item[1],
        reverse=True,
    )

    tsne_coordinates = reduce_embeddings_with_tsne(embeddings)

    print("Embeddings:")
    print(embeddings)
    print("\nCosine similarity matrix:")
    print(similarities)
    print("\nSentence coordinates (t-SNE):")
    for sentence, coordinates in zip(sentences + [query], tsne_coordinates):
        print(f"{sentence}: {coordinates}")

    print("\nCosine similarity ranking:")
    for sentence, score in ranking:
        print(f"{score:.4f}  {sentence}")

    save_results(
        embeddings,
        similarities,
        tsne_coordinates,
        np.asarray(query_scores),
    )
    print(
        "\nSaved: embeddings.npy, cosine_similarity.npy, "
        "tsne_coordinates.npy, query_scores.npy"
    )

    plot_tsne_coordinates(tsne_coordinates, sentences, query)