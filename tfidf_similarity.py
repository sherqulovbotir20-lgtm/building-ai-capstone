"""Find the two most similar lines of a text with TF-IDF and L1 distance."""

import numpy as np

from manhattan_nearest_pair import nearest_pair, pairwise_manhattan

# Traditional nursery rhyme (public domain).
TEXT = """Humpty Dumpty sat on a wall
Humpty Dumpty had a great fall
all the king's horses and all the king's men
couldn't put Humpty together again"""


def tokenize(text):
    """Split text into non-empty lines of lowercase words."""
    return [line.lower().split() for line in text.splitlines() if line.strip()]


def tfidf_matrix(text):
    """Return (matrix, vocabulary); the vocabulary is built from the text."""
    documents = tokenize(text)
    vocabulary = list(dict.fromkeys(word for doc in documents for word in doc))
    tf = np.array([[doc.count(word) / len(doc) for word in vocabulary]
                   for doc in documents])
    document_frequency = np.sum(tf > 0, axis=0)
    idf = np.log10(len(documents) / document_frequency)
    return tf * idf, vocabulary


def most_similar_lines(text):
    """Return (i, j, distance) for the closest pair of lines."""
    matrix, _ = tfidf_matrix(text)
    i, j = nearest_pair(matrix)
    return i, j, float(pairwise_manhattan(matrix)[i, j])


def main():
    i, j, distance = most_similar_lines(TEXT)
    lines = [line for line in TEXT.splitlines() if line.strip()]
    print(f"Most similar lines: {i} and {j} (L1 distance = {distance:.3f})")
    print(f"  {i}: {lines[i]}")
    print(f"  {j}: {lines[j]}")


if __name__ == "__main__":
    main()
