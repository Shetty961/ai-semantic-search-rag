
import ollama
import numpy as np

# Our input text
texts = [
    "I love playing cricket",
    "Cricket is my favourite sport",
    "I enjoy learning Python programming"
    "Python is a programming language"
]
embeddings = []
for text in texts:

    # Generate embedding
    response = ollama.embed(
        model="nomic-embed-text",
        input=text
    )

    # Extract vector
    embedding = response["embeddings"][0]
    embeddings.append(embedding)

    # Display results
    print("Original Text:", text)

    print("Embedding Dimensions:", len(embedding))

    print("First 10 Values:", embedding[:10])

# Convert list into NumPy array
embeddings = np.array(embeddings)

print("Embedding Shape:", embeddings.shape)


# Step 2: Cosine Similarity function
def cosine_similarity(a, b):

    similarity = np.dot(a, b) / (
        np.linalg.norm(a) *
        np.linalg.norm(b)
    )

    return similarity


# Step 3: Compare sentences
print("\nCosine Similarity Results:\n")

for i in range(len(texts)):

    for j in range(i + 1, len(texts)):

        score = cosine_similarity(
            embeddings[i],
            embeddings[j]
        )

        print(f"Sentence {i+1} vs Sentence {j+1}")
        print(f"Similarity: {score:.4f}")

        print()

