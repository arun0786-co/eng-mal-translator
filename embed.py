import torch
import torch.nn as nn

# 1. The padded sequences you just generated!
english_ids = [1, 4, 5, 6, 2, 0]

# 2. Convert the regular Python list into a PyTorch "Spreadsheet" (Tensor)
english_tensor = torch.tensor(english_ids)

# 3. Setting up our Embedding "Lego Block"
# Our dictionary had 9 items total (IDs 0 through 8)
vocab_size = 9 

# We will represent every single word using a list of 4 floating-point numbers
embedding_dim = 4 

# Grab the Embedding tool from the nn drawer
embedding_layer = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim)

# 4. The Magic: Pass our sentence of IDs through the embedding layer
english_embedded = embedding_layer(english_tensor)

print("--- Original Integer IDs ---")
print(english_tensor)

print("\n--- New Word Embeddings ---")
print(english_embedded)

print("\n--- The Shape of our Data ---")
print(f"Shape: {english_embedded.shape} -> (Words in sentence, Numbers per word)")