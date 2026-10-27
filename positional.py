import torch
import torch.nn as nn
import math

# 1. Let's recreate the exact tensor you just made (6 words, 4 dimensions)
sequence_length = 6
embedding_dim = 4

# We'll use a blank canvas of zeros instead of random numbers right now 
# just so it's easier to see the positional encoding math working.
word_embeddings = torch.zeros(sequence_length, embedding_dim) 

# 2. Creating the Positional Encoding Matrix from scratch
pe = torch.zeros(sequence_length, embedding_dim)

# Create a list of positions (0, 1, 2, 3, 4, 5)
position = torch.arange(0, sequence_length, dtype=torch.float).unsqueeze(1)

# The math for the sine and cosine wave frequencies
div_term = torch.exp(torch.arange(0, embedding_dim, 2).float() * (-math.log(10000.0) / embedding_dim))

# Apply Sine to even columns (0, 2)
pe[:, 0::2] = torch.sin(position * div_term)

# Apply Cosine to odd columns (1, 3)
pe[:, 1::2] = torch.cos(position * div_term)

# 3. Add the Positional Encoding to our Word Embeddings!
final_embeddings = word_embeddings + pe

print("--- Positional Encoding Barcodes ---")
print(torch.round(pe * 100) / 100) # Rounding to 2 decimal places so it's readable

print("\nNotice how Row 0 (Position 0) is completely different from Row 5 (Position 5)!")