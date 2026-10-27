# 1. Use the vocabulary dictionary we built in the last step
vocab = {
    "<PAD>": 0,
    "<SOS>": 1,
    "<EOS>": 2,
    "<UNK>": 3,
    "The": 4,
    "sun": 5,
    "rises": 6,
    "സൂര്യൻ": 7,
    "ഉദിക്കുന്നു": 8
}

# 2. Let's take two sentences of completely different lengths
english_sentence = "The sun rises"      # 3 words
malayalam_sentence = "സൂര്യൻ ഉദിക്കുന്നു"  # 2 words

# 3. Set a fixed maximum length for our sequences
MAX_LEN = 6

def process_sentence(sentence, vocabulary, max_length):
    # Step A: Split sentence into words and map them to their IDs
    # If a word isn't in our dictionary, default to the <UNK> ID (3)
    ids = [vocabulary.get(word, 3) for word in sentence.split()]
    
    # Step B: Add Start (<SOS>) and End (<EOS>) markers
    final_ids = [vocabulary["<SOS>"]] + ids + [vocabulary["<EOS>"]]
    
    # Step C: Padding or Truncating
    # If the sentence is too short, add <PAD> (0) until it hits max_length
    if len(final_ids) < max_length:
        padding_needed = max_length - len(final_ids)
        final_ids = final_ids + [vocabulary["<PAD>"]] * padding_needed
    # If the sentence is somehow too long, cut it off to fit max_length
    else:
        final_ids = final_ids[:max_length]
        
    return final_ids

# Run our sentences through the pipeline
padded_english = process_sentence(english_sentence, vocab, MAX_LEN)
padded_malayalam = process_sentence(malayalam_sentence, vocab, MAX_LEN)

print("--- Padded Token ID Sequences ---")
print(f"English Vector:   {padded_english}  (Length: {len(padded_english)})")
print(f"Malayalam Vector: {padded_malayalam}  (Length: {len(padded_malayalam)})")