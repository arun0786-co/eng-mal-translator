# small dataset 
sentences = [
    "The sun rises ",
    "സൂര്യൻ ഉദിക്കുന്നു "
]

# dictionary to hold vocab 
# start with special tokens that we will use in our model 
vocab = {
    "<PAD>": 0,  # Used to fill space if a sentence is too short
    "<SOS>": 1,  # Start Of Sentence
    "<EOS>": 2,  # End Of Sentence
    "<UNK>": 3   # Unknown word (if a word isn't in our dictionary)
}

# looping through our sentences 
for sentence in sentences:
    words = sentence.split() 
    for word in words:
        if word not in vocab:
            vocab[word] = len(vocab) 

print("--- Our Custom Vocabulary Dictionary ---")
print(vocab)
print("\nTotal number of unique words:", len(vocab))