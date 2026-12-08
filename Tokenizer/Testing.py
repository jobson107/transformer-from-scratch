from Tokenizer.BPE import BPETokenizer


tokenizer = BPETokenizer()

sentences = [
    "I love programming",
    "Ich liebe Programmierung",
    "Guten Morgen",
    "Hello world"
]

for sentence in sentences:

    encoded = tokenizer.encode(sentence)

    decoded = tokenizer.decode(encoded)

    print("Original:", sentence)
    print("Token IDs:", encoded)
    print("Decoded:", decoded)
    print()

    assert sentence == decoded

print("Vocabulary size:", tokenizer.vocab_size)

print("All tests passed!")