import tiktoken


class BPETokenizer:

    def __init__(self):

        self.tokenizer = tiktoken.get_encoding("r50k_base")

        self.pad_id = self.tokenizer.n_vocab
        self.bos_id = self.pad_id + 1
        self.eos_id = self.pad_id + 2

        self.vocab_size = self.tokenizer.n_vocab + 3

    def encode(self, text):

        tokens = self.tokenizer.encode_ordinary(text)

        return [self.bos_id] + tokens + [self.eos_id]

    def decode(self, tokens):

        tokens = [
            token for token in tokens
            if token not in [
                self.pad_id,
                self.bos_id,
                self.eos_id
            ]
        ]

        return self.tokenizer.decode(tokens)