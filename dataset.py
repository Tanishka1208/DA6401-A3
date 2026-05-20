from collections import Counter
from typing import Iterable, List, Sequence, Tuple

import spacy
import torch
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


class Vocabulary:
    """Minimal vocabulary with the torchtext-style methods used in training."""

    def __init__(
        self,
        token_counter: Counter,
        specials: Sequence[str],
        min_freq: int = 2,
    ) -> None:
        self.itos = list(specials)
        self.stoi = {token: idx for idx, token in enumerate(self.itos)}

        for token, freq in token_counter.most_common():
            if freq >= min_freq and token not in self.stoi:
                self.stoi[token] = len(self.itos)
                self.itos.append(token)

        self.default_index = self.stoi["<unk>"]

    def __len__(self) -> int:
        return len(self.itos)

    def __getitem__(self, token: str) -> int:
        return self.stoi.get(token, self.default_index)

    def lookup_token(self, index: int) -> str:
        return self.itos[index]

    def lookup_indices(self, tokens: Iterable[str]) -> List[int]:
        return [self[token] for token in tokens]

    def get_stoi(self) -> dict:
        return self.stoi


class Multi30kDataset(Dataset):
    specials = ("<unk>", "<pad>", "<sos>", "<eos>")
    unk_idx = 0
    pad_idx = 1
    sos_idx = 2
    eos_idx = 3

    def __init__(self, split='train'):
        """
        Loads the Multi30k dataset and prepares tokenizers.
        """
        self.split = self._normalise_split(split)
        # Load dataset from Hugging Face
        # https://huggingface.co/datasets/bentrevett/multi30k
        self.dataset = load_dataset("bentrevett/multi30k", split=self.split)
        self.tokenizer_de = self._load_spacy_tokenizer("de_core_news_sm", "de")
        self.tokenizer_en = self._load_spacy_tokenizer("en_core_web_sm", "en")
        self.src_vocab, self.tgt_vocab = self.build_vocab()
        self.data = self.process_data()

    @staticmethod
    def _normalise_split(split: str) -> str:
        split_aliases = {
            "val": "validation",
            "valid": "validation",
            "dev": "validation",
        }
        return split_aliases.get(split, split)

    @staticmethod
    def _load_spacy_tokenizer(model_name: str, language: str):
        try:
            return spacy.load(model_name)
        except OSError:
            return spacy.blank(language)

    @staticmethod
    def _get_text(example: dict, language: str) -> str:
        if language in example:
            return example[language]
        if "translation" in example:
            return example["translation"][language]
        raise KeyError(f"Could not find '{language}' text in dataset example.")

    def _tokenize_de(self, text: str) -> List[str]:
        return [token.text.lower() for token in self.tokenizer_de(text)]

    def _tokenize_en(self, text: str) -> List[str]:
        return [token.text.lower() for token in self.tokenizer_en(text)]

    def build_vocab(self):
        """
        Builds the vocabulary mapping for src (de) and tgt (en), including:
        <unk>, <pad>, <sos>, <eos>
        """
        vocab_split = self.dataset
        if self.split != "train":
            vocab_split = load_dataset("bentrevett/multi30k", split="train")

        src_counter = Counter()
        tgt_counter = Counter()
        for example in vocab_split:
            src_counter.update(self._tokenize_de(self._get_text(example, "de")))
            tgt_counter.update(self._tokenize_en(self._get_text(example, "en")))

        src_vocab = Vocabulary(src_counter, specials=self.specials)
        tgt_vocab = Vocabulary(tgt_counter, specials=self.specials)
        return src_vocab, tgt_vocab

    def process_data(self):
        """
        Convert English and German sentences into integer token lists using
        spacy and the defined vocabulary. 
        """
        processed_examples = []
        for example in self.dataset:
            src_tokens = self._tokenize_de(self._get_text(example, "de"))
            tgt_tokens = self._tokenize_en(self._get_text(example, "en"))

            src_indices = (
                [self.sos_idx]
                + self.src_vocab.lookup_indices(src_tokens)
                + [self.eos_idx]
            )
            tgt_indices = (
                [self.sos_idx]
                + self.tgt_vocab.lookup_indices(tgt_tokens)
                + [self.eos_idx]
            )
            processed_examples.append((src_indices, tgt_indices))

        return processed_examples

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        src, tgt = self.data[index]
        return torch.tensor(src, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)

    def collate_fn(self, batch):
        src_batch, tgt_batch = zip(*batch)
        src_batch = pad_sequence(
            src_batch,
            batch_first=True,
            padding_value=self.pad_idx,
        )
        tgt_batch = pad_sequence(
            tgt_batch,
            batch_first=True,
            padding_value=self.pad_idx,
        )
        return src_batch, tgt_batch
