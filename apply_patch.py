import os

path = r"d:\OmniHermit\engines\llm_engine.py"
with open(path, "r", encoding="utf-8") as f:
    content = f.read()

# Patch 1: Transformers - collect special tokens
old1 = """        eos_token_id = self._hf_tokenizer.eos_token_id
        pad_token_id = self._hf_tokenizer.pad_token_id or eos_token_id

        gen_kwargs = {"""
new1 = """        eos_token_id = self._hf_tokenizer.eos_token_id
        pad_token_id = self._hf_tokenizer.pad_token_id or eos_token_id

        eos_token_ids = {self._hf_tokenizer.eos_token_id}
        for token_str in ["</im_start>", "</im_end>", "<|end_of_turn|>", "</assistant>"]:
            tid = self._hf_tokenizer.convert_tokens_to_ids(token_str)
            if isinstance(tid, int) and tid != self._hf_tokenizer.unk_token_id:
                eos_token_ids.add(tid)

        gen_kwargs = {"""