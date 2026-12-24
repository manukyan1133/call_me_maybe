import json
from llm_sdk import Small_LLM_Model

model = Small_LLM_Model()
with open(model.get_path_to_vocab_file(), encoding="utf-8") as file:
    vocab = json.load(file)
print("entries in vocab.json:", len(vocab), "| logits per call: 151936")
for text in ["What", " sum", " 2", "2", "23", "{", '"', ".", "-", "true",
             " hello world", "\n"]:
    ids = model.encode(text)[0].tolist()
    print(repr(text), "->", ids, [model.decode([i]) for i in ids])
print([token for token in list(vocab)[:6]])
