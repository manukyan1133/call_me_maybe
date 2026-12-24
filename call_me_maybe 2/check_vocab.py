import random
from llm_sdk import Small_LLM_Model
from src.vocabulary import Vocabulary

model = Small_LLM_Model()
vocab = Vocabulary.from_file(model.get_path_to_vocab_file())
expected = {3838: "What", 2629: " sum", 220: " ", 17: "2", 18: "3",
            90: "{", 1: '"', 13: ".", 12: "-", 1866: "true",
            23811: " hello", 1879: " world", 198: "\n"}
wrong = {i: vocab.texts.get(i) for i, t in expected.items()
         if vocab.texts.get(i) != t}
print("kept", len(vocab.texts), "of 151643 | wrong:", wrong)
random.seed(0)
sample = random.sample(sorted(vocab.texts), 2000)
diff = [i for i in sample if model.decode([i]) != vocab.texts[i]]
print("differ from model.decode:", len(diff), diff[:5])
