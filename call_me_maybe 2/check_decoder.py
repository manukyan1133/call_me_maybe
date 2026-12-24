# import json
# import string
# import time

# import numpy as np

# from llm_sdk import Small_LLM_Model
# from src.decoder import (ChoiceState, NumberState, StringState, TokenTable,
#                          pick_token)
# from src.vocabulary import Vocabulary

# SIZE = 151936
# model = Small_LLM_Model()
# vocab = Vocabulary.from_file(model.get_path_to_vocab_file())
# start = time.time()
# table = TokenTable.build(vocab, SIZE)
# print(f"table built in {time.time() - start:.2f}s")

# wanted = [c for c in string.printable if c not in "\r\x0b\x0c"]
# print("missing single-character tokens:",
#       [c for c in wanted if c not in table.by_text])

# ids = model.encode("hello " * 300)[0].tolist()[:300]
# model.get_logits_from_input_ids(ids)  # warm-up
# start = time.time()
# model.get_logits_from_input_ids(ids)
# print(f"one forward pass over 300 tokens: {time.time() - start:.2f}s")

# names = ['fn_add_numbers"', 'fn_greet"', 'fn_get_square_root"']
# np.random.seed(0)
# bad = 0
# for run in range(200):
#     kind = run % 5
#     if kind == 0:
#         state = NumberState(allow_fraction=True, stop=",")
#     elif kind == 1:
#         state = NumberState(allow_fraction=False, stop="}")
#     elif kind == 2:
#         state = StringState()
#     elif kind == 3:
#         state = ChoiceState(targets=["true", "false"])
#     else:
#         state = ChoiceState(targets=names)
#     steps = 0
#     while not state.done and steps < 30:
#         logits = np.random.randn(SIZE).tolist()
#         token = pick_token(logits, state.allowed(table))
#         state.advance(vocab.texts[token], table)
#         steps += 1
#     cut = not state.done
#     tail = state.finish_text() if cut else ""
#     try:
#         if kind < 2:
#             text = state.text + (tail[:-1] if cut else "")
#             value = json.loads(text)
#             assert kind == 0 or isinstance(value, int)
#         elif kind == 2:
#             json.loads('"' + state.text + tail)
#         elif kind == 3:
#             assert json.loads(state.text + tail) in (True, False)
#         else:
#             assert (state.text + tail)[:-1] in [n[:-1] for n in names]
#     except Exception as error:
#         bad += 1
#         print("BAD", kind, repr(state.text), repr(tail), error)
# print(f"200 random runs, invalid results: {bad}")
