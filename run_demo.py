from my_aigc import MyAIGC
from semantic_encoder import semantic_encode
from semantic_decoder import semantic_decode

agent = MyAIGC()

inputs = [
    "Hello, how are you?",
    "I am very happy today!",
    "This is really frustrating.",
    "Why did this happen?"
]

for text in inputs:
    raw = agent.generate(text)
    semantic = semantic_encode(raw)
    final = semantic_decode(semantic)

    print("\nUser Input:", text)
    print("AIGC Output:", raw)
    print("Semantic Packet:", semantic)
    print("Reconstructed:", final)
