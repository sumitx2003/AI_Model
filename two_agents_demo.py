from my_aigc import MyAIGC
from semantic_encoder import semantic_encode
from semantic_decoder import semantic_decode

agentA = MyAIGC()
agentB = MyAIGC()

# Initial human seed
message = "Hello, how are you?"

print("Initial:", message)

for step in range(5):
    # Agent A
    rawA = agentA.generate(message)
    semA = semantic_encode(rawA)
    decodedA = semantic_decode(semA)

    print(f"\nAgent A says: {rawA}")
    print("A semantic:", semA)

    # Agent B
    rawB = agentB.generate(decodedA)
    semB = semantic_encode(rawB)
    decodedB = semantic_decode(semB)

    print(f"Agent B says: {rawB}")
    print("B semantic:", semB)

    message = decodedB
