from transformers import T5Tokenizer, T5ForConditionalGeneration

class MyAIGC:
    def __init__(self):
        self.tokenizer = T5Tokenizer.from_pretrained("my_model")
        self.model = T5ForConditionalGeneration.from_pretrained("my_model")

    def generate(self, text):
        inputs = self.tokenizer(text, return_tensors="pt")
        outputs = self.model.generate(
            inputs["input_ids"],
            max_length=40,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            top_k=50
        )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
