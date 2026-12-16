# AI-Generated Code: Text Generation and Tokenization with Hugging Face

## Objective
This notebook explores basic Generative AI workflows using the Hugging Face Transformers library. It demonstrates how to load a pre-trained text-generation model, generate text from a prompt, and inspect how a tokenizer converts text into token IDs.

## 1. Loading the text-generation pipeline

```python
from transformers import pipeline

gen = pipeline(
    "text-generation",
    model="facebook/opt-125m"
)
```

**What it does:**
- Imports the `pipeline` utility from Transformers.
- Creates a text-generation pipeline.
- Loads the pre-trained `facebook/opt-125m` model so it can generate continuations from text prompts.

## 2. Generating text from a prompt

```python
out = gen(
    " who is javith ",
    max_new_tokens=100,
    do_sample=True
)

print(out[0]["generated_text"])
```

**What it does:**
- Sends a text prompt to the model.
- `max_new_tokens=100` allows the model to generate up to 100 new tokens.
- `do_sample=True` enables sampling, so generation can vary rather than always choosing the most likely next token.
- Prints the generated text.

The model generates text based on patterns learned during training. It does not necessarily know personal facts about a person named in a prompt.

## 3. Trying an alternative model

```python
gentler_model = pipeline(
    "text-generation",
    model="distilgpt2"
)

out_alt = gentler_model(
    "The future of artificial intelligence is",
    max_new_tokens=50,
    do_sample=True
)

print(out_alt[0]["generated_text"])
```

**What it does:**
- Loads `distilgpt2` as an alternative text-generation model.
- Uses a different prompt and generates up to 50 new tokens.
- Makes it possible to explore how different models produce different continuations.

## 4. Tokenization with GPT-2

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")

text = "generative ai is amazing"
token_ids = tokenizer.encode(text)

print(tokenizer.convert_ids_to_tokens(token_ids))
```

**What it does:**
- Loads the GPT-2 tokenizer.
- Encodes a sentence into numerical token IDs.
- Converts those IDs back into readable token strings.

Tokenization is an important step because language models process numerical representations of text rather than ordinary sentences directly.

## Concepts learned
- Hugging Face Transformers pipeline
- Pre-trained language models
- Text generation
- Prompt-based generation
- Sampling during generation
- Tokenization and token IDs
- Using alternative models

## Learning outcome
I learned how to load and use pre-trained language models through the Transformers library. I also explored how prompts influence generated text and how tokenizers convert natural language into numerical representations that models can process.

## Scope and limitations
This notebook demonstrates introductory text generation and tokenization. It does not implement model fine-tuning, a question-answering workflow, or a complete chatbot. The notebook contains a Question Answering heading, but no QA pipeline implementation is shown.

*Documentation prepared from the uploaded Genai_foundations notebook.*
