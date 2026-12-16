# Bug Identification and Improvement: Text Generation Notebook

## Project context
The notebook uses Hugging Face Transformers to generate text with `facebook/opt-125m` and `distilgpt2`, and to tokenize text using GPT-2.

## Important note about the evidence
The uploaded notebook contains code cells but does not include recorded error messages or execution outputs. Therefore, this document does not claim that a particular runtime error occurred. Instead, it identifies a reproducibility and output-handling issue in the original code and demonstrates a practical improvement.

## Issue identified: output includes the original prompt

The original generation code is:

```python
out = gen(
    " who is javith ",
    max_new_tokens=100,
    do_sample=True
)

print(out[0]["generated_text"])
```

For the text-generation pipeline, the default behaviour generally returns the full text, including the input prompt and generated continuation. This can make it harder to inspect only the newly generated answer.

## Why this can be confusing
- The printed result may contain both the prompt and the continuation.
- A beginner may mistake the repeated prompt for part of the model's newly generated response.
- It is less convenient when the generated continuation needs to be displayed separately.

## Improved code

```python
prompt = "Explain generative AI in simple terms."

out = gen(
    prompt,
    max_new_tokens=100,
    do_sample=True,
    return_full_text=False
)

generated_answer = out[0]["generated_text"]
print(generated_answer)
```

## How the improvement helps
- `return_full_text=False` asks the pipeline to return the generated continuation rather than the full prompt-plus-continuation.
- Storing the prompt in a variable makes it easier to change and reuse.
- Storing the generated answer separately makes the code easier to read.

## Additional reliability checks

When running this notebook in a fresh environment:
1. Install the `transformers` library and a supported deep-learning backend such as PyTorch.
2. Ensure the computer has internet access when downloading the model for the first time.
3. Check that the selected model is available and that sufficient memory is available.
4. If generation fails, read the actual traceback before deciding on a fix.

## Learning outcome
I learned that code can run while still producing output that is confusing to interpret. Reviewing pipeline parameters and checking the expected output format can improve the clarity and usability of a Generative AI application.

*This is a code-review improvement, not a claim that the uploaded notebook recorded this error.*
