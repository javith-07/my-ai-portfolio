# Code Comparison: Original vs Improved Text Generation

## Objective
Compare the text-generation code in my Hugging Face notebook with a clearer version that separates the prompt from the generated continuation and makes the generation settings explicit.

## 1. Original code from the notebook

```python
from transformers import pipeline

gen = pipeline(
    "text-generation",
    model="facebook/opt-125m"
)

out = gen(
    " who is javith ",
    max_new_tokens=100,
    do_sample=True
)

print(out[0]["generated_text"])
```

### Observations
- The pipeline and model are loaded directly.
- The prompt is written inside the generation call.
- Sampling is enabled.
- The default output includes the input prompt along with the generated continuation.

## 2. Improved version

```python
from transformers import pipeline

# Load the pre-trained language model
generator = pipeline(
    task="text-generation",
    model="facebook/opt-125m"
)

# Keep the input prompt separate
prompt = "Explain how generative AI works."

# Generate a continuation
results = generator(
    prompt,
    max_new_tokens=100,
    do_sample=True,
    return_full_text=False
)

# Extract and display the generated text
generated_text = results[0]["generated_text"]
print("Generated response:")
print(generated_text)
```

## 3. Comparison

| Area | Original code | Improved code |
|---|---|---|
| Pipeline task | Positional argument | Explicit `task` parameter |
| Model variable | `gen` | `generator` |
| Prompt | Written inside function call | Stored in `prompt` |
| Generation length | 100 new tokens | 100 new tokens |
| Sampling | Enabled | Enabled |
| Output handling | Full text by default | Generated continuation only |
| Readability | Basic | Clearer variable names and comments |

## 4. Why the improved version is better
- Separating the prompt makes it easier to test different inputs.
- Descriptive variable names make the code easier to understand.
- `return_full_text=False` makes the output easier to inspect when only the continuation is needed.
- Comments explain the purpose of each stage.

## 5. What remains unchanged
Both versions use the same pre-trained model and the same maximum number of new tokens. The improved version does not train a new model or guarantee more accurate answers. It improves code clarity and output handling.

## Learning outcome
I learned how small changes in code organisation and pipeline parameters can improve readability and usability. Comparing the original and improved implementations also helped me understand the text-generation workflow more clearly.

*The original code is based on the uploaded notebook. The improved code is a suggested revision.*
