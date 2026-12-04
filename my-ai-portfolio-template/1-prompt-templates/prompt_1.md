
# Prompt 01: structure of a prompt

**Task:** text generation

## Weak prompt (before)
```
explain photosynthesis
```

## Improved prompt (after)
```
ROLE: you are a biology teacher
TASK: explain Photosynthesis to class 8 student
CONTEXT: the student is having examination 
INSTRUCTIONS / CONSTRAINTS: respond in 5 bullet point, under 100 words, with one real life example
```

## Scores (1 to 5)
| Tool | Version | Relevance | Format | Tone | Accuracy |
|------|---------|-----------|--------|------|----------|
| ChatGPT | before | 5 |4  | 3 |4 |
| ChatGPT | after | 5 | 5 | 4 | 5 |
| Gemini | before |  |  |  |  |
| Gemini | after |  |  |  |  |
| Claude | before |  |  |  |  |
| Claude | after |  |  |  |  |
| Copilot | before |  |  |  |  |
| Copilot | after |  |  |  |  |

## Failure observed
before prompt engineering model dumped huge response 
## Change made
, we structured prompt with role task , context and instruction
## Result after change
Improved
## Honest conclusion
good
