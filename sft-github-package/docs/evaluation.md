# Evaluation Guide

The SFT result should be evaluated by agent behavior, not only by training loss.

## Suggested Metrics

- Tool selection accuracy: whether the model selects the correct function.
- Argument extraction accuracy: whether fields such as city, date, origin, destination, and hotel requirements are correct.
- Tool-call format validity: whether the output can be parsed by the function-calling runtime.
- Final answer usefulness: whether the final response correctly summarizes tool results for the user.
- Refusal and clarification behavior: whether the model asks for missing critical information and refuses unrelated tasks when required.

## Baseline Comparison

Prepare the same evaluation set for both the base model and the SFT model.

Recommended table:

| Case Type | Base Model | SFT Model |
| --- | --- | --- |
| Travel guide search | Often answers directly without retrieval | Calls travel guide search when needed |
| Route query | May miss origin or destination | Calls route tool with structured arguments |
| Hotel recommendation | May stop after hotel list | Calls hotel recommendation and review tools |
| Tool result summary | May copy raw JSON | Produces a user-facing answer |

## Minimal Eval Set

Use at least 50 to 100 held-out cases covering:

- Destination recommendation
- Weather query
- Route query
- Hotel recommendation
- Hotel review query
- Missing information clarification
- Non-travel refusal

Keep the eval set outside the training data.
