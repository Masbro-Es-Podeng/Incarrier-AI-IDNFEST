# AI Service Maintenance Guide

## Baseline
The AI service's feature set is treated as completed by the product owner. Preserve the current implementation and external contract. This guide is for maintenance, verification, reliability, and targeted defect correction—not a feature rewrite.

## Service boundary
- Internal service called by BE only; no browser-facing auth or user ownership.
- Keep Pydantic contracts strict and versioned.
- Keep prompts, model/provider settings, rubric/question-bank versions, and evaluation provenance observable without logging secrets or unnecessary PII.

## Change policy
Before editing: reproduce the issue, identify affected endpoint/schema/prompt/service, inspect callers in BE, and add a regression test. Prefer the smallest compatible fix. Don't change scoring semantics, prompt instructions, rubric weights, question bank, supported locales, or test types without explicit product approval.

## Quality and safety checks
- Validate model output against schema and business bounds.
- Preserve evidence citations/quotes and distinguish absent evidence from incorrect answers.
- Treat model output and extracted content as untrusted input.
- Never fabricate evidence, metrics, progress, user history, or claims about performance.
- Keep internal API authentication mandatory in production; fail closed for missing required secrets/config.
- Do not return answer keys or internal grading tokens to FE.
- Make deterministic fallback behavior explicit and distinguish it from live model output.
- Keep realtime assessment provisional and separate from the final score-of-record flow.

## Integration handoff
If an endpoint works in the AI service but is not reachable in product flow, the likely work item is on BE: adapter, request mapping, authorization, persistence, retry/idempotency, or response mapping. Do not reimplement the feature in AI just to solve a BE integration gap.

## Testing
Run deterministic unit/contract tests first. Run provider-dependent integration tests separately and report credentials/network limitations. For schema changes, coordinate the corresponding BE client schema and contract tests.
