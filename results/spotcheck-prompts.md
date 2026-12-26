# Quality spot-check prompts (run after weights download)

Purpose: quick sanity checks on Neutrino-2 output quality — not a benchmark,
just qualitative evidence for the write-up. Run via `fermion generate` or the
OpenAI-compatible API, with default effort (medium).

1. Cognitive-reflection trap (tests whether reasoning overrides intuition):
   "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the
   ball. How much does the ball cost?"  → expected: $0.05 (not $0.10)

2. Classic inattentional reasoning:
   "If it takes 5 machines 5 minutes to make 5 widgets, how long would it
   take 100 machines to make 100 widgets?"  → expected: 5 minutes

3. Code:
   "Write a Python function fibonacci(n) that returns the nth Fibonacci
   number, iteratively, handling n=0."  → check correctness + edge case

4. Constraint following:
   "Write exactly three sentences about the moon. Each sentence must begin
   with a different vowel."  → check format compliance

Record for each: pass/fail, whether the thinking trace was visible/sensible,
time to first token, any surprises.