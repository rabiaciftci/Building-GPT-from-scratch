# Assignment 2 — n-gram Language Models on BPE Tokens

## Contribution Statement

| Name | Student number | Tasks | Share |
|------|----------------|-------|-------|
| Bicem Degirmenci |1018976| Code review, verification of data split and PP_char results, report contribution | 25% |
| Rabia Ciftci |1020861| Writing and running the code, BPE tokenizer, NGramLM training, perplexity, grid search, generation, notebook organization, report | 50% |
| Seyedamirhossein Siadati |1006276 | Code review, mathematical verification of BPE/n-gram probabilities and perplexity, determinism tests, report contribution | 25% |

---

**Bicem:** I reviewed the code, checked the data split and PP_char results, and verified that the reported results were consistent.

**Rabia:** I implemented and ran the main parts of the assignment, including the BPE tokenizer, NGramLM, perplexity calculation, grid search, and text generation. I also organized the notebook and prepared the main results.

**Seyedamirhossein:** I reviewed the implementation and mathematically checked the BPE and n-gram probabilities and perplexity calculations. I also tested the determinism of the results.



## Run environment

- **Total run time:** 25.0 s
- **Machine:** Mac (Apple Silicon), macOS 26.6.2, arm64, 10 cores, Python 3.9.6
- **Random seed:** 42 (generation), 0 (random perplexity test), 999 (determinism test)
- **Data split:** 80/10/10 → Train 26,221 lines / Val 3,277 lines / Test 3,279 lines

## Chosen model

- **n\* = 2**, **k\* = 500**
- **Validation PP_char = 6.656**
- **Test PP_char = 7.460**, **Test PP = 92.85**

## AI usage

AI tools were used in a limited way for coding support, debugging, explanations, and drafting parts of the report. The main writing and execution of the code was done by Rabia Ciftci; Bicem Degirmenci and Seyedamirhossein Siadati reviewed the code, the calculations, and the results. All numerical results were obtained by running the notebook; unverified AI outputs were not used in the report. Any text or formatting suggestions produced by AI were checked and corrected by the group.