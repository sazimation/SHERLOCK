# SHERLOCK

**Parameter-Efficient Neural Decipherment of Classical Ciphertext**

SHERLOCK is a hybrid neural-statistical cryptanalysis system designed to recover English plaintext from monoalphabetic substitution ciphers without prior knowledge of the encryption key. Inspired by ALICE, it combines parameter-efficient language model adaptation with constrained statistical and linguistic optimization.

## Architecture

- **Neural backbone:** ByT5-small with LoRA fine-tuning
- **Mapping:** Hungarian algorithm for bijective substitution
- **Refinement:** Dictionary-guided linguistic reconstruction
- **Optimization:** Character-trigram and word-frequency scoring
- **Evaluation:** Classical cryptanalysis baselines
- **Interface:** Interactive Streamlit application

## Development Benchmark (V6)

Evaluated on 2,700 samples.

| Metric | Performance |
|---|---:|
| Micro Letter Accuracy | 99.7988% |
| Macro Letter Accuracy | 96.3458% |
| Word Accuracy | 92.1575% |
| Exact Recovery | 72.1481% |

*Development benchmark results. Independent final evaluation is pending.*

## Technology Stack

Python · PyTorch · Transformers · PEFT · SciPy · NumPy · Pandas · Streamlit · Hugging Face

## Research Information

- **Institution:** North South University
- **Course:** CSE299.8 | Fall 2026
- **Faculty:** Intisar Tahmid Naheen (ITN)
- **Team:** 221B_Baker_Street
- **Status:** Active Development

### Contributors

- Sazim Rahman Siam
- Afrin Haiat Epshita
- Salman Talukder

## Research Foundation

Inspired by [ALICE: An Interpretable Neural Architecture for Generalization in Substitution Ciphers](https://arxiv.org/abs/2509.07282).

## License

Private academic research repository. License pending.
