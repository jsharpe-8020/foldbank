# Pinned Donor & Base Models

No model weights are committed to or redistributed in this repository. All donors are fetched directly from Hugging Face at runtime using the pinned commit SHAs below (verified ungated on 2026-12-17).

## Track B Base Model

| Role | Hugging Face ID | Pinned Revision SHA | Architecture | License |
|---|---|---|---|---|
| Base / Target | `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993` | `Qwen2ForCausalLM` | Qwen Research |

## Track A Donors (15.7M WikiText-103 Reproduction; First 5 = 5-Donor Arm, All 11 = 11-Donor Arm)

| # | Hugging Face ID | Pinned Revision SHA | Architecture | License |
|---:|---|---|---|---|
| 1 | `HuggingFaceTB/SmolLM2-360M` | `f8027fd0eaee` | `LlamaForCausalLM` | Apache-2.0 |
| 2 | `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf` | `Qwen2ForCausalLM` | Apache-2.0 |
| 3 | `Qwen/Qwen3-0.6B` | `c1899de289a0` | `Qwen3ForCausalLM` | Apache-2.0 |
| 4 | `allenai/OLMo-2-0425-1B` | `a1847dff3500` | `Olmo2ForCausalLM` | Apache-2.0 |
| 5 | `tiiuae/Falcon-H1-0.5B-Base` | `59fb76e8c5d3` | `FalconH1ForCausalLM` | Falcon-LLM License |
| 6 | `HuggingFaceTB/SmolLM2-135M` | `93efa2f097d5` | `LlamaForCausalLM` | Apache-2.0 |
| 7 | `HuggingFaceTB/SmolLM2-1.7B` | `effd688a1292` | `LlamaForCausalLM` | Apache-2.0 |
| 8 | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4c` | `Qwen2ForCausalLM` | Apache-2.0 |
| 9 | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `ad9f0ae0864d` | `Qwen2ForCausalLM` | MIT |
| 10 | `ibm-granite/granite-3.1-2b-instruct` | `bbc2aed595bd` | `GraniteForCausalLM` | Apache-2.0 |
| 11 | `microsoft/Phi-3.5-mini-instruct` | `2fe192450127` | `Phi3ForCausalLM` | MIT |

## Track B Donors (Cross-Family Healthcare + Reasoning Bank on `Qwen2.5-3B-Instruct`)

| # | Hugging Face ID | Pinned Revision SHA | Architecture | License |
|---:|---|---|---|---|
| 1 | `BioMistral/BioMistral-7B` | `9a11e1ffa817` | `MistralForCausalLM` | Apache-2.0 |
| 2 | `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41d` | `MistralForCausalLM` | Apache-2.0 |
| 3 | `microsoft/Phi-3.5-mini-instruct` | `2fe192450127` | `Phi3ForCausalLM` | MIT |
| 4 | `ibm-granite/granite-3.1-2b-instruct` | `bbc2aed595bd` | `GraniteForCausalLM` | Apache-2.0 |

## Track A v3 / v3.1 Donors (Gauge-Free Functional Circuit Compiler)

| # | Hugging Face ID | Pinned Revision SHA | Architecture | License |
|---:|---|---|---|---|
| 1 | `HuggingFaceTB/SmolLM2-360M` | `f8027fd0eaee` | `LlamaForCausalLM` | Apache-2.0 |
| 2 | `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf` | `Qwen2ForCausalLM` | Apache-2.0 |
| 3 | `allenai/OLMo-2-0425-1B` | `a1847dff3500` | `Olmo2ForCausalLM` | Apache-2.0 |
| 4 | `ibm-granite/granite-3.1-2b-instruct` | `bbc2aed595bd` | `GraniteForCausalLM` | Apache-2.0 |

## Track B v3 / v3.1 Candidate Donors (AlphaEdit / Plato's Imprint on `Qwen2.5-3B-Instruct`)

| # | Hugging Face ID | Pinned Revision SHA | Role | License |
|---:|---|---|---|---|
| 1 | `microsoft/phi-4` | `2db69c1c3e91` | Cross-family (14B) | MIT |
| 2 | `mistralai/Mistral-Nemo-Instruct-2407` | `04d8a90549d2` | Cross-family (12B) | Apache-2.0 |
| 3 | `aaditya/Llama3-OpenBioLLM-8B` | `70d6bb521cab` | Cross-family biomedical (8B) | Llama-3 |
| 4 | `NousResearch/Hermes-3-Llama-3.1-8B` | `896ea440e5a9` | Cross-family general (8B) | Llama-3 |
| 5 | `Qwen/Qwen2.5-7B-Instruct` | `main` | Same-family reference (7B) | Apache-2.0 |
| 6 | `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41d` | Track B v3 headroom candidate | Apache-2.0 |
| 7 | `BioMistral/BioMistral-7B` | `9a11e1ffa817` | Track B v3 headroom candidate | Apache-2.0 |
