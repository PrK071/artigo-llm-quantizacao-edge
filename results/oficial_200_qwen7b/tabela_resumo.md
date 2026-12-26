# Tabela Resumo — Experimento Artigo 1

| Modelo | Backend | Quant | Fatos EM (R) | Ferramentas EM (R) | Over-calling (p) | Loops | tok/s (±IC95) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen2.5-7B-Instruct | rx580_vulkan | **Q8_0** | 0.48 (1.00) | 0.61 (1.00) | 0.0% (p=1.0000) | 0.0% | 5.55 ± 0.24 |
| Qwen2.5-7B-Instruct | rx580_vulkan | **Q4_K_M** | 0.48 (1.00) | 0.57 (0.93) | 0.0% (p=1.0000) | 0.0% | 10.44 ± 0.40 |
| Qwen2.5-7B-Instruct | rx580_vulkan | **IQ2_M** | 0.30 (0.62) | 0.46 (0.75) | 0.0% (p=1.0000) | 1.0% | 7.69 ± 0.31 |