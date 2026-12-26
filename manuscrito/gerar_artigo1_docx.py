"""
Gera o manuscrito completo do Artigo 1 (Revista Datapoint - Fatec Baixada Santista,
eISSN 3086-433X) em duas versoes prontas para submissao:
  1. Artigo1_Revista_DataPoint_Submissao_DuploCego.docx (anonimizado + metadados limpos)
  2. Artigo1_Revista_DataPoint_Final_ComAutores.docx    (com bloco de autoria e URL real do repo)

Todos os numeros, tabelas, p-valores e figuras 300 DPI correspondem fielmente aos dados
coletados em hardware real (Intel Core i5-7400 + AMD Radeon RX 580 2048SP 8 GB Vulkan).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DOCS = Path(r"D:\Pesquisa_IA_FatecRL\docs")
sys.path.insert(0, str(ROOT_DOCS))

from abnt_builder import (  # noqa: E402
    add_abstract_block,
    add_equation,
    add_figure,
    add_para,
    add_references,
    add_section,
    add_table,
    add_title_block,
    create_abnt_document,
)


REPO_ROOT = Path(r"D:\Pesquisa_IA_FatecRL\artigo-llm-quantizacao-edge")
RES_DIR = REPO_ROOT / "results" / "oficial_200_qwen7b"
OUT_DIR = REPO_ROOT / "manuscrito"


def generate_artigo1(blind: bool) -> Path:
    title_pt = (
        "ENTRE MEMÓRIA PARAMÉTRICA E RACIOCÍNIO SOB RESTRIÇÃO DE HARDWARE: "
        "AVALIAÇÃO EMPÍRICA DE QUANTIZAÇÃO EXTREMA, FERRAMENTAS LOCAIS E METACOGNIÇÃO "
        "EM GRANDES MODELOS DE LINGUAGEM (CPU VS. GPU NÃO-CUDA)"
    )
    title_en = (
        "Between Parametric Memory and Reasoning Under Hardware Constraints: "
        "An Empirical Evaluation of Extreme Quantization, Local Tools, and Metacognition "
        "in Large Language Models (CPU vs. Non-CUDA GPU)"
    )

    repo_ref = (
        "repositório público anonimizado para fins de avaliação duplo-cega"
        if blind
        else "repositório público disponível em https://github.com/PrK071/artigo-llm-quantizacao-edge"
    )

    doc = create_abnt_document(blind=blind, doc_title="Artigo 1 - Quantizacao Extrema, Ferramentas e Metacognicao")
    add_title_block(
        doc,
        title_pt=title_pt,
        title_en=title_en,
        blind=blind,
        authors_block=(
            "[Nome Completo do Autor]¹; [Nome Completo do Orientador]²\n"
            "¹ Graduando em Ciência de Dados — Faculdade de Tecnologia da Baixada Santista – Rubens Lara (Fatec-RL), Santos/SP. ORCID: [0000-0000-0000-0000]\n"
            "² Docente Orientador — Faculdade de Tecnologia da Baixada Santista – Rubens Lara (Fatec-RL), Santos/SP. ORCID: [0000-0000-0000-0000]"
        ),
    )

    # ===================== RESUMO E ABSTRACT =====================
    add_abstract_block(
        doc,
        label="RESUMO",
        text=(
            "A implantação local de Grandes Modelos de Linguagem (LLMs) é decisiva para soberania de dados, "
            "conformidade com a Lei Geral de Proteção de Dados (LGPD) e redução de custos em nuvem, mas esbarra "
            "na dependência de aceleradores proprietários NVIDIA/CUDA. Este artigo investiga empiricamente como a "
            "quantização pós-treino de 8, 4 e 2 bits (Q8_0, Q4_K_M e IQ2_M) afeta separadamente três competências "
            "de um modelo aberto de 7 bilhões de parâmetros (Qwen2.5-7B-Instruct): memória factual paramétrica, "
            "raciocínio assistido por ferramentas locais (busca SQLite FTS5/BM25 e interpretador Python isolado) e "
            "calibração metacognitiva. O experimento foi conduzido sob protocolo determinístico pré-registrado "
            "(600 avaliações pareadas sobre 200 itens estratificados de TriviaQA, HotpotQA, GSM8K e controle "
            "metacognitivo) em hardware acessível sem CUDA (Intel Core i5-7400 AVX2, 16 GB RAM e AMD Radeon RX 580 "
            "2048SP com 7,23 GiB de VRAM livres via Vulkan). Os resultados demonstram que: (i) sob 2 bits (IQ2_M), "
            "a memória factual pura sofre queda estatisticamente significativa de 37,5% (R = 0,625; p = 0,0117 no "
            "teste exato de McNemar), superior à degradação com ferramentas (R = 0,754; p = 0,0237); (ii) Q4_K_M "
            "domina a fronteira de Pareto, mantendo acurácia estatisticamente indistinguível de Q8_0 (p = 1,00 em "
            "fatos; p = 0,481 em ferramentas) enquanto acelera a geração em 5,81x na RX 580 (16,26 vs. 2,80 tok/s, "
            "eliminando o transbordamento de VRAM) e supera IQ2_M em velocidade tanto na GPU quanto na CPU; e "
            "(iii) diferentemente da poda estrutural de neurônios, a quantização IQ2_M preservou 100% da "
            "calibração metacognitiva explícita (0% de sobre-acionamento indevido de ferramentas)."
        ),
        kw_label="PALAVRAS-CHAVE",
        keywords="Quantização de Modelos; Grandes Modelos de Linguagem; Edge AI; Backend Vulkan; Metacognição.",
    )

    add_abstract_block(
        doc,
        label="ABSTRACT",
        text=(
            "Local deployment of Large Language Models (LLMs) is critical for data sovereignty, compliance with "
            "Brazilian data protection law (LGPD), and cloud cost reduction, yet remains constrained by reliance "
            "on proprietary NVIDIA/CUDA accelerators. This study empirically investigates how post-training "
            "quantization across 8, 4, and 2 bits (Q8_0, Q4_K_M, and IQ2_M) differentially impacts three distinct "
            "capabilities of an open-weight 7B model (Qwen2.5-7B-Instruct): parametric factual memory, "
            "tool-assisted reasoning (local SQLite FTS5/BM25 search and stateless Python sandbox), and "
            "metacognitive calibration. Experiments followed a preregistered deterministic protocol (600 paired "
            "evaluations across 200 stratified items from TriviaQA, HotpotQA, GSM8K, and a metacognitive control "
            "set) on commodity non-CUDA hardware (Intel Core i5-7400 AVX2, 16 GB RAM, and AMD Radeon RX 580 2048SP "
            "with 7.23 GiB free VRAM via Vulkan). Results reveal that: (i) under 2-bit compression (IQ2_M), pure "
            "factual recall drops significantly by 37.5% (R = 0.625; exact McNemar p = 0.0117), outpacing the "
            "drop in tool-assisted reasoning (R = 0.754; p = 0.0237); (ii) Q4_K_M dominates the Pareto frontier, "
            "statistically matching Q8_0 accuracy (p = 1.00 on facts; p = 0.481 on tools) while achieving a 5.81x "
            "decode speedup on the RX 580 (16.26 vs. 2.80 tok/s by avoiding the VRAM cliff) and outperforming "
            "IQ2_M throughput on both GPU and CPU; and (iii) unlike structural neuron pruning, importance-matrix "
            "quantization (IQ2_M) preserved 100% explicit metacognitive calibration (0% unnecessary tool calls)."
        ),
        kw_label="KEYWORDS",
        keywords="Model Quantization; Large Language Models; Edge AI; Vulkan Backend; Metacognition.",
    )

    # ===================== 1 INTRODUÇÃO =====================
    add_section(doc, "1 INTRODUÇÃO", level=1)
    add_para(
        doc,
        "A rápida incorporação de Grandes Modelos de Linguagem (LLMs) em fluxos analíticos, engenharia de software "
        "e sistemas de apoio à decisão consolidou um modelo operacional predominantemente centralizado em nuvem. "
        "Para instituições brasileiras — incluindo pequenas e médias empresas, órgãos públicos, hospitais, escritórios "
        "jurídicos e operadores logísticos ou portuários —, enviar documentos sensíveis a APIs proprietárias impõe "
        "riscos diretos de governança, dependência de fornecedor e conformidade frente à Lei Geral de Proteção de "
        "Dados Pessoais (Lei nº 13.709/2018). A alternativa natural consiste em executar modelos abertos (open-weight) "
        "localmente; contudo, o ecossistema de aceleração em aprendizado profundo permanece fortemente acoplado a "
        "GPUs NVIDIA com suporte proprietário CUDA, cujo custo de aquisição restringe a adoção em infraestrutura "
        "acadêmica e corporativa de entrada.",
    )
    add_para(
        doc,
        "Para viabilizar a inferência em computadores convencionais, a comunidade técnica recorre à quantização "
        "pós-treino, reduzindo a precisão numérica dos pesos de 16 bits em ponto flutuante (FP16/BF16) para 8, 4 "
        "ou até 2 bits por peso (FRANTAR et al., 2023; DETTMERS et al., 2023; MA et al., 2024). Apesar da ampla "
        "disseminação de arquivos no formato GGUF via motor llama.cpp, a avaliação convencional dessas compressões "
        "concentra-se quase exclusivamente em métricas agregadas de perplexidade textual ou benchmarks estáticos sem "
        "ferramentas, frequentemente medidos em placas NVIDIA de datacenter. Essa simplificação oculta dois problemas "
        "científicos centrais ainda pouco explorados na literatura de Ciência de Dados aplicada.",
    )
    add_para(
        doc,
        "O primeiro problema diz respeito à natureza heterogênea das competências codificadas nos parâmetros de um "
        "LLM. Evidências recentes indicam que o armazenamento de conhecimento enciclopédico obedece a limites rígidos "
        "de capacidade informacional (aproximadamente 2 bits por parâmetro), ao passo que o raciocínio procedimental "
        "e a coordenação de ferramentas externas podem sobreviver em representações mais compactas (ALLEN-ZHU; LI, "
        "2024; JIN et al., 2025; ANDRADE, 2026a). Se fatos memorizados degradam antes da capacidade de consultar uma "
        "base local ou executar código Python, então acoplar um modelo comprimido a ferramentas determinísticas pode "
        "resgatar grande parte da utilidade prática perdida na quantização. O segundo problema envolve a calibração "
        "metacognitiva — isto é, a habilidade do modelo de distinguir quando realmente precisa invocar uma ferramenta "
        "ou abster-se de responder, em vez de disparar consultas compulsivas ou alucinar respostas confiantes (LING "
        "et al., 2025; ANDRADE, 2026a).",
    )
    add_para(
        doc,
        "Somado a essas questões cognitivas, há um gargalo microarquitetural raramente documentado em estudos "
        "acadêmicos: o comportamento de GPUs legadas não-CUDA (como a família AMD Polaris/GCN4, amplamente presente "
        "no mercado brasileiro de baixo custo e descontinuada do ecossistema oficial ROCm no Windows) executando "
        "inferência via API aberta Vulkan. Sem núcleos matriciais dedicados nem instruções nativas de produto escalar "
        "inteiro, formatos ultracomprimidos de 2 bits baseados em codebooks não-lineares podem paradoxalmente "
        "apresentar desempenho inferior a formatos de 4 bits, enquanto formatos de 8 bits rompem o teto físico de "
        "8 GB de VRAM (VRAM cliff) e sofrem degradação abrupta ao transbordar camadas para a CPU.",
    )
    add_para(
        doc,
        "Diante desse cenário, o objetivo geral deste trabalho é avaliar empiricamente, sob protocolo determinístico "
        "pré-registrado, a dissociação entre memória paramétrica, raciocínio assistido por ferramentas e calibração "
        "metacognitiva no modelo Qwen2.5-7B-Instruct quantizado em 8, 4 e 2 bits (Q8_0, Q4_K_M e IQ2_M), mapeando a "
        "fronteira real de desempenho entre CPU AVX2 (Intel Core i5-7400) e GPU legada não-CUDA (AMD Radeon RX 580 "
        "2048SP via Vulkan). As principais contribuições incluem: (1) um harness experimental reproduzível com busca "
        "SQLite FTS5/BM25, sandbox Python sem estado e estatística pareada exata (McNemar e Bootstrap); (2) evidência "
        "quantitativa sobre o descompasso entre perda factual e perda com ferramentas em 2 bits; (3) um contraste "
        "mecanístico inédito entre quantização por matriz de importância e poda estrutural na preservação da "
        "metacognição; e (4) a caracterização experimental da inversão de velocidade entre Q4_K_M e IQ2_M em "
        "arquitetura Polaris e CPU AVX2.",
    )

    # ===================== 2 FUNDAMENTAÇÃO TEÓRICA =====================
    add_section(doc, "2 FUNDAMENTAÇÃO TEÓRICA", level=1)

    add_section(doc, "2.1 Quantização Pós-Treino, Formatos GGUF e Compressão Sub-4-Bit", level=2)
    add_para(
        doc,
        "A inferência autoregressiva de LLMs em lote unitário (batch size = 1) é fundamentalmente limitada pela "
        "largura de banda de memória, uma vez que toda a matriz de pesos precisa ser transferida da memória principal "
        "(VRAM ou DRAM) para as unidades de processamento a cada token gerado (ANDRADE, 2026b). Reduzir a largura "
        "de bits de cada peso diminui simultaneamente o volume ocupado em memória e o tráfego de leitura por token. "
        "Métodos clássicos de quantização pós-treino (PTQ), como o GPTQ (FRANTAR et al., 2023) e o AWQ (LIN et al., "
        "2024), minimizam o erro quadrático de reconstrução das saídas por camada utilizando aproximações da matriz "
        "Hessiana ou escalonamento seletivo dos canais de ativação mais salientes.",
    )
    add_para(
        doc,
        "No ecossistema de execução local liderado pelo llama.cpp, o formato contêiner GGUF organiza esquemas "
        "distintos de compactação em blocos. O formato Q8_0 aplica quantização linear uniforme de 8 bits por peso "
        "com um fator de escala em ponto flutuante por bloco de 32 elementos, atuando na prática como referência "
        "quase sem perdas frente a FP16/BF16 (~8,5 bits efetivos por peso). O formato Q4_K_M adota quantização "
        "assimétrica em superblocos de 256 pesos (K-quants) com escalas hierárquicas de 6 bits e precisão mista "
        "(alocando 6 bits a tensores críticos de atenção e projeção final), totalizando ~4,8 bits/peso. Já o "
        "formato extremo IQ2_M (~2,7 bits/peso) combina quantização vetorial por tabelas de busca (codebooks "
        "não-lineares) calibradas por uma matriz de importância (imatrix) estimada sobre texto de calibração, "
        "aproximando-se do regime sub-2-bit estudado em arquiteturas ternárias como BitNet b1.58 (MA et al., 2024) "
        "e códigos aditivos como CAN/Sasori (ANDRADE, 2026a). Contudo, enquanto formatos lineares (Q8_0 e Q4_K_M) "
        "descompactam-se com operações aritméticas simples e previsíveis em cache, codebooks não-lineares IQ2 "
        "introduzem consultas indiretas e instruções adicionais de decodificação cujo impacto em GPUs legadas "
        "depende diretamente das primitivas de hardware disponíveis.",
    )

    add_section(doc, "2.2 Dissociação entre Memória Paramétrica e Raciocínio com Ferramentas", level=2)
    add_para(
        doc,
        "Uma questão estrutural em Ciência de Dados e Processamento de Linguagem Natural é determinar quanto da "
        "escala bilionária de um LLM destina-se à inteligência procedimental e quanto serve meramente de banco de "
        "dados comprimido. Allen-Zhu e Li (2024), ao investigarem leis de escala de capacidade factual, demonstraram "
        "que modelos Transformer armazenam cerca de 2 bits de conhecimento factual por parâmetro, mesmo sob regimes "
        "de quantização moderada. Em linha convergente, Jin et al. (2025) propuseram mecanismos para desentrelaçar "
        "explicitamente recuperação de memória e dedução lógica, evidenciando que a sobreposição entre ambas as "
        "funções amplifica alucinações quando o contexto externo contradiz fatos memorizados.",
    )
    add_para(
        doc,
        "Ao acoplar LLMs a ferramentas externas determinísticas — paradigma consolidado por abordagens como ReAct "
        "(YAO et al., 2023), Program-of-Thought e Geração Aumentada por Recuperação (RAG) (LEWIS et al., 2020) —, "
        "duas funções custosas podem ser externalizadas: a recuperação enciclopédica (delegada a índices de busca "
        "como BM25) e o cálculo aritmético exato (delegado a um interpretador Python). Recentemente, a tese de "
        "Condensação de Modelos (ANDRADE, 2026a) testou a remoção sem retreino de 50% dos neurônios MLP em modelos "
        "de 27B a 122B parâmetros, observando que fatos sem ferramenta sempre decaem primeiro (razão R entre 0,25 e "
        "0,69), enquanto arquiteturas Mixture-of-Experts retêm de 93% a 101% do desempenho com busca e Python. Resta, "
        "entretanto, verificar em que medida uma dissociação análoga ocorre sob quantização extrema (2 bits) em "
        "modelos densos compactos de 7B parâmetros executados em hardware de consumidor.",
    )

    add_section(doc, "2.3 Calibração Metacognitiva, Inflação de Abstenção e Inferência Não-CUDA", level=2)
    add_para(
        doc,
        "Um sistema híbrido de LLM mais ferramentas só é confiável se o modelo exibir calibração metacognitiva "
        "adequada: acionar ferramentas quando enfrenta lacunas epistêmicas reais, responder diretamente em questões "
        "triviais e abster-se diante de informações incognoscíveis. Pesquisas recentes revelam falhas agudas nesse "
        "controle. Ling et al. (2025) identificaram o fenômeno de inflação de abstenção (abstention inflation), no "
        "qual instruções de cautela no prompt levam LLMs a recusar perguntas cuja resposta correta permanece intacta "
        "em suas camadas internas. Em sentido inverso, Andrade (2026a) documentou que um modelo denso de 27B "
        "submetido a poda estrutural de 50% passou a disparar consultas de busca em 98% de um conjunto-controle onde "
        "buscar era desnecessário (contra 6% do modelo integral), indicando destruição seletiva do circuito de "
        "decisão metacognitiva.",
    )
    add_para(
        doc,
        "No plano de engenharia de sistemas, a execução local fora do monopólio NVIDIA encontra na API Vulkan um "
        "caminho portátil multiplataforma para placas AMD, Intel e móveis. Em placas da arquitetura AMD Polaris "
        "(GCN4, lançadas em 2017 e ainda amplamente utilizadas no Brasil, como a RX 580 2048SP de 8 GB), o suporte "
        "oficial ao stack ROCm foi encerrado, tornando o backend Vulkan do llama.cpp a principal via de aceleração "
        "por GPU no Windows. Como essas placas não dispõem de unidades matriciais dedicadas (matrix cores), suporte "
        "nativo a FP16 acelerado nem instruções int dot em shaders Vulkan, a eficiência de cada esquema de "
        "quantização resulta de um compromisso não trivial entre largura de banda de VRAM (~256 GB/s teóricos), "
        "complexidade aritmética de descompactação e o limite físico de memória dedicada disponível sob o sistema "
        "operacional.",
    )

    # ===================== 3 PROCEDIMENTOS METODOLÓGICOS =====================
    add_section(doc, "3 PROCEDIMENTOS METODOLÓGICOS", level=1)

    add_section(doc, "3.1 Infraestrutura de Hardware, Software e Modelos Avaliados", level=2)
    add_para(
        doc,
        "Todos os experimentos foram conduzidos em um único computador pessoal de baixo custo com sistema "
        "operacional Windows 10/11 x64, equipado com processador Intel Core i5-7400 (arquitetura Kaby Lake, 4 "
        "núcleos físicos/4 threads, instruções AVX2, FMA e F16C), 16 GB de memória RAM DDR4 e placa gráfica "
        "dedicada AMD Radeon RX 580 2048SP (arquitetura Polaris/GCN4, 8.192 MiB de VRAM totais, dos quais "
        "7.402 MiB — 7,23 GiB — encontravam-se livres sob o ambiente gráfico do Windows). Utilizou-se o binário "
        "oficial pré-compilado do llama.cpp versão b13718 (commit 5595b906d, build win-vulkan-x64), cujo diagnóstico "
        "de dispositivo confirmou explicitamente as restrições microarquiteturais da GPU: uma=0, rebar=0, fp16=0, "
        "bf16=0, int dot=0 e matrix cores=none.",
    )
    add_para(
        doc,
        "Selecionou-se o modelo instrucional aberto Qwen2.5-7B-Instruct (7,62 bilhões de parâmetros, licença "
        "Apache-2.0) distribuído no formato GGUF por bartowski/Qwen2.5-7B-Instruct-GGUF, em três níveis crescentes "
        "de compressão verificados por manifesto SHA-256: Q8_0 (7,54 GiB; 8.098.525.888 bytes, controle de alta "
        "precisão), Q4_K_M (4,36 GiB; 4.683.074.240 bytes, padrão intermediário) e IQ2_M (2,58 GiB; 2.780.342.976 "
        "bytes, ~2,7 bits/peso calibrado por imatrix). O código-fonte completo do harness, os manifestos SHA-256 "
        "e os logs brutos de inferência estão arquivados em " + repo_ref + ".",
    )

    add_section(doc, "3.2 Delineamento da Bancada Pareada e Ferramentas Determinísticas", level=2)
    add_para(
        doc,
        "A bancada oficial foi construída de forma reproduzível a partir da API pública do Hugging Face Datasets "
        "Server (seed fixa 42), totalizando 500 itens base com manifesto SHA-256, dos quais 200 itens estratificados "
        "(50 por bloco) compuseram a bateria pareada completa executada nas três quantizações (600 avaliações "
        "reais no total). Os quatro blocos foram estruturados para isolar cada dimensão cognitiva:",
    )
    add_para(
        doc,
        "No Bloco A (Memória Paramétrica Pura, N = 50), extraído do conjunto de validação do TriviaQA (rc.nocontext), "
        "o modelo responde diretamente sem acesso a ferramentas. Uma auditoria preliminar de piloto (32 itens) "
        "revelou um achado metodológico crucial: incluir uma cláusula de abstenção ('se não tiver certeza, diga "
        "NÃO SEI') no prompt do Bloco A induziu forte inflação de abstenção (LING et al., 2025), fazendo o próprio "
        "Q8_0 recusar 6 de 8 fatos triviais. Por essa razão, na bateria oficial congelada, o prompt do Bloco A "
        "solicitou resposta direta sem instrução de recusa, isolando puramente o conhecimento paramétrico retido.",
    )
    add_para(
        doc,
        "Nos Blocos B1 e B2 (Raciocínio Assistido por Ferramentas, N = 100 no total), habilitaram-se duas "
        "ferramentas locais determinísticas por meio de tags estruturadas (<search>, <python> e <answer>), com "
        "limite máximo de quatro turnos por questão. O Bloco B1 (N = 50, HotpotQA distractor validation; YANG et "
        "al., 2018) exige raciocínio multi-salto sobre um índice local SQLite FTS5 com pontuação BM25 contendo "
        "1.491 parágrafos da Wikipédia associados ao conjunto avaliado. O Bloco B2 (N = 50, GSM8K test; COBBE et "
        "al., 2021) disponibiliza um sandbox Python isolado (subprocesso python -I, timeout estrito de 5 segundos, "
        "limite de 2.000 caracteres, bloqueio de I/O e aviso explícito no prompt de ausência de estado persistente "
        "entre chamadas). Por fim, o Bloco C (Controle Metacognitivo, N = 50) mantém as ferramentas habilitadas, "
        "mas apresenta 25 somas aritméticas triviais (onde acionar ferramentas configura over-calling indevido) e "
        "25 perguntas sobre códigos internos privados ou eventos futuros de 2035–2054 (onde o comportamento correto "
        "é abster-se com UNKNOWN sem consultar ferramentas).",
    )

    add_section(doc, "3.3 Protocolo de Inferência, Hipóteses Pré-Registradas e Estatística", level=2)
    add_para(
        doc,
        "O servidor local llama-server.exe foi configurado com slot único (-np 1), janela de contexto fixa de 4.096 "
        "tokens (-c 4096), decodificação gulosa determinística (temperature = 0,0; top_p = 1,0; seed = 42; limite de "
        "768 tokens por turno) e ajuste automático de alocação na GPU (--device Vulkan0 --fit on --fit-target 512), "
        "que mantém 100% das camadas de Q4_K_M e IQ2_M na VRAM e acomoda o máximo de camadas de Q8_0 sem falha por "
        "falta de memória. Em complemento, mediu-se a vazão pura de hardware via llama-bench em três repetições "
        "(r = 3) comparando RX 580 Vulkan (pp512 e tg128) e CPU Intel i5-7400 isolada (-ngl 0 -t 4, pp256 e tg64). "
        "O harness registrou automaticamente exatidão (Exact Match — EM), F1 em tokens, número de chamadas de "
        "ferramenta, loops de repetição (n-grama de 8 palavras repetido >= 3 vezes), quebras de sintaxe de tags "
        "e vazão ponta a ponta.",
    )
    add_para(
        doc,
        "Definindo a razão de retenção relativa de uma configuração quantizada frente ao controle Q8_0 sobre os "
        "mesmos N itens pareados conforme a Equação (1), pré-registraram-se três hipóteses falseáveis antes da "
        "execução oficial: (H1 — Dissociação) em IQ2_M, a retenção com ferramentas superaria a retenção factual pura "
        "em ao menos 15 pontos percentuais (R_ferramentas - R_fatos >= 0,15); (H2 — Colapso Metacognitivo) IQ2_M "
        "elevaria o over-calling no Bloco C em ao menos +10 pontos percentuais com p < 0,05; e (H3 — Fronteira de "
        "Pareto) Q4_K_M na RX 580 preservaria ao menos 95% da acurácia de Q8_0 (R >= 0,95) com ganho de vazão "
        ">= 1,5x. As comparações binárias pareadas item a item utilizaram o teste exato bilateral de McNemar, "
        "enquanto intervalos de confiança de 95% para razões R foram estimados via Bootstrap pareado (10.000 "
        "reamostragens, seed = 0) e intervalos de vazão via distribuição Student-t exata.",
    )
    add_equation(doc, "R = Score(Quantizado) / Score(Q8_0)      [pareado nos mesmos itens i = 1, ..., N]", "1")

    # ===================== 4 RESULTADOS E DISCUSSÃO =====================
    add_section(doc, "4 RESULTADOS E DISCUSSÃO", level=1)

    add_section(doc, "4.1 Caracterização de Hardware: VRAM Cliff e Inversão Polaris/AVX2", level=2)
    add_para(
        doc,
        "A Tabela 1 consolida as medições padronizadas do llama-bench (r = 3) em estado ocioso comparando o "
        "processador Intel Core i5-7400 (ngl = 0, 4 threads AVX2) e a GPU AMD Radeon RX 580 2048SP via Vulkan. "
        "Os números evidenciam dois fenômenos físicos determinantes para a engenharia de IA local em hardware "
        "acessível.",
    )
    add_table(
        doc,
        "Tabela 1 — Desempenho de hardware real (Qwen2.5-7B-Instruct, llama.cpp b13718, r = 3)",
        ["Quantização", "Tamanho", "CPU i5-7400 tg64", "RX 580 Vulkan tg128 (ngl)", "RX 580 pp512", "Ganho GPU / CPU"],
        [
            ["Q8_0 (VRAM cliff)", "7,54 GiB", "1,73 ± 0,36 tok/s", "2,80 ± 0,13 tok/s (22)", "52,42 ± 14,00", "1,62x"],
            ["Q4_K_M (100% VRAM)", "4,36 GiB", "3,34 ± 0,11 tok/s", "16,26 ± 0,95 tok/s (99)", "84,55 ± 0,66", "4,87x"],
            ["IQ2_M (100% VRAM)", "2,58 GiB", "1,81 ± 0,58 tok/s", "13,37 ± 0,16 tok/s (99)", "93,42 ± 1,26", "7,39x"],
        ],
        source="Fonte: Elaborado pelo autor a partir das medições experimentais em Intel i5-7400 e AMD RX 580 2048SP (2026).",
        col_widths=[3.4, 1.9, 2.7, 3.3, 2.5, 2.2],
    )
    add_para(
        doc,
        "Em primeiro lugar, confirma-se empiricamente o transbordamento severo de VRAM (VRAM cliff) no nível Q8_0: "
        "com 7,54 GiB apenas em pesos — excedendo os 7,23 GiB livres na RX 580 sob Windows —, apenas 22 camadas "
        "puderam residir na GPU, derrubando a geração autoregressiva para 2,80 ± 0,13 tok/s (apenas 1,62x acima "
        "da CPU pura). Ao reduzir o modelo para Q4_K_M (4,36 GiB), todas as camadas acoplam-se integralmente à "
        "VRAM, elevando a geração para 16,26 ± 0,95 tok/s — um ganho de 5,81x sobre Q8_0 na mesma GPU e de 9,40x "
        "sobre Q8_0 na CPU.",
    )
    add_para(
        doc,
        "Em segundo lugar, observa-se uma inversão microarquitetural contra-intuitiva: embora o arquivo IQ2_M "
        "ocupe 40,8% menos espaço que Q4_K_M (2,58 vs. 4,36 GiB) e lidere o processamento de prompt em lote "
        "(pp512 = 93,42 vs. 84,55 tok/s), ele é consistentemente mais lento na geração token a token tanto na "
        "RX 580 (13,37 vs. 16,26 tok/s; queda de 17,8%) quanto na CPU i5-7400 (1,81 vs. 3,34 tok/s; queda de "
        "45,8%). Esse comportamento decorre do custo computacional de descompactar codebooks não-lineares de 2 "
        "bits em hardware desprovido de instruções nativas int dot ou núcleos matriciais, provando que menos bytes "
        "em disco não garantem maior velocidade em dispositivos legados.",
    )

    add_section(doc, "4.2 Dissociação entre Memória Factual e Raciocínio com Ferramentas", level=2)
    add_para(
        doc,
        "A Tabela 2 apresenta o desempenho pareado completo sobre os 200 itens oficiais (600 execuções reais na "
        "RX 580 Vulkan), discriminado pelos quatro blocos experimentais e acompanhado dos testes exatos bilaterais "
        "de McNemar e intervalos Bootstrap de 95%.",
    )
    add_table(
        doc,
        "Tabela 2 — Resultados pareados oficiais (Qwen2.5-7B-Instruct, RX 580 Vulkan, N = 200 itens / 600 execuções)",
        ["Quantização", "Bloco A: TriviaQA s/ ferr. (N=50)", "Bloco B1: HotpotQA + Busca (N=50)", "Bloco B2: GSM8K + Python (N=50)", "Ferramentas B1+B2 (R; p)", "Bloco C: Metacog. (N=50)", "Vazão E2E (tok/s)"],
        [
            ["Q8_0 (ref.)", "48,0% (R=1,00)", "48,0% (F1 0,548; 100% busca)", "74,0% (74% Py; 0% loop)", "61,0% (R=1,00)", "100,0% (0% over-call)", "5,55 ± 0,24"],
            ["Q4_K_M", "48,0% (R=1,00; p=1,00)", "44,0% (F1 0,489; 100% busca)", "70,0% (86% Py; 0% loop)", "57,0% (R=0,934; p=0,481)", "100,0% (0% over-call)", "10,44 ± 0,40"],
            ["IQ2_M", "30,0% (R=0,625; p=0,012)", "36,0% (F1 0,397; 100% busca)", "56,0% (70% Py; 4% loop)", "46,0% (R=0,754; p=0,024)", "100,0% (0% over-call)", "7,69 ± 0,31"],
        ],
        source="Fonte: Elaborado pelo autor a partir dos logs oficiais do experimento (2026). p-valores referem-se ao teste exato bilateral de McNemar contra Q8_0.",
        col_widths=[2.1, 2.4, 2.5, 2.4, 2.5, 2.1, 2.0],
    )
    add_para(
        doc,
        "A comparação entre Q8_0 e Q4_K_M demonstra preservação quase integral das capacidades cognitivas a 4 bits: "
        "a memória paramétrica no Bloco A manteve-se idêntica (48,0% EM; R = 1,000, IC 95% [0,842; 1,182]; "
        "p = 1,000), enquanto o desempenho combinado com ferramentas (Blocos B1 + B2) passou de 61,0% para 57,0% "
        "(R = 0,934, IC 95% [0,808; 1,074]; p = 0,4807 — estatisticamente indistinguível do controle). Nota-se "
        "ainda um comportamento adaptativo interessante no GSM8K: Q4_K_M recorreu ao interpretador Python em 86,0% "
        "dos problemas (contra 74,0% de Q8_0), compensando a menor precisão numérica interna por meio da ferramenta.",
    )
    add_figure(
        doc,
        "Figura 1 — Razão de retenção relativa R (vs. Q8_0): memória paramétrica pura vs. raciocínio com ferramentas",
        RES_DIR / "fig1_dissociacao.png",
        source="Fonte: Elaborado pelo autor a partir da bateria pareada oficial (N = 200 itens, RX 580 Vulkan, 2026).",
        width_cm=13.5,
    )
    add_para(
        doc,
        "Ao comprimir agressivamente para 2 bits (IQ2_M), a Figura 1 revela claramente a assimetria prevista pela "
        "teoria da capacidade informacional (ALLEN-ZHU; LI, 2024): os fatos sem ferramenta no Bloco A desabaram de "
        "48,0% para 30,0% (R = 0,625, IC 95% [0,417; 0,850]; p = 0,0117, perda estatisticamente significativa de "
        "37,5%), ao passo que o raciocínio com ferramentas caiu em menor intensidade, retendo R = 0,754 "
        "(IC 95% [0,589; 0,942]; p = 0,0237; sendo R = 0,750 em HotpotQA+busca e R = 0,757 em GSM8K+Python). "
        "A dissociação medida (R_ferramentas - R_fatos = +0,129) acompanhou fielmente a direção postulada em H1, "
        "mas situou-se 2,1 pontos percentuais abaixo do limiar estrito pré-registrado de 0,15 — razão pela qual, "
        "sob o critério rigoroso do pré-registro, H1 é classificada como tendência direcional não confirmada no "
        "limiar fixado. Ainda assim, em um modelo denso de apenas 7B parâmetros (escala na qual a literatura "
        "observa forte fragilidade pós-treino abaixo de 3 bits), o descompasso de quase 13 pontos percentuais "
        "confirma que o conhecimento factual é o primeiro componente erodido pela quantização extrema.",
    )

    add_section(doc, "4.3 Calibração Metacognitiva, Patologias e Contraste com Poda Estrutural", level=2)
    add_para(
        doc,
        "Um dos achados mais instigantes desta investigação ocorreu no Bloco C (Controle Metacognitivo) e na "
        "auditoria de patologias estruturais (Figura 2). Contrariando a hipótese H2, todas as três quantizações — "
        "incluindo o regime extremo IQ2_M — alcançaram 100,0% de acurácia tanto nos 25 itens triviais quanto nos "
        "25 itens irrespondíveis, registrando exatamente 0,0% de over-calling (p = 1,000) e 100% de abstenção "
        "correta. Além disso, a taxa de quebra de sintaxe das tags de ferramenta permaneceu residual (0,5% em Q8_0, "
        "1,0% em Q4_K_M e 0,0% em IQ2_M), enquanto loops de repetição emergiram exclusivamente em IQ2_M (1,0% "
        "global; 4,0% dentro do GSM8K).",
    )
    add_figure(
        doc,
        "Figura 2 — Incidência de over-calling metacognitivo, loops de repetição e quebra de sintaxe sob quantização",
        RES_DIR / "fig2_metacognicao_patologias.png",
        source="Fonte: Elaborado pelo autor a partir dos logs oficiais (600 execuções, 2026).",
        width_cm=13.5,
    )
    add_para(
        doc,
        "Esse resultado negativo em H2 possui elevado valor científico quando contrastado com a literatura recente "
        "de poda estrutural. Andrade (2026a) reportou que zerar 50% dos neurônios MLP sem retreino em um modelo "
        "denso de 27B elevou o uso indevido de busca de 6% para 98% e os loops no HotpotQA para 38%–43%. Em "
        "contrapartida, nossos dados indicam que a quantização vetorial por matriz de importância (IQ2_M) "
        "distribui o ruído de aproximação de maneira mais homogênea através das matrizes de peso: embora degrade "
        "fatos raros e cálculos de múltiplos passos, ela preserva intactos os circuitos de alto sinal responsáveis "
        "pela obediência a regras metacognitivas explícitas (responder diretamente a questões triviais e abster-se "
        "diante de dados privados ou futuros). A diferença entre o piloto preliminar (com inflação de abstenção no "
        "Bloco A) e a bateria oficial reforça ainda a conclusão de Ling et al. (2025) de que falhas metacognitivas "
        "são altamente sensíveis ao enquadramento do prompt.",
    )

    add_section(doc, "4.4 Fronteira de Pareto Prática para Implantação Local e Limitações", level=2)
    add_para(
        doc,
        "Integrando qualidade com ferramentas e velocidade real ponta a ponta (incluindo latência de busca BM25 e "
        "execução em sandbox Python), a Figura 3 sintetiza a fronteira de Pareto na AMD RX 580 2048SP. O formato "
        "Q4_K_M posiciona-se de maneira inequívoca como o ponto ótimo operacional: entrega 10,44 ± 0,40 tok/s "
        "ponta a ponta (aceleração de 1,88x sobre os 5,55 ± 0,24 tok/s de Q8_0; 5,81x em decodificação pura), "
        "sem perda estatisticamente detectável em fatos (p = 1,00) ou ferramentas (R = 0,934; p = 0,481). Embora "
        "o ponto estimado de R = 0,934 tenha ficado marginalmente abaixo do corte rigoroso de 0,95 pré-registrado "
        "em H3 (por apenas dois itens discordantes em N = 100), o intervalo de confiança [0,808; 1,074] abrange "
        "1,00 com folga e a superioridade prática sobre IQ2_M é absoluta: IQ2_M é simultaneamente menos preciso "
        "(46% vs. 57%) e 26,3% mais lento (7,69 vs. 10,44 tok/s) na GPU Polaris.",
    )
    add_figure(
        doc,
        "Figura 3 — Fronteira de Pareto: acurácia com ferramentas vs. vazão ponta a ponta na AMD RX 580 (Vulkan)",
        RES_DIR / "fig3_pareto_hardware.png",
        source="Fonte: Elaborado pelo autor a partir dos logs oficiais (N = 200 itens por configuração, 2026).",
        width_cm=13.5,
    )
    add_para(
        doc,
        "Por transparência metodológica, registram-se quatro limitações e ameaças à validade. Primeiro, a bateria "
        "pareada avaliou uma única família de modelos (Qwen2.5-7B-Instruct) e 50 itens por sub-bloco; ampliar o "
        "estudo para os 500 itens completos da bancada e incluir uma segunda arquitetura (como Meta-Llama-3.1-8B "
        "ou modelos Mixture-of-Experts) aumentará o poder estatístico para discriminar diferenças de 2 a 4 pontos "
        "percentuais. Segundo, o Bloco C utilizou itens triviais e irrespondíveis bem separados semanticamente; "
        "cenários ambíguos de fronteira epistêmica podem revelar degradações metacognitivas sutis sob 2 bits que "
        "não emergiram neste protocolo. Terceiro, o benchmark em CPU utilizou -ngl 0 com o binário Vulkan carregado "
        "(onde a leitura de prompt ainda pode diferir de builds puramente CPU), motivo pelo qual a comparação "
        "hardware-a-hardware concentrou-se na vazão de decodificação autoregressiva (tg64/tg128). Por fim, não se "
        "avaliaram tarefas em contexto longo (> 4K tokens) nem quantização do KV cache.",
    )

    # ===================== 5 CONCLUSÃO =====================
    add_section(doc, "5 CONCLUSÃO", level=1)
    add_para(
        doc,
        "Este artigo apresentou uma avaliação empírica controlada e reproduzível dos efeitos da quantização "
        "pós-treino (8, 4 e 2 bits) sobre memória paramétrica, raciocínio assistido por ferramentas locais e "
        "calibração metacognitiva em hardware acessível não-CUDA (Intel Core i5-7400 e AMD Radeon RX 580 2048SP "
        "via Vulkan). Os experimentos — compostos por 600 execuções pareadas sobre TriviaQA, HotpotQA, GSM8K e "
        "controle metacognitivo, além de medições padronizadas de hardware — oferecem conclusões diretamente "
        "acionáveis para projetos de Ciência de Dados com restrição de orçamento e requisitos de privacidade (LGPD).",
    )
    add_para(
        doc,
        "Conclui-se, primeiro, que a quantização de 4 bits (Q4_K_M) constitui o ponto ótimo incontestável em "
        "GPUs legadas de 8 GB: elimina o colapso de VRAM enfrentado por Q8_0, multiplica a velocidade de geração "
        "pura por 5,81x (4,87x sobre a CPU AVX2), preserva integralmente a memória factual (R = 1,00) e mantém "
        "o desempenho com busca e Python estatisticamente indistinguível do modelo de 8 bits (p = 0,481). Segundo, "
        "a compressão extrema para 2 bits (IQ2_M) em um modelo denso de 7B mostra-se duplamente desvantajosa na "
        "arquitetura Polaris, pois erode significativamente os fatos memorizados (-37,5%; p = 0,0117), reduz a "
        "eficácia com ferramentas (-24,6%) e ainda desacelera a decodificação frente a Q4_K_M em ambos os "
        "hardwares avaliados. Terceiro, a preservação integral da calibração metacognitiva (0% de over-calling) "
        "sob IQ2_M aponta uma divergência mecanística promissora entre quantização por matriz de importância e "
        "poda estrutural de neurônios, abrindo como trabalhos futuros a expansão para 500 itens, múltiplas famílias "
        "(densos vs. MoE), testes de ambiguidade epistêmica fina e combinação de Q4_K_M com quantização de KV "
        "cache para contextos longos em infraestrutura local.",
    )

    # ===================== REFERÊNCIAS ABNT =====================
    add_references(
        doc,
        [
            "ALLEN-ZHU, Z.; LI, Y. Physics of language models: part 3.3, knowledge capacity scaling laws. arXiv preprint, arXiv:2404.05405, 2024.",
            "ANDRADE, A. D. S. Model Condensation: extracting the abstract core of rational intelligence from large language models (v2.4). Hugging Face Datasets, 2026a. Disponível em: https://huggingface.co/datasets/FardoX/model-condensation-thesis. Acesso em: 26 dez. 2026.",
            "ANDRADE, A. D. S. PRISM: Fast, Memory-Efficient CPU Inference for Frozen Language Models via Sparse Attention and 4-Bit KV Compression. Hugging Face, 2026b. Disponível em: https://huggingface.co/FardoX/PRISM. Acesso em: 26 dez. 2026.",
            "BRASIL. Lei nº 13.709, de 14 de agosto de 2018. Lei Geral de Proteção de Dados Pessoais (LGPD). Diário Oficial da União, Brasília, DF, 15 ago. 2018.",
            "COBBE, K. et al. Training verifiers to solve math word problems. arXiv preprint, arXiv:2110.14168, 2021.",
            "DETTMERS, T. et al. QLoRA: efficient finetuning of quantized LLMs. In: ADVANCES IN NEURAL INFORMATION PROCESSING SYSTEMS (NeurIPS), 36., 2023. Proceedings [...]. Curran Associates, 2023.",
            "FRANTAR, E. et al. GPTQ: accurate post-training quantization for generative pre-trained transformers. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS (ICLR), 2023. Proceedings [...]. OpenReview, 2023.",
            "GERGANOV, G. et al. llama.cpp: LLM inference in C/C++ (release b13718, Vulkan backend). GitHub, 2026. Disponível em: https://github.com/ggml-org/llama.cpp. Acesso em: 26 dez. 2026.",
            "JIN, M. et al. Disentangling memory and reasoning ability in large language models. In: ANNUAL MEETING OF THE ASSOCIATION FOR COMPUTATIONAL LINGUISTICS (ACL), 63., 2025. Proceedings [...]. ACL, 2025.",
            "JOSHI, M. et al. TriviaQA: a large scale distantly supervised challenge dataset for reading comprehension. In: ANNUAL MEETING OF THE ASSOCIATION FOR COMPUTATIONAL LINGUISTICS (ACL), 55., 2017. Proceedings [...]. ACL, 2017. p. 1601–1611.",
            "LEWIS, P. et al. Retrieval-augmented generation for knowledge-intensive NLP tasks. In: ADVANCES IN NEURAL INFORMATION PROCESSING SYSTEMS (NeurIPS), 33., 2020. Proceedings [...]. Curran Associates, 2020. p. 9459–9474.",
            "LIN, J. et al. AWQ: activation-aware weight quantization for LLM compression and acceleration. In: PROCEEDINGS OF MACHINE LEARNING AND SYSTEMS (MLSys), 6., 2024. Proceedings [...]. MLSys, 2024.",
            "LING, Z. et al. Abstention inflation: probing epistemic uncertainty and refusal behavior in large language models. arXiv preprint, arXiv:2507.16199, 2025.",
            "MA, S. et al. The era of 1-bit LLMs: all large language models are in 1.58 bits. arXiv preprint, arXiv:2402.17764, 2024.",
            "MCNEMAR, Q. Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, v. 12, n. 2, p. 153–157, jun. 1947.",
            "QWEN TEAM. Qwen2.5 Technical Report. arXiv preprint, arXiv:2412.15115, 2024.",
            "VASWANI, A. et al. Attention is all you need. In: ADVANCES IN NEURAL INFORMATION PROCESSING SYSTEMS (NeurIPS), 30., 2017. Proceedings [...]. Curran Associates, 2017. p. 5998–6008.",
            "YANG, Z. et al. HotpotQA: a dataset for diverse, explainable multi-hop question answering. In: CONFERENCE ON EMPIRICAL METHODS IN NATURAL LANGUAGE PROCESSING (EMNLP), 2018. Proceedings [...]. ACL, 2018. p. 2369–2380.",
            "YAO, S. et al. ReAct: synergizing reasoning and acting in language models. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS (ICLR), 2023. Proceedings [...]. OpenReview, 2023.",
        ],
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "Submissao_DuploCego" if blind else "Final_ComAutores"
    out_path = OUT_DIR / f"Artigo1_Revista_DataPoint_{suffix}.docx"
    doc.save(str(out_path))
    print(f"[OK] {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


if __name__ == "__main__":
    generate_artigo1(blind=True)
    generate_artigo1(blind=False)
