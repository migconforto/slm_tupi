# Tradução Tupi-Português via *small language model*

[English](README.md) · **Português**

Projeto de Mestrado (PUC-Rio) sobre a destilação de conhecimento de LLMs aplicada à tradução automática para línguas de baixo recurso (*Low-Resource Languages*, LRLs), com foco no par **Tupi Antigo → Português brasileiro**.
O trabalho tem como base o artigo *"Are Small Language Models the Silver Bullet
to Low-Resource Languages Machine Translation?"* (LoResMT 2026) expandido para o Tupi, avaliando o
*fine-tuning* supervisionado (SFT) com **LoRA/PEFT** sobre o modelo **Qwen2.5-3B-Instruct**, repetido com **cinco sementes aleatórias**.

<p align="center">
  <img src="assets/fluxogram.png" alt="Fluxo metodológico: dados históricos e sintéticos, rótulos do professor, ajuste fino supervisionado do aluno e avaliação">
</p>

---

## Sumário

- [Visão geral](#visão-geral)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Dados](#dados)
- [Como treinar (SFT)](#como-treinar-sft)
- [Inferência](#inferência)
- [Resultados](#resultados)
  - [Treinamento e custo computacional](#treinamento-e-custo-computacional)
  - [Protocolo de avaliação](#protocolo-de-avaliação)
  - [O aluno ajustado nas cinco sementes](#o-aluno-ajustado-nas-cinco-sementes)
  - [Antes e depois do ajuste fino](#antes-e-depois-do-ajuste-fino)
  - [Frases históricas e sintéticas](#frases-históricas-e-sintéticas)
  - [Comparação com o modelo-professor](#comparação-com-o-modelo-professor)
  - [LLM-as-a-Judge](#llm-as-a-judge)
  - [Análise qualitativa](#análise-qualitativa)
  - [Limitações e próximos passos](#limitações-e-próximos-passos)

---

## Visão geral

Línguas de baixo recurso apresentam desafios importantes para o Processamento de
Linguagem Natural (PLN) devido à escassez de dados paralelos. Este projeto investiga
se um *Small Language Model* (SLM) de 3B parâmetros, ajustado com *fine-tuning*
paramétrico-eficiente (LoRA), consegue traduzir sentenças do **Tupi Antigo** para o
**Português brasileiro** a partir de um conjunto de dados aumentado
(`dataset_sintetico_aumentado`): frases históricas traduzidas por um modelo-professor (Google Gemini)
e pares sintéticos gerados por *templates* gramaticais. O aluno aprende com as traduções do
professor, e não com as probabilidades internas dele (destilação no nível da sequência).

Componentes principais:

- **Dados:** `script/build_datasets.py` gera o conjunto de treino (rótulos do Gemini + pares sintéticos) e o conjunto histórico com as traduções humanas.
- **Código dos experimentos:** `experiments/tupi_exp/` guarda os perfis dos experimentos (hiperparâmetros e semente) e o tratamento das divisões de cada semente.
- **SFT (treinamento):** `experiments/exp01_hparams/sft_exp01.ipynb`, executado uma vez por semente.
- **Inferência:** `experiments/exp01_hparams/eval_exp01.ipynb` (modelo ajustado) e `experiments/exp01_hparams/inference_base_exp01.ipynb` (modelo sem ajuste, a linha de base *zero-shot*).
- **Avaliação:** `avaliacao_exp01_build.py`, na pasta de *logs* do experimento, calcula as métricas e os testes e gera a planilha de resultados.
- **Utilidades:** `utils/` — limpeza dos dados e construção de *prompts*.

Principais resultados do experimento com cinco sementes (detalhes e ressalvas em [Resultados](#resultados)):

- **O ajuste fino funciona, e o resultado é estável entre as sementes.** Nos mesmos conjuntos de teste, o chrF++ médio do aluno sobe de 8,78 para 61,56 ± 0,93, o TER cai de 323,08 para 48,59 e a nota do LLM-as-a-Judge sobe de 0,010 para 0,592. Todas as métricas melhoram em todos os subconjuntos e nas cinco sementes, e as 24 comparações antes × depois continuam significativas após a correção de Holm. As respostas deixam de repetir a fonte, comentar a tarefa ou recusá-la e passam a seguir o formato da tarefa.
- **O ganho se concentra nas estruturas sintéticas.** O chrF++ chega a 95,34 nas frases sintéticas (89,1% idênticas à referência), mas fica em 12,12 nas históricas (7,89 antes do ajuste). O ganho histórico (+4,24 ± 0,73 pontos) é pequeno, mas significativo em cada uma das cinco sementes. Nas mesmas frases históricas, o professor (Gemini) obtém chrF++ de 39,24: o aluno recupera cerca de 31% dele.
- **O custo é baixo.** Cerca de 14 h 17 min de treino por semente em uma GPU doméstica (RTX 2060, 6 GB), ajustando 3,74% dos parâmetros do modelo.

## Estrutura do repositório

```
slm_tupi/
├── README.md                  # versão em inglês
├── README.pt-BR.md            # este arquivo
├── requirements.txt           # dependências Python
├── .gitignore
│
├── data/                      # datasets (ver data/README.md)
├── splits/                    # ids de treino/teste de cada semente
│
├── experiments/
│   ├── tupi_exp/              # código comum: perfis (config.py) e divisões (splits.py)
│   ├── exp01_hparams/         # experimento descrito neste README
│   │   ├── sft_exp01.ipynb             # SFT de uma semente
│   │   ├── eval_exp01.ipynb            # inferência com o modelo ajustado
│   │   ├── inference_base_exp01.ipynb  # linha de base zero-shot no teste de cada semente
│   │   ├── resume_exp01_seed99.py      # retoma a semente 99 do último checkpoint
│   │   └── logs/exp01_hparams/peft_64_Tu_Po/   # execuções, predições, juiz, avaliação
│   └── exp02_lexicon/, exp03_split_aug/, reports/, tests/   # fora do escopo deste README
│
├── notebooks/                 # configuração exploratória (sft.ipynb, eval_sft.ipynb)
├── script/
│   ├── build_datasets.py      # gera os conjuntos de treino e histórico em data/
│   ├── SFT.py                 # versão em script do treinamento exploratório
│   └── EVAL_SFT.py            # versão em script da avaliação exploratória
│
├── utils/
│   ├── __init__.py
│   ├── utils_train.py         # pre_process (limpeza) e create_prompt
│   └── utils_nlp.py           # normalização de texto para detectar duplicatas
│
├── docs/
│   └── report/
│       └── Relatorio_Final.md # relatório da configuração exploratória
└── assets/                    # figuras
```

## Dados

Os dados ficam em `data/` (detalhes em [data/README.md](data/README.md)). O script `script/build_datasets.py` gera, a partir dos arquivos brutos, dois conjuntos de pares Tupi/Português, com as colunas `input` (Tupi) e `output` (Português):

- **`dataset_sintetico_aumentado.json`: treino do SFT (1.975 pares).**
  - **Histórico rotulado pelo professor (824 pares, ≈ 42%).** Frases extraídas de textos, cartas e obras de referência do Tupi Antigo, majoritariamente traduzidos por Eduardo Navarro (por exemplo, *A vida em Caraguatatuba* e as *Cartas dos Índios Camarões*). O alvo é a tradução gerada pelo modelo-professor (Gemini, *zero-shot*), que é o rótulo da destilação (`fonte = "gemini"`).
  - **Sintético (1.151 pares, ≈ 58%).** Frases geradas pela combinação de um léxico com *templates* gramaticais inspirados no *Método moderno de tupi antigo*, com no máximo 100 frases por *template*. O alvo é a tradução do próprio *template* (`fonte = "sintetico"`).
- **`dataset_historico.json`: referência humana (829 pares).** As mesmas frases históricas com a tradução humana (*gold standard*), ligadas ao conjunto de treino pelo `id`. Cinco delas não têm tradução do Gemini e por isso ficam fora do treino.

Exemplo de registro:

```json
{ "id": "sint_0001", "input": "ixé kunhã", "output": "Eu sou mulher", "fonte": "sintetico" }
```

O script descarta pares vazios e frases em Tupi repetidas. Cada semente tem a sua própria divisão 70/30 dos 1.975 pares (1.382 para treino e 593 para teste), registrada em `splits/seed<N>_train_ids.json` e `splits/seed<N>_val_ids.json`; antes do treino, o notebook do SFT confere o *hash* SHA-256 dos ids do teste. A divisão efetivamente usada é salva na pasta da execução, ao lado dos *checkpoints*, e a inferência lê o teste dessa mesma pasta. No teste, a coluna `Referência` traz a tradução humana nas frases históricas e o rótulo do *template* nas sintéticas. Os testes de sementes diferentes têm entre 164 e 188 frases em comum e, juntos, cobrem 1.654 das 1.975 frases (684 históricas).

## Como treinar (SFT)

1. Gere os conjuntos de dados (só é preciso refazer quando os arquivos brutos mudarem):

```bash
python script/build_datasets.py
```

2. Treine pelo notebook `experiments/exp01_hparams/sft_exp01.ipynb`, uma vez para cada semente. O notebook lê o perfil `exp01_hparams` em `experiments/tupi_exp/config.py`, que define os hiperparâmetros e a semente da execução, e confere o LoRA instanciado contra ele antes de treinar. Os caminhos nos notebooks são absolutos (`D:\Dissertacao\slm_tupi`): ajuste `project_root` e as entradas de `sys.path` para o seu clone.

Configuração, idêntica nas cinco sementes:

| Parâmetro | Valor |
|---|---|
| Modelo base | `Qwen/Qwen2.5-3B-Instruct` (3,09 B parâmetros) |
| Método | LoRA (PEFT), `r = 64`, `lora_alpha = 64` (α/r = 1), `lora_dropout = 0.05`, *bias* não treinado, sem RSLoRA |
| Módulos-alvo | `q,k,v,o_proj`, `gate,up,down_proj` |
| Parâmetros treináveis | 119.734.272 (3,74% dos 3,21 B parâmetros do modelo com adaptadores) |
| Épocas / passos | 3 / 516 (172 por época) |
| Batch | 1 por passo, acúmulo de gradiente de 8 (batch efetivo de 8) |
| Otimizador | AdamW (β₁ = 0,9, β₂ = 0,999, ε = 1e-8), `weight_decay = 0.01`, `max_grad_norm = 1.0` |
| Learning rate | 1e-4, *scheduler* cosseno, `warmup_ratio = 0.05` (26 passos) |
| `max_seq_length` | 128 |
| Precisão | fp32, sem quantização, com *gradient checkpointing* |
| Perda | só na resposta; o *prompt* e a frase em Tupi ficam mascarados |
| `packing` / `group_by_length` | não / sim |
| Sementes | 13, 42, 51, 76 e 99 |
| Divisão | 70% treino / 30% teste, diferente em cada semente |

Em cada execução, a semente controla a divisão treino/teste, a inicialização das matrizes do LoRA, a ordem dos exemplos e o *dropout*; todo o resto é igual. Os exemplos usam o *chat template* do Qwen2.5 (`utils_train.create_prompt`): uma mensagem de sistema (*"Você é um assistente de IA muito útil para traduções."*), uma mensagem do usuário com a instrução (*"Traduza o seguinte texto em Tupi para Português. Não inclua informações adicionais ou conteúdo irrelevante."*) seguida da frase em Tupi, e a resposta do assistente com a tradução. O *padding* usa o *token* de *padding* do próprio Qwen (`<|endoftext|>`), diferente do que fecha a resposta (`<|im_end|>`), para que o fim da resposta continue na perda. A tradução humana nunca é usada no treino.

Cada execução grava em `logs/exp01_hparams/peft_64_Tu_Po/fit_<data>_1.0_dataset_sintetico_aumentado-SEED<N>/`, relativo à pasta do notebook (`experiments/exp01_hparams/`):

- os *checkpoints* do adaptador LoRA ao fim de cada época (`checkpoint-172`, `checkpoint-345` e `checkpoint-516`);
- os *logs* do TensorBoard (`runs/`);
- a divisão usada (`train_dataset.json` e `test_dataset.json`).

O modelo avaliado em cada semente é o do último passo (`checkpoint-516`); o teste nunca é usado para escolher *checkpoint* nem número de épocas. A execução da semente 99 parou no passo 197 e foi retomada do último *checkpoint* completo com `resume_exp01_seed99.py`, que antes confere se os argumentos de treino, o LoRA e a divisão são os da execução interrompida (`--check` faz só essa conferência).

A configuração exploratória (`notebooks/sft.ipynb` e `script/SFT.py`: `r = 128`, `lora_alpha = 8`, *learning rate* de 1e-5, `warmup_ratio = 0.5`, batch de 1) foi executada uma única vez. A configuração final corrige a escala efetiva das atualizações do LoRA (α/r passou de 0,0625 para 1) e reduz à metade o número de parâmetros treináveis (de 239,5 M para 119,7 M).

## Inferência

Antes e depois do ajuste fino, as traduções são geradas pelo mesmo procedimento: o modelo base carregado em 4 bits (NF4, com dupla quantização e cálculo em FP16), o mesmo *prompt* do treino (`utils_train.create_prompt`, com o *chat template* terminando em `<|im_start|>assistant\n`) e geração *greedy* (`do_sample=False`, `max_new_tokens = 50`), sem filtro sobre as respostas. Só o texto gerado é decodificado, e o `repetition_penalty = 1.05` do `generation_config` do Qwen continua valendo.

- **Depois do ajuste:** `experiments/exp01_hparams/eval_exp01.ipynb` carrega o adaptador LoRA de uma execução (`checkpoint-516`) e traduz o teste dessa execução (`run_dir/test_dataset.json`). Basta apontar `run_dir` para a pasta da execução; a semente é lida do sufixo `-SEED<N>`. Saída: `predictions_exp01_hparams-SEED<N>.csv`.
- **Antes do ajuste (linha de base):** `experiments/exp01_hparams/inference_base_exp01.ipynb` roda o modelo sem o adaptador no teste de cada uma das cinco execuções. Como o modelo base é o mesmo em todas as sementes e a geração é determinística, as respostas ficam em um *cache* indexado pelo *prompt* (`cache_inferencia_base.json`): as 2.965 frases de teste correspondem a 1.654 *prompts* distintos, gerados em cerca de 1 h 35 min. Saída: `predictions_base-SEED<N>.csv`.

Os dois arquivos ficam na pasta da execução, com as colunas `Tupi`, `fonte`, `Português_esperado` (referência), `Português_gemini` (tradução do professor, só nas frases históricas), `Português_predito` e `Subconjunto` (`historico` ou `sintetico`); o da linha de base tem também a coluna `id`.

## Resultados

Resultados do experimento `exp01_hparams` (adaptador `peft_64_Tu_Po`, cinco sementes). As métricas por frase e por semente, as comparações antes × depois e histórico × sintético e a distribuição das notas do juiz estão na planilha `avaliacao_exp01_peft_64_Tu_Po.xlsx`, gerada por `avaliacao_exp01_build.py` (ambos em `experiments/exp01_hparams/logs/exp01_hparams/peft_64_Tu_Po/`).

### Treinamento e custo computacional

O gargalo foi a memória: um modelo de 3 B em fp32, sem quantização, chegou a um pico de 14,97 GB reservados contra 6 GB de VRAM, o que forçou o uso de memória compartilhada do sistema e levou o tempo a cerca de 100 s por passo de otimização.

| Item | Valor |
|---|---|
| Tempo de treino por semente | 13 h 41 min a 14 h 35 min (média de 14 h 17 min; ≈ 57 horas de GPU nas quatro execuções)¹ |
| Passos de otimização | 516 por semente |
| GPU | NVIDIA GeForce RTX 2060, 6 GB de VRAM |
| CPU / RAM | AMD Ryzen 5 4500 / 32 GB |
| Pico de memória reservada | 14,97 GB em todas as sementes |
| Parâmetros treináveis (LoRA) | ≈ 119,7 M (3,74% do modelo) |
| Perda média de treino (só na resposta) | 0,927 ± 0,007¹ |
| Software | Python 3.10, PyTorch 2.5.1 (CUDA 12.1), Transformers 4.44.2, TRL 0.9.0, PEFT 0.12.0, bitsandbytes; Windows |

¹ As quatro execuções sem interrupção (sementes 13, 42, 51 e 76). O tempo e a perda registrados na semente 99 cobrem só o trecho retomado.

Em relação à configuração exploratória, o pico de memória passou de 17,68 GB para 14,97 GB, e o tempo por exemplo processado, de 15,8 s para 12,4 s.

### Protocolo de avaliação

- **Teste:** em cada semente, as 593 frases da sua partição de 30% separada antes do treino (entre 233 e 250 históricas). A linha de base é o próprio Qwen2.5-3B-Instruct sem ajuste (*zero-shot*), com a mesma instrução de tradução e as mesmas frases. Cada condição tem 2.965 predições (1.203 históricas e 1.762 sintéticas), pareadas por frase.
- **Referências:** tradução humana nas frases históricas e rótulo do *template* nas sintéticas.
- **Métricas:** BLEU (NLTK, por frase, suavização *method 1*), chrF e chrF++ (sacreBLEU), TER (sacreBLEU), ROUGE-L (F1), Jaccard e acerto exato (EM), calculadas por frase sobre predições e referências normalizadas (caixa baixa, pontuação e caracteres especiais trocados por espaço, espaços colapsados) e depois promediadas. BLEU, ROUGE-L e Jaccard estão na escala 0–1; chrF, chrF++ e TER, na escala 0–100. O TER mede esforço de edição (**menor é melhor**) e pode passar de 100 quando a predição é bem mais longa que a referência.
- **LLM-as-a-Judge:** Claude Opus 5.5 (Anthropic), com o mesmo modelo e a mesma rubrica nas duas condições. Para cada predição, o juiz recebe a frase em Tupi (como contexto), a referência e a predição, e dá uma nota de adequação semântica da predição de 0 a 1, em passos de 0,1 (rubrica abaixo). Predições idênticas à referência após a normalização recebem 1,0 automaticamente; cada uma das demais triplas distintas (fonte, referência, predição) é julgada uma vez (1.339 depois do ajuste e 1.653 antes), e a nota é reaproveitada onde a tripla se repete. Notas: `judge_scores.csv` (depois) e `base_judge_scores.csv` (antes).
- **Estatística:** em cada semente, cada métrica é a média sobre as frases; entre as sementes, as cinco médias são resumidas por média, desvio-padrão (DP), intervalo de confiança de 95% (*t* de Student, 4 graus de liberdade) e coeficiente de variação (CV). Antes × depois: teste de postos sinalizados de Wilcoxon sobre as diferenças por frase em cada semente, com a correlação rank-bisserial pareada (*r*<sub>rb</sub>) como tamanho de efeito, e teste *t* de uma amostra sobre os cinco ganhos médios, com correção de Holm para as 24 comparações (8 métricas × 3 subconjuntos). Histórico × sintético: teste U de Mann–Whitney em cada semente e teste *t* sobre as cinco diferenças. Professor × aluno: Wilcoxon pareado em cada semente e teste *t* pareado entre as sementes. Concordância entre o juiz e as métricas: correlação de Spearman.

| Nota do juiz | Critério |
|---|---|
| 1,0 | Mesmo sentido da referência; aceitam-se sinônimos e diferenças triviais de ordem ou concordância. |
| 0,7–0,9 | Essencialmente correta, com desvio menor: tempo verbal, número, artigo, uma palavra secundária ou um termo em Tupi não traduzido. |
| 0,4–0,6 | Parcialmente correta: o núcleo do sentido é preservado, mas um elemento importante está errado ou ausente. |
| 0,1–0,3 | Poucos elementos corretos; sentido majoritariamente errado. |
| 0,0 | Sem relação com a referência ou com sentido oposto. |

### O aluno ajustado nas cinco sementes

Aluno ajustado no teste de cada semente (*n* = 593). "Juiz" é a nota média do LLM-as-a-Judge; EM é a porcentagem de traduções idênticas à referência.

| Semente | BLEU | chrF | chrF++ | TER ↓ | ROUGE-L | Jaccard | EM (%) | Juiz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 13 | 0,521 | 61,23 | 60,28 | 50,45 | 0,593 | 0,569 | 51,9 | 0,580 |
| 42 | 0,533 | 62,52 | 61,56 | 48,85 | 0,603 | 0,581 | 53,5 | 0,591 |
| 51 | 0,542 | 63,59 | 62,63 | 49,14 | 0,615 | 0,593 | 54,5 | 0,605 |
| 76 | 0,535 | 63,16 | 62,23 | 45,75 | 0,615 | 0,590 | 52,4 | 0,599 |
| 99 | 0,535 | 62,03 | 61,12 | 48,74 | 0,600 | 0,579 | 54,1 | 0,587 |
| **Média** | **0,533** | **62,51** | **61,56** | **48,59** | **0,605** | **0,582** | **53,3** | **0,592** |
| DP | 0,008 | 0,93 | 0,93 | 1,73 | 0,010 | 0,010 | 1,1 | 0,010 |
| IC 95%, inferior | 0,523 | 61,35 | 60,41 | 46,44 | 0,593 | 0,570 | 51,9 | 0,580 |
| IC 95%, superior | 0,543 | 63,66 | 62,72 | 50,73 | 0,618 | 0,594 | 54,6 | 0,605 |
| CV (%) | 1,5 | 1,5 | 1,5 | 3,6 | 1,7 | 1,7 | 2,0 | 1,7 |

- **O resultado é estável.** A melhor e a pior semente diferem em 2,36 pontos de chrF++ e 0,025 na nota do juiz, e o CV fica entre 1,5% e 1,7% nas métricas de similaridade e no juiz (3,6% no TER). Como cada semente tem teste e inicialização próprios, o resultado não depende de uma divisão específica nem de uma execução favorável.
- **O comportamento mudou por completo.** Antes do ajuste, nas 1.654 frases distintas, as respostas tinham em média 11,0 palavras (as referências, 5,3) e raramente se limitavam à tradução: 59% repetiam a frase em Tupi, na íntegra ou com grafia alterada; 37% comentavam a tarefa (247 começam com "A tradução do texto tupi para português"); e 13% diziam que não era possível traduzir ou que o texto não era Tupi. Só uma tradução era idêntica à referência, e 91,8% receberam nota zero do juiz. Depois do ajuste, nenhuma das 2.965 predições tem quebras de linha, comentários, recusas ou respostas vazias, só 20 repetem a fonte, e o tamanho médio (5,40 palavras) é praticamente o das referências (5,35).

### Antes e depois do ajuste fino

Aluno antes do ajuste fino (*zero-shot*) → depois dele, nos mesmos conjuntos de teste: média das cinco sementes (593 frases por semente).

| Métrica | Global | Histórico | Sintético |
|---|---|---|---|
| BLEU | 0,006 → 0,533 | 0,005 → 0,018 | 0,006 → 0,885 |
| chrF | 10,93 → 62,51 | 9,86 → 14,31 | 11,66 → 95,43 |
| chrF++ | 8,78 → 61,56 | 7,89 → 12,12 | 9,40 → 95,34 |
| TER ↓ | 323,08 → 48,59 | 493,60 → 112,49 | 206,32 → 4,93 |
| ROUGE-L | 0,052 → 0,605 | 0,035 → 0,087 | 0,064 → 0,959 |
| Jaccard | 0,020 → 0,582 | 0,015 → 0,051 | 0,024 → 0,945 |
| EM (%) | 0,0 → 53,3 | 0,1 → 0,8 | 0,0 → 89,1 |
| Juiz | 0,010 → 0,592 | 0,010 → 0,067 | 0,010 → 0,951 |

As 24 comparações são significativas após a correção de Holm (teste *t* sobre os cinco ganhos por semente): *p*<sub>Holm</sub> < 0,001 no conjunto global e no sintético, e entre < 0,001 e 0,010 no histórico. O ganho aponta para melhora nas cinco sementes, e o Wilcoxon por semente é significativo em todos os casos, exceto no EM histórico. As grandes variações relativas de BLEU, ROUGE-L, Jaccard, EM e da nota do juiz vêm em parte da linha de base próxima de zero.

![chrF++ e nota do LLM-as-a-Judge antes e depois do ajuste fino, no conjunto global e por subconjunto, com a média das cinco sementes e o valor de cada semente](assets/fig_antes_depois.png)

Comparação pareada em cada semente. Δ é o ganho médio por frase (depois − antes), com a correlação rank-bisserial entre parênteses; no conjunto global, *n* = 593 em todas as sementes. O Wilcoxon é significativo em todas as células (maior *p*-valor: 6,7 × 10⁻⁷). A última linha traz o *p*-valor do teste *t* sobre os cinco Δ, sem correção.

| Semente | Global: Δ chrF++ (*r*<sub>rb</sub>) | Global: Δ juiz (*r*<sub>rb</sub>) | Histórico: *n* | Histórico: Δ chrF++ (*r*<sub>rb</sub>) | Histórico: Δ juiz (*r*<sub>rb</sub>) |
|---|---:|---:|---:|---:|---:|
| 13 | +51,89 (0,92) | +0,572 (1,00) | 250 | +4,95 (0,56) | +0,064 (0,93) |
| 42 | +52,53 (0,91) | +0,581 (1,00) | 241 | +3,29 (0,43) | +0,046 (0,91) |
| 51 | +53,87 (0,94) | +0,593 (1,00) | 233 | +4,77 (0,61) | +0,062 (0,89) |
| 76 | +53,35 (0,90) | +0,589 (1,00) | 233 | +4,52 (0,38) | +0,065 (0,94) |
| 99 | +52,27 (0,91) | +0,575 (0,99) | 246 | +3,64 (0,50) | +0,048 (0,87) |
| **Média** | **+52,78 (0,92)** | **+0,582 (1,00)** | – | **+4,24 (0,50)** | **+0,057 (0,91)** |
| DP | 0,81 | 0,009 | – | 0,73 | 0,009 |
| *p* (*t*) | 1,3 × 10⁻⁸ | 1,4 × 10⁻⁸ | – | 2,0 × 10⁻⁴ | 1,5 × 10⁻⁴ |

- **A melhora é ampla e significativa.** No conjunto global, o ganho de chrF++ é de +52,78 ± 0,81 pontos, com Wilcoxon significativo em todas as sementes (maior *p*-valor: 7,1 × 10⁻⁸¹), em média 86,4% das frases com nota maior depois do ajuste e efeito grande (*r*<sub>rb</sub> ≥ 0,90 em todas as sementes). Nas frases sintéticas, 99,9% melhoram.
- **Nas frases históricas, o ganho é pequeno, mas consistente.** O chrF++ vai de 7,89 para 12,12 (+4,24 ± 0,73 pontos; IC 95%: 3,33 a 5,14), com significância em cada uma das cinco sementes, e o teste *t* sobre os cinco Δ rejeita o ganho nulo (*t* = 12,99; *p*<sub>Holm</sub> = 0,0011). O ganho não é uniforme: 66,6% das frases históricas melhoram em chrF++ e 32,1% pioram. Na nota do juiz, 29,3% melhoram e só 1,7% pioram (+0,057): as repetições da fonte tinham alguma sobreposição de caracteres com a referência sem serem traduções, e o juiz já lhes dava zero.
- **A replicação importa para efeitos pequenos.** O ganho histórico variou de +3,29 a +4,95 pontos de chrF++ entre as sementes, de modo que uma única execução poderia subestimá-lo ou superestimá-lo em até 22%. O EM histórico sobe de 0,08% para 0,83% (de uma a três frases por semente): nenhum Wilcoxon por semente é significativo (maior *p*-valor: 0,56), mas, como o Δ é positivo nas cinco sementes, o teste entre execuções é (*p*<sub>Holm</sub> = 0,0099).
- **O ajuste fino cria a diferença entre os subconjuntos.** O ganho de chrF++ é de 85,94 pontos nas frases sintéticas, contra 4,24 nas históricas (diferença de 81,70 ± 1,24 entre as sementes, *p* < 10⁻⁷). Antes do ajuste, os dois subconjuntos eram praticamente indistinguíveis (nota do juiz de 0,010 em ambos; *p* = 0,99).

### Frases históricas e sintéticas

Aluno ajustado por subconjunto: média ± DP das cinco sementes (por semente, entre 233 e 250 frases históricas e entre 343 e 360 sintéticas); o *p* é do teste *t* sobre as cinco diferenças.

| Métrica | Histórico | Sintético | *p* (*t*) |
|---|---:|---:|---:|
| chrF++ | 12,12 ± 0,50 | 95,34 ± 0,72 | 1,0 × 10⁻⁸ |
| TER ↓ | 112,49 ± 3,36 | 4,93 ± 0,76 | 3,1 × 10⁻⁷ |
| Juiz | 0,067 ± 0,007 | 0,951 ± 0,007 | 1,3 × 10⁻⁸ |
| EM (%) | 0,8 ± 0,3 | 89,1 ± 2,3 | 1,6 × 10⁻⁷ |

- **O aluno aprendeu os padrões composicionais controlados.** As frases sintéticas do teste são combinações novas de estruturas e palavras vistas no treino, isto é, vêm da mesma distribuição dos exemplos de treino. As frases históricas, de grafia variável, sentido denso e estruturas em grande parte únicas, tendem a conter estruturas e palavras não vistas: 87,9% das 1.203 predições históricas têm chrF++ abaixo de 20, e só 1,7% chegam a 50 ou mais.
- **A diferença é significativa em todas as métricas**, tanto em cada semente (Mann–Whitney, maior *p*-valor de 6,8 × 10⁻¹⁰⁵ no chrF++) quanto entre as sementes. A variação entre sementes é relativamente maior no subconjunto histórico (CV de 4,1% no chrF++, contra 0,8% no sintético), já que poucas frases corretas a mais deslocam a média.
- **O resultado global é uma média ponderada de dois regimes.** As frases sintéticas são cerca de 60% de cada teste, e os números globais devem ser lidos com essa ressalva.

### Comparação com o modelo-professor

Para dimensionar o resultado, o professor (Gemini, *zero-shot*, sem nenhuma adaptação ao Tupi Antigo) foi avaliado com a mesma normalização e as mesmas métricas nas 684 frases históricas da união dos cinco testes: chrF++ de 39,78 (chrF de 41,77), TER de 77,81, BLEU de 0,117 e 13,9% de traduções idênticas à referência, com respostas do tamanho esperado (4,2 palavras, contra 4,0 nas referências). A comparação justa é a pareada, nas frases históricas do teste de cada semente (média ± DP entre as sementes):

| Frases históricas do teste | Professor (Gemini) | Aluno antes do ajuste | Aluno depois do ajuste | Aluno × professor |
|---|---:|---:|---:|---:|
| chrF++ | 39,24 ± 1,40 | 7,89 ± 0,45 | 12,12 ± 0,50 | 13,65 ± 0,88 |
| TER ↓ | 78,6 ± 2,0 | 493,6 ± 50,1 | 112,5 ± 3,4 | – |
| EM (%) | 13,4 ± 0,5 | 0,1 ± 0,2 | 0,8 ± 0,3 | – |

As três primeiras colunas são medidas contra a referência humana; *Aluno × professor* mede a semelhança entre a tradução do aluno ajustado e a do professor.

- **O professor está bem à frente no material histórico.** Ele obtém chrF++ maior em 85,5% das frases, em média, com diferenças significativas em todas as sementes (Wilcoxon, maior *p*-valor de 1,4 × 10⁻³⁰) e entre as sementes (teste *t* pareado, *p* < 10⁻⁵). O ajuste fino reduziu a distância de chrF++ de 31,4 para 27,1 pontos: o aluno recupera cerca de 31% do chrF++ do professor (20% antes do ajuste).
- **O aluno não reproduz o professor em frases não vistas.** Embora seja treinado com os rótulos do professor, a semelhança entre aluno e professor (chrF++ de 13,65) é só um pouco maior que a entre aluno e referência. Com cerca de 580 frases históricas de treino por semente, o aluno não chega a reproduzir o comportamento de tradução do professor além dos exemplos vistos.
- **O professor também não é um teto alto.** 34,1% de suas traduções têm chrF++ abaixo de 20: a supervisão destilada é ruidosa, e dificilmente um aluno supera a qualidade dos rótulos que recebe.

### LLM-as-a-Judge

![Distribuição das notas do LLM-as-a-Judge antes e depois do ajuste fino, nas predições das cinco sementes, nos subconjuntos histórico e sintético](assets/fig_dist_juiz.png)

- **Antes do ajuste, quase tudo recebe zero.** 93,1% das traduções históricas e 90,9% das sintéticas receberam nota zero, e a nota mais alta foi 0,6.
- **Depois do ajuste, os subconjuntos se separam.** 89,4% das traduções sintéticas recebem a nota máxima. Nas históricas, 68,8% ainda recebem zero, 27,2% ficam entre 0,1 e 0,3 e só 1,3% chegam a 0,7 ou mais: as traduções passam a acertar elementos isolados, como uma palavra ou a estrutura geral, sem preservar o sentido da frase.
- **O juiz concorda com as métricas nos extremos e se afasta delas nos casos intermediários.** Depois do ajuste, a correlação de Spearman entre a nota e o chrF++ é de 0,96 no conjunto global, 0,98 nas frases sintéticas, 0,52 nas históricas e 0,69 nas 1.385 predições não idênticas à referência (0,26 antes do ajuste; 0,82 com as duas condições juntas). O juiz deu a nota máxima a 7 predições não idênticas com o mesmo sentido (por exemplo, "por fim a moça veio nos ajudar" para "finalmente a moça veio nos ajudar"), crédito parcial a traduções históricas próximas no sentido ("Conheci muitos cristãos" para "Conhecia muitos brancos": nota 0,6, chrF++ de 38,6) e zero às alucinações fluentes, que as métricas de sobreposição nem sempre distinguem de erros menores.

### Análise qualitativa

Exemplos representativos antes e depois do ajuste fino (FT). A predição antes do FT é a mesma em todas as sementes em que a frase aparece (`[…]` indica resposta longa abreviada); a semente da predição depois do FT está entre parênteses, e a última coluna é a nota do juiz para ela (as predições antes do FT receberam 0,0 ou 0,1).

| Padrão | Fonte (Tupi) | Referência | Antes do FT | Depois do FT (semente) | Juiz |
|---|---|---|---|---|---|
| Melhoria clara | `abá kapibara oîpsyky paranãpe` | o homem capturou a capivara no mar | Abá kapíbara ó ipysky paranápe | o homem capturou a capivara no mar (76) | 1,0 |
| Erro lexical | `îagûara osó ka'a rupi` | a onça foi pela mata | Iapê-uá: "O gato está no galho da árvore." | a jacaré foi pela mata (76) | 0,7 |
| Acerto parcial (histórica) | `pytunybo` | pelas noites | tupiboy | noite (99) | 0,6 |
| Acerto parcial (histórica) | `Agoacem apyába cetà;` | Achei muitos índios. | Agora vamos lá, traduzir: […] A tradução é: "Vamos começar a contar". | Encontrei o ladrão; (76) | 0,3 |
| Instabilidade entre sementes | `Mocõi ruão peça aipyçó,` | Duas peças de Ruão estendi | Moço, peça aipyçó. | Dei-lhe muitas coisas, (13); Certamente não se deve dar nada grátis, (51); Apenas uma canoa, (76) | 0,0 |
| Alucinação fluente | `Xe py'a xe 'anga eîar nde mba'eramo taûîé.` | Toma logo meu coração e minha alma como coisas tuas. | Xa pya xa 'anga eíar na dáiê. | Eu ensino a todos sobre o mal que me fez. (99) | 0,0 |
| Palavra isolada | `sarigûeîa` | gambá | saringueiro | sarigûeîa (13); noite (99) | 0,0 |
| Interrogativa curta | `umãba'epe?` | qual? | O que você disse parece ser uma frase em tupi […] significa "Como você está?" […] | por quê? (13); onde? (99) | 0,1; 0,2 |

- **Melhoria clara.** Nas frases de estrutura composicional regular, típicas dos dados sintéticos, o modelo sem ajuste apenas reescrevia a fonte com grafia alterada; o modelo ajustado reproduz a referência. O padrão é estável: das frases sintéticas presentes no teste de duas ou mais sementes, 81,4% recebem exatamente a mesma tradução em todas elas.
- **Erro lexical.** Com frequência, o modelo acerta a estrutura, mas troca uma palavra por outra do mesmo campo semântico (*onça* → *jacaré*; *lobo-guará* → *animal doméstico* ou *gado*): ele aprendeu os *templates* com mais solidez do que as correspondências lexicais individuais. Em 4 das 2.965 predições, o modelo passou para o inglês (por exemplo, "encontrei aquele snake").
- **Acertos parciais em frases históricas.** Uma pequena parte das traduções históricas preserva parte do sentido ("noite" para *pytunybo*; o verbo e a estrutura, mas não o objeto, em "Encontrei o ladrão"). Casos como "Eu sou um verdadeiro tupinambá" para "Eu sou o grande tupinambá" (nota 0,7) mostram que o modelo consegue traduzir frases históricas curtas e transparentes, mas são exceção.
- **Alucinação fluente e respostas-padrão.** Nas frases históricas mais complexas, o modelo ajustado produz traduções gramaticais e plausíveis, porém sem relação com a fonte, um erro que só quem lê Tupi percebe. Ele também repete a mesma resposta para fontes diferentes: em cada semente, de 15,2% a 35,4% das predições históricas coincidem com a predição de pelo menos uma outra frase (na semente 99, "fui pelo caminho da roça" foi produzida para 11 frases diferentes). Essas respostas-padrão mudam de uma semente para outra: das frases históricas presentes em dois ou mais testes, só 4,8% recebem a mesma tradução em todos eles.
- **Palavras isoladas e interrogativas curtas.** Cerca de 23% das frases históricas avaliadas são palavras isoladas, muitas vezes tiradas de dicionários. Nelas, o aluno tende a responder com palavras frequentes no treino ("noite", "companheiro") ou a copiar a palavra em Tupi (12 predições históricas repetem a fonte literalmente). As interrogativas curtas são mapeadas para um pequeno repertório de perguntas frequentes ("por quê?", "onde?"). Em itens tão curtos, qualquer divergência lexical zera as métricas de sobreposição.

### Limitações e próximos passos

- **Poucas referências, e curtas.** Há uma única referência por frase, com 5,4 palavras em média (4,1 nas históricas), e a morfologia aglutinante e a variação ortográfica do Tupi Antigo reduzem a sobreposição mesmo em traduções corretas. A comparação entre cenários, feita nas mesmas condições, é válida, mas os valores absolutos não medem qualidade linguística.
- **Referência heterogênea.** O teste mistura traduções históricas, às vezes interpretativas, com rótulos sintéticos que herdam pequenas falhas dos *templates* (por exemplo, "aquele moça"), o que introduz ruído na avaliação.
- **Execuções não totalmente independentes.** Os testes de sementes diferentes se sobrepõem em parte (de 164 a 188 frases em comum).
- **Precisão diferente no treino e na inferência.** O treino usou pesos em fp32, e a inferência, nas duas condições, o modelo base em 4 bits, o que pode introduzir pequenas diferenças em relação ao modelo treinado. O limite de 50 *tokens* corta parte das respostas longas da linha de base, de modo que o TER subestima o excesso de texto delas.
- **Escopo restrito.** Uma direção (Tupi → Português), um aluno, um professor e uma configuração de hiperparâmetros, sem ablações que isolem o efeito dos rótulos do professor, dos dados sintéticos e do LoRA.
- **Um único juiz.** O juiz é um único modelo, cuja avaliação depende da rubrica e pode ter vieses próprios; as duas condições foram julgadas em datas diferentes, com o mesmo modelo e a mesma rubrica, e as traduções do professor não foram julgadas.
- **Sem avaliação humana.** Não houve avaliação sistemática por especialistas em Tupi Antigo, o que pesa por causa das alucinações fluentes.

Próximos passos: incluir no *prompt* um pequeno glossário com os significados das palavras da frase de origem, extraídos de dicionários de Tupi Antigo, tanto no treino quanto na inferência (o que também pode melhorar os rótulos do professor); ampliar a parte histórica do conjunto de dados; *full fine-tuning* do mesmo modelo, para separar o efeito do LoRA do efeito da escassez de dados; uma etapa de aprendizado por reforço após o SFT, com recompensa que penalize traduções sem relação com a fonte (para a qual o LLM-as-a-Judge pode contribuir); e a tradução na direção inversa (Português → Tupi Antigo), além da tradução em três etapas (Tupi Antigo → Tupi → Português). Essas extensões devem ser avaliadas com o mesmo protocolo de múltiplas sementes, pois os efeitos esperados nas frases históricas são da mesma ordem de grandeza da variação entre execuções.
