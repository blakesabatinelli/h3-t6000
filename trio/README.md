# Trio

A small language for running AI models on all three engines of an Apple chip at once: the GPU, the CPU's matrix unit (AMX) and the Neural Engine. Around it: a chat, a server and an OpenCode launcher that use it for language models.

You write what one attention head does and what one feed-forward unit does. `programs/h3_layer.trio` is a whole layer of a 33B video model in 9 statements, `programs/qwen3_layer.trio` one of a language model. The compiler works out everything else.

**Measured on a MacBook Pro with an M1 Pro and 16 GB, on battery, macOS 27.2**

| | MLX | Trio | |
|---|---:|---:|---:|
| A 27B model with ternary weights reads 2,048 tokens | 61 tokens/s | 176 tokens/s | 2.9x |
| The same model writes a short answer | 14.2 tokens/s | 24.3 tokens/s | 1.7x |
| Layers of an 8B model with 4 bits read 2,048 tokens | 309 tokens/s | 656 tokens/s | 2.1x |
| Layers of an 8B model with 4 bits read 8,192 tokens | 274 tokens/s | 541 tokens/s | 2.0x |

The 27B model is [Loyal 6GB](https://huggingface.co/netprojects/Loyal-6GB-MLX). Its scores for the next word differ from MLX's by 0.41% after reading and by 0.11% while writing. Over six questions it wrote 26 tokens a second on average, and exactly the words it writes one at a time. The 8B layers have made-up weights, so the last two rows are about speed only.

**You need** a Mac with Apple silicon, Apple's command line tools (`xcode-select --install`) and [uv](https://docs.astral.sh/uv). Trio was made for the M1 Pro and measured on nothing else so far. It talks to the matrix unit and the Neural Engine in ways Apple does not document, so a macOS update can break it.

## Language models

    ./llm chat  netprojects/Loyal-6GB-MLX              talk to it in the terminal
    ./llm code  netprojects/Loyal-6GB-MLX              OpenCode with it, in the folder you are in
    ./llm serve netprojects/Loyal-6GB-MLX              for other programs, with OpenAI's interface: http://127.0.0.1:8080/v1
    ./llm ask   MODEL --text notes.txt "What did we decide?"
    ./llm bench MODEL                                  what is faster than mlx_lm alone, and is it still right?

MODEL is a folder or a name on Hugging Face in MLX's format; it is downloaded the first time. Every model `mlx_lm` knows works. Trio reads the prompts of these:

| Models | Weights | Layers |
|---|---|---|
| Qwen3, Llama, Mistral | 4 or 8 bits | `programs/qwen3_layer.trio`, `programs/llama_layer.trio` |
| Qwen 3.5 to 3.8 | 4 or 8 bits | three layers with a memory that goes from word to word (`programs/qwen35_linear.trio`), then one that looks back (`programs/qwen35_full.trio`) |
| ternary packs of these (Loyal 6GB, Bonsai 27B) | -1, 0 and 1, stored spun | the same programs; the compiler sees that a matrix is stored spun and spins what it is multiplied with |

**Reading.** No text is read twice. What was read stays in memory for the next question and on the SSD for the next start, bit for bit. Matrices of -1, 0 and 1 are repacked when the model is loaded: five weights in a byte instead of four, and products that look sums up instead of multiplying (`five.py`). `--mlx` leaves the reading to mlx_lm, `--as-is` keeps MLX's format.

**Writing with guesses.** To write a word, the GPU reads every weight of the model once. Most of that time is spent on reading, not on arithmetic, so the same weights can check four words for about one and a half times the price of one. The guesses come from a small layer that Qwen trained together with the model (`guesser.py`, 239 MB, `--guesser mlx-community/Qwen3.8-27B-MTP-4bit` downloads it once), or from the text itself where the answer repeats something. The model decides: a guess is used only if the model would have written it, and with random choice every word still comes out with exactly the chance the model gives it. How many words a step checks follows from how often the guesses are right. `--plain` writes one word at a time.

**Memory.** A 27B model takes 7 GB, so on a Mac with 16 GB every copy counts. MLX and Trio use the same weights where they lie, and only the one that is working asks the GPU to keep them ready. A long text is in memory once: what the layers remember of it goes back and forth between the two. Five minutes after the last answer other programs may have the memory. If the server breaks anyway, it starts again by itself, and what it had read is still on the SSD.

**OpenCode.** `llm code MODEL` starts the model, opens OpenCode in the folder you are in, and stops the model when OpenCode is closed. The first time it adds one provider, "This Mac (Trio)", to OpenCode's settings; the file as it was stays next to it as `opencode.json.before-trio`. OpenCode sends about 7,000 tokens of instructions with every question. The model reads them once, which takes most of a minute; after that they come from memory or the SSD. What the model did last is at the end of `build/server.log`.

## The language

- **Lanes.** Whatever is written inside `each` needs nothing from the other lanes until it is added up with `+=`, so heads and units can go to any engine in any order.
- **Rows.** The program says which rows a value needs. Only `look` needs others. So rows are cut into blocks, and block 1 goes on to the feed-forward part and the next layer while the heads still look for block 6. Where heads only look back, blocks never wait for each other.
- **What is kept.** Keys and values of earlier rows never change again when heads only look back. The compiler sees that and keeps them. Nobody told it about a KV cache.
- **Who does what.** Nobody has a fixed share. Every engine takes the next piece it is relatively best at, by the speeds measured while running: the Neural Engine whole blocks of products, the CPU attention, the GPU products and whatever would be finished last.
- **Proof.** Before a plan runs, it is checked that no two pieces that could run at the same time touch the same memory.

`uv run --with numpy python trio.py show programs/h3_layer.trio` prints what the compiler found.

## The Neural Engine's arithmetic

It takes and gives 16-bit numbers, but it does not add up in them. Every product becomes the nearest whole multiple of 2^-16, and is dropped if the exponents of its two factors add up to less than -16. The sum is rounded to 16 bits at the end. This describes 4,096 of 4,096 results on an M1 Pro bit for bit. So numbers must not be small: the compiler scales every row of the heads' answers by a power of two, and weights by another one, and takes both back afterwards. Without that the layers of an 8B language model were 60 to 80% wrong, with it 0.3%.

## Tests

Every number above comes from one of these. They print what they find and keep it in `results/`.

| Script | What it answers | Time |
|---|---|---|
| `run_llm.sh` | Is every set of engines right, and how fast do the layers of an 8B model read? Made-up weights | 3 minutes |
| `run_model.sh MODEL` | A real model, layer by layer against mlx_lm, on every set of engines, and how fast both are | 5 minutes |
| `run_write.sh MODEL` | Writing with guesses: the same words, and how much faster? | 6 minutes |
| `run_guess.sh MODEL` | How often is the small layer right? | 4 minutes |
| `run_search.sh` | The Mac finds its own fastest way to multiply; the models use it from then on | 4 minutes |
| `run_ternary.sh` | Ternary weights: look up, shuffle or multiply? | 1 minute |
| `run_speed.sh MODEL` | What could make a step faster still? | 6 minutes |
| `run_trio.sh` | The video model, against the engine that was written for it by hand. Needs h3-t6000 | 10 minutes |

## Files

| File | What it does |
|---|---|
| `trio.py` | the language, and an exact 32-bit interpreter that every result is checked against |
| `engine.py` | the compiler: steps, GPU programs, blocks, the plan and its proof |
| `rt/trio_rt.mm` | the runtime: three engines taking work from one list |
| `rt/trio.metal` | GPU: unpacking weights, products, attention |
| `rt/look_cpu.c`, `rt/look_cpu_d.h` | attention on the CPU's matrix unit; smaller 16-bit scores by centering the keys first, which changes nothing in exact math |
| `rt/trio_cpu.c` | the CPU unpacks its weights itself |
| `rt/h3/` | how to talk to the Neural Engine and the matrix unit, from h3-t6000 |
| `models.py`, `h3.py` | which programs the layers of a model are, and where its weights lie: mlx_lm's models, and the video model |
| `five.py` | ternary matrices for mlx_lm: the format, and the GPU programs that write with it |
| `once.py` | matrices with 4 or 8 bits: two or three rows are multiplied while the weights are read once |
| `guesser.py`, `writer.py` | the small layer that guesses, and the steps that check its guesses and take back what was wrong |
| `llm.py`, `opencode.py` | chat, server and questions, and what was read before; OpenCode |

## Trio and h3-t6000

Trio grew out of [h3-t6000](https://github.com/blakesabatinelli/h3-t6000), an engine for one video model, and is still part of it as the folder `trio/`. That project is about video on a laptop. This one is about writing down any model once and letting three engines share it. The six files in `rt/h3/` are copies; everything else here is Trio's own.
