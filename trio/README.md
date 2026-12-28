# Trio

A small language for running AI models on all three engines of an Apple chip at once: the GPU, the CPU's matrix unit (AMX) and the Neural Engine. Around it: a chat, a server and an OpenCode launcher that use it for language models.

You write what one attention head does and what one feed-forward unit does. `programs/h3_layer.trio` is a whole layer of a 33B video model in 9 statements, `programs/qwen3_layer.trio` one of a language model. The compiler works out everything else.

**Measured on a MacBook Pro with an M1 Pro and 16 GB, macOS 27.2**

| Tokens a second | MLX | Trio | |
|---|---:|---:|---:|
| A 27B model with ternary weights reads 2,048 tokens | 61 | 176 | 2.9x |
| It writes code | 14.2 | 62 | 4.4x |
| It writes a story | 14.2 | 37 | 2.6x |
| It writes a text again that it has just read | 14.2 | 96 | 6.8x |
| It answers 24 questions of seven kinds, words chosen at random as its makers recommend | 14.2 | 56 | 3.9x |
| Layers of an 8B model with 4 bits read 2,048 tokens | 309 | 656 | 2.1x |
| Layers of an 8B model with 4 bits read 8,192 tokens | 274 | 541 | 2.0x |

The 27B model is [Loyal 6GB](https://huggingface.co/netprojects/Loyal-6GB-MLX). Trio writes what the model writes: in the texts of `run_fast.sh` always the likeliest word, the same as one at a time, until two are equally likely; and with random choice every word has the chance the model gives it. The chances are nearly those MLX computes: over 400 words of real text, after 2,048 others, 1.9462 against 1.9452 nats a word, and one of the 400 likeliest words is another one. MLX is mlx_lm as it is, which writes one word at a time, always equally fast. The 8B layers have made-up weights, so the last two rows are about speed only.

mlx_lm as it is takes 2.3 seconds to the first word of a short answer, Trio 0.3 to 0.4. For a question about a text of 6,029 tokens, Trio's first word comes after 38 seconds. mlx_lm with its own settings ran out of memory there, six times out of six (`run_stock.sh`).

**You need** a Mac with Apple silicon, macOS 15 or newer, Apple's command line tools (`xcode-select --install`) and [uv](https://docs.astral.sh/uv). For the 27B model also 16 GB of memory. Trio was made for the M1 Pro and measured on nothing else so far; `./run_stock.sh` compares it with mlx_lm on yours. On chips without the matrix unit's instructions, as the M6 is said to be, the GPU and the Neural Engine do its part. It talks to the matrix unit and the Neural Engine in ways Apple does not document, so a macOS update can break it.

## Language models

    ./llm chat  netprojects/Loyal-6GB-MLX              talk to it in the terminal
    ./llm code  netprojects/Loyal-6GB-MLX              OpenCode with it, in the folder you are in
    ./llm serve netprojects/Loyal-6GB-MLX              for other programs, with OpenAI's interface: http://127.0.0.1:8080/v1
    ./llm ask   MODEL --text notes.txt "What did we decide?"
    ./llm bench MODEL                                  what is faster than mlx_lm alone, and is it still right?

MODEL is a folder or a name on Hugging Face in MLX's format; it is downloaded the first time, 8.4 GB for Loyal 6GB. Every model `mlx_lm` knows works. Trio reads the prompts of these:

| Models | Weights | Layers |
|---|---|---|
| Qwen3, Llama, Mistral | 4 or 8 bits | `programs/qwen3_layer.trio`, `programs/llama_layer.trio` |
| Qwen 3.5 to 3.8 | 4 or 8 bits | three layers with a memory that goes from word to word (`programs/qwen35_linear.trio`), then one that looks back (`programs/qwen35_full.trio`) |
| ternary packs of these (Loyal 6GB, Bonsai 27B) | -1, 0 and 1, stored spun | the same programs; the compiler sees that a matrix is stored spun and spins what it is multiplied with |

**Reading.** What was read stays in memory for the next question and on the SSD for later, bit for bit, in up to 4 GB (`--gb`). The instructions a program begins all its talks with stay longest, so a new talk goes on right after them. A talk that waits for a tool's answer comes next. Matrices of -1, 0 and 1 are repacked when the model is loaded: five weights in a byte instead of four, and products that look sums up instead of multiplying (`five.py`). Short questions, up to some 600 tokens, are read by the GPU and the processor alone, 104 tokens a second: the three engines need two seconds to get going. `--mlx` leaves the reading to mlx_lm, `--as-is` keeps MLX's format.

**Writing with guesses.** To write a word, the GPU has to read every weight of the model once, 5 GB. That alone takes some 36 ms on this Mac. But the same weights can check four words in 44 ms. The guesses come from a small layer that Qwen trained together with the model (`guesser.py`), or from the text itself where the answer repeats something. For Loyal 6GB the layer is downloaded together with the model, another 239 MB from [mlx-community](https://huggingface.co/mlx-community/Qwen3.8-27B-MTP-4bit). Other models made from Qwen3.8 27B get it with `--guesser mlx-community/Qwen3.8-27B-MTP-4bit`; `--guesser none` goes without. The model decides: a guess is used only if the model would have written it, and with random choice every word still comes out with exactly the chance the model gives it. How many words a step checks follows from how often the guesses are right. `--plain` writes one word at a time.

What makes such a step fast:

- **No multiplications.** Five weights of -1, 0 or 1 are one byte, and a byte says where in a table the sum of its five inputs is, for four words at once (`five.py`). Sums are kept as whole numbers, two in one of 32 bits, and added up in memory, so nobody has to collect them (`whole.py`).
- **The processor helps.** It computes the last outputs of every large product while the GPU computes the others. They tell each other through memory when something is ready, a few hundred times a step (`share.py`).
- **Few programs.** Between two products there is one small GPU program, not ten (`step.py`). What a layer remembers is written down once in eight steps (`owed.py`). Looking back reads every key and value once for 24 questions, in a long talk with 8 bits instead of 16 (`recall.py`).
- **A glance first.** To choose among 248,320 words, a rough copy of the last matrix rules out nearly all of them. The rest are looked at exactly, so the choice is the same (`glance.py`).

**Teaching the small layer.** `./run_teach.sh 180 300` lets the model answer questions for three hours and the small layer learn from that for five (`teach.py`, `asks.py`). The answers of the model do not change, they only come faster. Not by much: after a night the layer is a quarter smaller and guesses a little better, 3.23 instead of 3.21 words a step on answers it has never seen, and writing is some 3% faster. It is used only if it guesses better than before.

**Memory.** A 27B model takes 7 GB, so on a Mac with 16 GB every copy counts. MLX and Trio use the same weights where they lie, and only the one that is working asks the GPU to keep them ready. A long text is in memory once: what the layers remember of it goes back and forth between the two. Five minutes after the last answer other programs may have the memory. If the server breaks anyway, it starts again by itself, and what it had read is still on the SSD.

The Mac stays yours. The model is loaded no faster than macOS can make room for it, and a program whose window you use comes before our threads. If other programs have to wait for memory most of the time, for about 15 seconds, the model ends and gives everything back (`rt/care.c`); it then says which programs are the largest and does not start again for two minutes.

**OpenCode.** `llm code MODEL` starts the model, opens OpenCode in the folder you are in, and stops the model when OpenCode is closed. The first time it adds one provider, "This Mac (Trio)", to OpenCode's settings; the file as it was stays next to it as `opencode.json.before-trio`. OpenCode sends about 7,000 tokens of instructions with every question. The model reads them once, which takes about a minute; after that they come from memory or the SSD, also for new talks and for the helpers OpenCode starts. What the model did last is at the end of `build/server.log`.

With `--always` you do that once. From then on OpenCode starts the model by itself when it needs it, however it is opened, and after five minutes without a question the model gives its memory back. This is one small plugin next to OpenCode's settings, `plugins/trio.js`; delete the file to undo it. It needs OpenCode 1.18.29 or newer.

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
| `run_answers.sh MODEL` | What people ask a model on their Mac: 24 questions of seven kinds. How fast do the answers come, and after how long the first word? | 4 minutes |
| `run_stock.sh MODEL` | The same questions to mlx_lm as it is and to Trio, taking turns: how much faster is it on your Mac? | 8 minutes |
| `run_write.sh MODEL` | Writing with guesses: the same words, and how much faster? | 6 minutes |
| `run_guess.sh MODEL` | How often is the small layer right? | 4 minutes |
| `run_teach.sh 180 300 MODEL` | Not a test: teaches the small layer what this model would say | 8 hours |
| `run_search.sh` | The Mac finds its own fastest way to multiply; the models use it from then on | 4 minutes |
| `run_ternary.sh` | Ternary weights: look up, shuffle or multiply? | 1 minute |
| `run_fast.sh MODEL` | How much of every product should the processor do on this Mac? Kept and used from then on. And writing, step by step: the same words, and how fast? | 6 minutes |
| `run_speed.sh` | Do smaller tables help, and how fast can the GPU and the processor signal each other? No model | 3 minutes |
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
| `step.py` | a step of a ternary model in a few GPU programs a layer |
| `whole.py` | products for several words at once, added up in whole numbers |
| `owed.py` | the memory that goes from word to word, written down only now and then |
| `recall.py` | layers that look back: every key and value that was fetched is used for 24 questions; in long talks they have 8 bits |
| `share.py`, `rt/share.c`, `rt/share.S` | the processor computes the last outputs of a matrix while the GPU computes the others; they signal each other through memory both can see. `rt/make_share.py` writes the last file |
| `rt/care.c` | gives the memory back if other programs have to wait for it |
| `once.py` | matrices with 4 or 8 bits: two or three rows are multiplied while the weights are read once |
| `guesser.py`, `writer.py` | the small layer that guesses, and the steps that check its guesses and take back what was wrong |
| `glance.py`, `few.py` | which word is the likeliest? A rough look at all of them, a close one at a few; and which words can be a guess |
| `teach.py`, `asks.py` | teaches the small layer; the questions for that |
| `llm.py` | chat, server and questions, and what was read before |
| `opencode.py`, `opencode.js` | OpenCode's settings and start; the plugin that starts the model by itself |

## Trio and h3-t6000

Trio grew out of [h3-t6000](https://github.com/blakesabatinelli/h3-t6000), an engine for one video model, and is still part of it as the folder `trio/`. That project is about video on a laptop. This one is about writing down any model once and letting three engines share it. The six files in `rt/h3/` are copies; everything else here is Trio's own.
