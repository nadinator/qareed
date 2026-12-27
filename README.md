# Qareed (قريض): an Arabic poetry generator that checks its own meter

You give Qareed a request in Arabic, for example `اكتب قصيدة عن حب الوطن على البحر الطويل`. A language model writes a draft. A rule-based prosody engine then scans every hemistich against the requested meter and sends each broken verse back to the model, with a diagnosis, for repair. The engine keeps a repair only if it scans strictly better than the original.

## Run it

You need Python 3.10 or newer. API keys are optional, and nothing needs configuring.

```sh
./run.sh                 # macOS / Linux: interactive session in the terminal
run.bat                  # Windows (or .\run.ps1 in PowerShell)
```

The first run creates a private `.venv` and installs Qareed into it. When you send the first request, it downloads two things into a cache folder, once:

- the llama.cpp runtime for your OS (about 25 MB);
- an open-weight model, Qwen3.5-9B in Q4_K_M quantization (5.7 GB; needs 12 GB of memory).

After that the local model runs on the CPU and generation works offline.

Other ways in, using the same launcher:

```sh
./run.sh "اكتب أربعة أبيات عن الأم على البحر الوافر"   # one poem, then exit
./run.sh serve                                          # web interface at http://127.0.0.1:8765
./run.sh scan "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ | بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ"
./run.sh eval            # measure the prosody engine (downloads the MetRec corpus from GitHub)
./run.sh bench           # generate the benchmark requests; compare the first draft with the repaired poem
./run.sh doctor          # what this machine has: runtime, model, providers, terminal
./run.sh setup           # download the local model now instead of on first use
./run.sh meters          # the 16 meters, their feet and al-Hilli's mnemonics
```

With Docker, nothing needs installing besides Docker itself:

```sh
docker compose run --rm qareed          # interactive session
docker compose up web                   # web interface on http://localhost:8765
```

Each poem is saved to `./results/` as JSON plus a self-contained HTML page.

### Testing changes locally before deploying

`./run.sh serve` (or `run.bat serve` on Windows) runs the same server and page as the public site, on http://127.0.0.1:8765, with the same Qwen3.5-9B model. The environment is installed in editable mode, so after editing anything under `src/` you only restart that command and reload the page. Useful checks:

```sh
./run.sh serve -p mock                 # the page with canned answers: instant, no model needed
./run.sh -p local "اكتب أربعة أبيات عن المطر على البحر الكامل"   # one real poem in the terminal, with timings per stage
.venv/bin/pytest -q                    # the test suite
docker compose up web                  # the exact container the server runs
```

`./run.sh serve` logs to the terminal: each poem request, model downloads (every 10%), when a model is loaded and on which device, and how each poem ended. On the server the same lines appear in `sudo docker compose -f deploy/docker-compose.yml logs -f qareed`.

**GPU testing mode.** By default the local models run on the CPU, like the server, so local timings match it. `./run.sh serve --gpu` (or `QAREED_GPU=1`) lets llama.cpp use this machine's GPU instead, for faster testing:

| Machine | What `--gpu` uses |
|---|---|
| Mac with Apple Silicon | Metal; the standard macOS build already includes it |
| Windows with an NVIDIA GPU | llama.cpp's CUDA 12.4 build, plus its CUDA libraries (downloaded once) |
| Linux with an NVIDIA GPU | the CUDA 12.8 build plus its libraries |
| Other Windows or Linux GPUs | the Vulkan build |

Before using a GPU build, Qareed asks it which GPUs it can see (`llama-server --list-devices`). If it sees none, or the build fails to start, Qareed falls back to the next build and finally to the CPU, and says so in the log. A model too big for the GPU's memory is split between GPU and CPU automatically. `qareed doctor --gpu` shows what would be tried. The NVIDIA builds need a recent NVIDIA driver; nothing else needs installing.

A four-verse poem with two repair rounds and the blind test is about 1,500 tokens. With Qwen3.5-9B that took about two and a half minutes on an Apple laptop's CPU (with three rounds); `--gpu` is faster. With a local model, the defaults are four verses (or the number the request names), two repair rounds with two candidates each, the example verse and the blind test on, and the critic off. Unusable verses (loops, foot names, copies of the example) are dropped and asked for again until the poem has its full length.

**Let it think.** Tick "Let it think before writing" on the page, or add `--think` to `./run.sh write`. A Qwen model then works through the meter in private before the draft (up to 4,096 tokens) and before each repair (up to half of that), and writes one rewrite per broken verse instead of two. Expect it to take several times longer; on a server without a GPU it isn't practical. `QAREED_THINK_TOKENS` changes the limit. The blind test and the critic never think. Claude always does. On OpenRouter the thinking is billed as output.

**Time estimate.** While a poem is being written, the page and the terminal show about how long is left. It is worked out from how fast the model is writing now and from earlier poems with the same model on this machine (`stats/speeds.json` in the cache folder), so the first poem with a model starts without one for a few seconds.

### Putting the web interface online

`deploy/` holds everything needed to serve the web interface publicly from one Linux server, with HTTPS:

```sh
git clone <this repository> && cd qareed
sudo ./deploy/setup.sh        # installs Docker, asks for the domain and a Gemini key, starts the site
```

It needs ports 80 and 443 open and a DNS record pointing the domain at the server; 2 CPUs and 8 GB of memory are enough (on Google Cloud, `e2-standard-2`). The script writes `deploy/.env` and prints a link with an access code in it. Visitors with that link can generate poems; without it, they see the example poem and the reference pages. Generation is capped at 60 poems an hour in total.

The default model is Google Gemini, on the free tier of the key in `deploy/.env`. Make that key in Google AI Studio in a project with no billing account, so it can never be charged. When its free requests for the day run out, the page asks visitors for their own free Gemini key. Claude and Fanar run on each visitor's own key. Qareed's own model runs on the server: copy its `.gguf` file from `training/models` into `deploy/models` on the server (for example `gcloud compute scp <file> qareed-web:~/qareed/deploy/models/ --zone=me-central1-a`) and restart. The settings in `deploy/.env`:

```sh
GEMINI_API_KEY=...
QAREED_PROVIDER=gemini                     # the default model
QAREED_MENU=gemini,own,fanar,claude        # the models offered, in menu order
QAREED_PRELOAD=own                         # load the own model at start, so the first poem doesn't wait
QAREED_OWN_DIR=/models                     # where the container sees deploy/models
```

To update the site: `git pull`, then `sudo docker compose -f deploy/docker-compose.yml up -d --build`.

To watch what the site is doing: `sudo docker compose -f deploy/docker-compose.yml logs -f qareed`. Each Gemini request has its own lines: the step it is for (draft, repair round, blind test, critic), the model, the prompt size, a line a minute while Google sends nothing (the model is thinking), when the first text arrived, how long it took, and what went wrong (busy, rate limit, daily limit, timeout) and which model was tried next. Each poem ends with a summary of the requests it made. Keys are never logged. `QAREED_LOG=debug` in `deploy/.env` also logs the start of each answer.

### Choosing the model

| Provider | When it is used | Setup |
|---|---|---|
| `local` | the default when no API key is set: Qwen3.5-9B (`qwen-9b`) | nothing; downloaded on first use |
| `qwen-4b`, `qwen-27b-compact`, `qwen-35b-compact`, `qwen-27b`, `qwen-35b` | chosen in the menu or with `-p` | nothing; each is downloaded the first time it is chosen |
| `gemini` | chosen in the menu or with `-p`: Google's Gemini models on the free tier | a free key from Google AI Studio, yours or the visitor's (see below) |
| `fanar` | chosen in the menu or with `-p`: Fanar-Diwan and Fanar-C-2-27B, from QCRI | a Fanar API key, yours or the visitor's (see below) |
| `claude-opus`, `claude`, `claude-haiku` | chosen in the menu or with `-p`: Claude Opus 5.5, Sonnet 5.5, Haiku 5.5 | an Anthropic API key, yours or the visitor's (see below) |
| `openai` | `OPENAI_API_KEY` is set (any OpenAI-compatible API via `OPENAI_BASE_URL`) | the key |
| `ollama` | an Ollama server is running locally | `QAREED_OLLAMA_MODEL`, optional |
| `mock` | tests and offline demos: canned verses | nothing |

To choose a provider, pass `-p`/`--provider`, set `QAREED_PROVIDER`, or type `/provider` in the session. Every other setting is listed in `src/qareed/config.py`.

The local models are all open Qwen models run by llama.cpp. Only one is loaded at a time, and the menu offers a model only if the machine has the memory it needs. Picking one in the web page downloads nothing by itself: the first poem with it does. The server checks the cache folder (`~/.cache/qareed/models`, `%LOCALAPPDATA%\qareed\models` on Windows, the `qareed-cache` volume in Docker), asks Hugging Face for the repository's file list, picks the file for the model's quantization, and downloads it with resume and retries while the page and the terminal show progress. Later poems load it from the cache. Delete a file there to remove a model.

| Provider | Model | Download | Memory | Notes |
|---|---|---|---|---|
| `qwen-4b` | Qwen3.5-4B | 2.7 GB | 8 GB | small; meant to be used with "let it think", which the page ticks for it in GPU mode |
| `qwen-9b` (`local`) | Qwen3.5-9B | 5.7 GB | 12 GB | the default |
| `qwen-27b-compact` | Qwen3.8-27B, 3-bit | 10.9 GB | 18 GB | newest and densest; slow without a GPU |
| `qwen-35b-compact` | Qwen3.6-35B-A3B, 2-bit | 12.3 GB | 18 GB | mixture of experts: about 3B of its 35B parameters work on each token, so it is much faster than its size suggests |
| `qwen-27b` | Qwen3.8-27B, 4-bit | 16.6 GB | 24 GB | needs a GPU to be usable |
| `qwen-35b` | Qwen3.6-35B-A3B, 4-bit | 22.1 GB | 32 GB | the best fit for a big server without a GPU |

"Compact" files are the same models squeezed further, so an 18 GB machine can run them; some quality is lost. On an 18 GB Mac, run them with `--gpu` and close other big apps. macOS lets the GPU use only part of the memory, and llama.cpp puts whatever doesn't fit on the CPU.

`qwen-2b` still works with `-p`, but its poems are poor, so the menu shows it only when nothing bigger fits.

`QAREED_LOCAL_MODELS=local,qwen-35b` limits the menu to those models, for example on a public server. `./run.sh setup -p qwen-35b-compact` downloads a model ahead of time.

### Claude: verses that scan

The open models up to Qwen3.5-9B write Arabic that reads like verse but rarely keeps the meter: in testing, 0 of 4 verses scanned even after three repair rounds. A model has to place every short and long syllable, and small models cannot. Claude can. Four al-Ṭawīl verses on the default request, written by Claude Opus 5.5, scanned 4 of 4 with one rhyme throughout.

The menu always offers three Claude models. If the server has no `ANTHROPIC_API_KEY`, picking one opens a field for the visitor's own key, and the poems are billed to that visitor's Anthropic account. The key travels with each request, is used for that poem only, and is never cached, logged or saved on the server. The browser tab remembers it until the tab is closed or the visitor presses Forget. Visitors still need the site's access code. On the command line, `./run.sh write -p claude` asks for the key without showing it. Set `ANTHROPIC_API_KEY` on the server only if you want to pay for visitors' poems yourself; the key field then disappears.

| Provider | Model | Price per million tokens (input / output) | Estimated cost of a 4-verse poem |
|---|---|---|---|
| `claude-opus` | Claude Opus 5.5 | $4 / $20 | $0.20 to $1.20 |
| `claude` | Claude Sonnet 5.5 | $2 / $10 | $0.10 to $0.60 |
| `claude-haiku` | Claude Haiku 5.5 | $0.10 / $0.50 | under $0.03 |

Claude 5.5 models think before they answer, and thinking is billed as output, so output is most of the cost. The low estimate is a draft that scans at once (3 calls: draft, blind test, critic). The high one is a draft where every verse needs both repair rounds (27 calls). The real figure is printed in the terminal log after each poem and shown on the page as "API cost". `QAREED_CLAUDE_EFFORT=low` (or `medium`, `high`) trades thinking depth for cost; unset, each model uses its own default. The three repair candidates for a verse are requested at the same time, so a poem takes about as long as a few calls in a row, typically one to two minutes.

To cap the bill, buy prepaid credits in the Claude Console (the minimum is $5) and leave auto-reload off: when the credits run out, the API stops answering and Qareed shows the error. Nothing is charged beyond the balance. To pay for it yourself on the public server, add the key to `deploy/.env` (`ANTHROPIC_API_KEY=sk-ant-...`, and `QAREED_PROVIDER=claude` to make it the default) and run `sudo docker compose -f deploy/docker-compose.yml up -d`. `QAREED_MAX_PER_HOUR` limits poems per hour for all visitors together.

### Google Gemini: free, no model download

```
.\run.ps1 serve -p gemini        Windows
./run.sh serve -p gemini         Mac and Linux
```

It asks for a Gemini API key, hidden as you paste it. The key is used until you quit and is not saved. Get one at https://aistudio.google.com/apikey by signing in with a Google account. Don't link a billing account to its project: without one, Google can't charge for it, and requests beyond the free allowance are refused. Google may use free-tier requests and answers to improve its products.

The free tier allows few requests, about 20 a day and 5 a minute for each strong model (https://aistudio.google.com/rate-limit shows the real figures for a key). So a poem takes at most 3 requests to a strong model, one for the draft and one for each repair round, which rewrites all the broken verses together. The blind test and the critic go to a lighter model. When a model has no requests left, Qareed moves to the next in the list and says so. `QAREED_GEMINI_MODELS` sets the list (default `gemini-3.8-flash,gemini-3.7-flash,gemini-4-hydrogen`), `QAREED_GEMINI_AIDES` the lighter models (`gemini-3.5-flash,gemini-3.6-flash`), and `QAREED_GEMINI_EFFORT` (`low`, `medium` or `high`, default `medium`) how long the model thinks. A model that Google reports as overloaded is skipped for 15 minutes, and one that sends nothing for 4 minutes is skipped for the next one.

On a server, `GEMINI_API_KEY` in `deploy/.env` makes Gemini available to every visitor, who then share that key's daily allowance.

### Fanar: QCRI's Arabic models

[Fanar](https://fanar.qa) is the Arabic AI platform of the Qatar Computing Research Institute. Its poetry model, Fanar-Diwan, is a 1.46-billion-parameter model trained on classical poetry. The `fanar` provider ("Fanar-Diwan (QCRI)" in the menu) uses two Fanar models on one key:

1. Fanar-Diwan gets the request as one Arabic sentence and writes the verses.
2. If they come without vowel marks, Fanar-C-2-27B vocalizes the poem three times, and each verse keeps the reading that scans best. A reading that changes any letter is discarded.
3. Qareed scans the poem, and Fanar-C-2-27B rewrites the verses that break the meter.

If a key can't use Fanar-Diwan, Fanar-C-2-27B writes the poem and the page says so. Request a key at https://api.fanar.qa/request. Then either type it into the page, like a Claude key, or set `FANAR_API_KEY` (in `deploy/.env` on the server, which makes Fanar available to every visitor). `./run.sh bench -p fanar` measures how many of its verses scan before and after repair.

The provider was written from the request format in the open-source [fanar-mcp](https://github.com/Blade-Labs/fanar-mcp) client and tested against a fake API, not yet with a real key. The terminal log prints each poem as received, which shows the cause if its layout isn't understood.

### The 35B model without a big machine

`OPENROUTER_API_KEY=sk-or-...` adds two providers that call the full-size models through OpenRouter's API, with thinking turned off: `openrouter` (Qwen3.6-35B-A3B) and `openrouter-27b` (Qwen3.8-27B). It is the quickest way to see what a bigger model writes before paying for a bigger server. With the 35B model, a poem uses up to about 20,000 input and 2,000 output tokens, which at OpenRouter's listed $0.05 and $0.70 per million tokens is well under one cent. On the public server, add the key to `deploy/.env` and restart; `QAREED_PROVIDER=openrouter` makes it the default. `QAREED_OPENROUTER_MODEL` replaces the 35B model with another one.

### Resizing the Google Cloud server

Qareed's own model writes faster with more CPUs: on `e2-standard-2` a poem with repairs takes several minutes. To resize, from your own computer or Cloud Shell (check the price of the new type in the console first):

```sh
gcloud compute instances stop qareed-web --zone=me-central1-a
gcloud compute instances set-machine-type qareed-web --zone=me-central1-a --machine-type=e2-standard-4
gcloud compute instances start qareed-web --zone=me-central1-a
```

The open Qwen models (`QAREED_MENU=...,local` or `qwen-35b`) need much more: Qwen3.5-9B wants 8 CPUs and 16 GB (`e2-standard-8`) and a 50 GB disk.

## Qareed's own model

Qareed can train its own poetry model on a machine with an NVIDIA GPU (8 GB of graphics memory is enough):

```powershell
.\train.ps1 pilot       # a quick test, about half an hour: does training help at all?
.\train.ps1             # the real run: a few hours; stopping is safe, run it again to continue
```

On Linux, `./train.sh` takes the same commands. The first run creates a separate `.venv-train` with PyTorch for CUDA (about 3 GB). Everything it makes goes in `training/`.

The steps (`qareed train prepare | run | export | eval`, or all of them with no command):

1. **Data.** The Ashaar corpus (254,630 poems, for research use only) is downloaded from Hugging Face (`arbml/ashaar`), without using any saved Hugging Face login, because an expired one makes public datasets look missing. If it can't be opened, Qareed falls back to `fuaf24/arabic-poetry-ashaar`, a duplicate of it, and then to `arbml/Ashaar_dataset`, the Ashaar authors' own filtered version (212,499 poems). `--source` takes another dataset, a local .parquet file, or a folder of them. Poems with a known meter and enough vowel marks are scanned by Qareed's checker in their labelled meter, and only runs of consecutive verses that scan and rhyme are kept, in pieces of 2 to 8 verses. So every training verse passes the checker. The threshold for vowel marks is the highest that still leaves 12,000 pieces, because the model should learn to write vocalized verse. Meters are balanced (at most 4,000 pieces each), and 1% of poems is held out for testing.
2. **Training.** LoRA fine-tuning of Qwen3-1.7B (Apache 2.0) on requests in a short fixed format (meter, rhyme letter, number of verses, topic) and their verses. Only the verses count towards the loss. The pilot uses Qwen3-0.6B on 3,000 pieces.
3. **Export.** The adapter is merged and converted to a GGUF file (Q8_0) with llama.cpp's own converter, so the app runs the model like its other local models. The untrained base model is converted too, for comparison.
4. **Evaluation.** Requests made from held-out poems, plus the six benchmark requests, are answered three ways: by the untrained model asked in plain Arabic, by the trained model once, and by the trained model writing each verse 8 times while the checker keeps the best. Every verse is scored by the checker, and half-verses copied from the training data are counted. The report is `training/eval/<time>/report.md`. `--compare gemini` adds Gemini's first drafts on the benchmark requests.

To use the model in the app: `.\run.ps1 serve -p own --gpu` (or pick "Qareed's own model" in the menu). `qareed train card` copies the data, training and evaluation numbers into the website's Method tab. It writes the poem from the request, and when a verse breaks the meter it writes that verse again 8 times, continuing from the verses before it, and the checker keeps the best. It doesn't follow instructions, so the blind test and the critic are off for it.

## How it works

```
request ──► parse (meter, rhyme letter, verse count, topic)
        ──► model writes a fully vocalized draft                  [LLM]
        ──► engine scans every hemistich, finds the rhyme          [rules]
        ──► broken verse + diagnosis ──► model, k=3 candidates      [LLM]
            engine keeps a candidate only if it scans better        [rules]   (2 rounds)
        ──► checks: blind re-vocalization, corpus overlap, critic  [LLM + rules]
        ──► poem, per-foot scansion, report
```

All model and backend code is Python. The browser only sends requests to the local server and draws the answers. The local model runs in llama.cpp's own `llama-server`, which Qareed downloads as a prebuilt binary, starts on 127.0.0.1, and stops on exit. That means no C++ compiler is needed.

**The prosody engine** (`src/qareed/engine/`) turns text into its arudi writing, the text as it sounds. It then aligns the result against the 16 Khalilian meters.

- Arudi writing:
  - drops the hamzat al-wasl and assimilates sun letters;
  - doubles shadda letters and adds the nun of tanween;
  - drops the silent alif after waw al-jamaʿa;
  - restores hidden long vowels (هذا، لكن، الله…);
  - adds optional ishbaʿ, and a pausal reading at the line end.
- Each meter is a sequence of foot slots, and each slot lists its allowed zihaf and ʿilla variants.
- A hemistich becomes a string of mutaharrik (1) and sakin (0) units. An edit-distance alignment against each meter gives two things:
  - the cost: how many units are broken;
  - which foot broke, and how.
- The rhyme module finds the rawi letter and its vowel, and flags verses that break them.

**Checks that the engine cannot do alone:**

- **Fake verses.** Foot names such as فعولن مفاعيلن scan perfectly and mean nothing, so a model can cheat with them. `engine/footwords.py` rejects a verse if either half contains one (misspellings and tanween spellings included), or several words shaped like them. On the 55,440 MetRec verses it rejects 5, three of which are verses about prosody. For local models, the grammar also makes these words impossible to write.
- **Blind re-vocalization.** A model can force a verse onto the meter by vowelling words wrongly. To catch this, Qareed strips the diacritics, asks the model to vocalize the verse again, and re-scans it. During the re-scan it allows poetic licences and keeps the rhyme word as written. A verse that scans only with the poet's own vowels is marked ⚑ for review, not rejected, because a correct verse can also fail this test.
- **Corpus overlap.** The hemistichs and word 4-grams of 55,440 MetRec verses are stored in a Bloom filter: only hashes, no text. A poem that comes too close to the corpus is marked ≈.
- **Critic.** The model scores the poem 1 to 5 on topic, imagery, coherence, language and originality. The critic is on by default for API models and off for the local model, where it is slow. It reports the model's opinion, not a measurement.

**Text normalization** applies Unicode NFC. This composes a decomposed hamza (و + ٔ → ؤ) and orders the marks consistently. Arabic presentation forms (ﻻ, ﷲ) are folded to their plain letters.

## Measured quality of the engine

`./run.sh eval` measures the engine on the MetRec corpus: 55,440 verses, each labelled with one of 14 meters. Results are grouped by how fully each verse is vocalized.

| MetRec test split | verses | right meter ranked first | scans with zero broken units | also scans cleanly on a wrong meter |
|---|---|---|---|---|
| fully vocalized | 594 | 97.8% | 83.5% | 1.2% |
| partly vocalized | 3,439 | 95.8% | 74.7% | 1.0% |
| sparsely vocalized | 4,283 | 68.6% | 27.8% | 1.9% |

On the train split the numbers are 97.5 / 80.1 / 0.7 for fully vocalized verses (n = 3,546), and 95.4 / 74.5 / 1.1 for partly vocalized ones. The rules were tuned partly by reading test-split failures, so the train split serves as a second check. Both result files are in `results/`.

The generator's own output is always fully vocalized, which is the setting where the engine is most reliable. The remaining errors come from vowelling that is acceptable in a corpus verse but is not written out, plus rare licences.

The gold set has 36 cases: al-Hilli's mnemonic line for each of the 16 meters, and 20 classical verses. The engine identifies and scans all 36 correctly (`pytest`).

## Layout

```
src/qareed/
  engine/        text normalization, arudi units, meters, alignment, rhyme, scanning, request parsing
  pipeline/      prompts, generate-verify-repair loop, originality filter
  providers/     local llama.cpp, Claude, OpenAI-compatible / Ollama, mock; downloads
  eval/          gold set and MetRec evaluation
  server/        FastAPI app and the static page (HTML/CSS/JS that only renders)
  cli.py ui.py   the terminal interface
  report.py      HTML/JSON report per poem
  data/          the Bloom filter, gold cases, a sample poem for the mock model
tests/           pytest: engine, pipeline (with scripted models), server, CLI
```

Run the tests with `.venv/bin/pytest` once `./run.sh` has set up the environment.

## Notes

- **Arabic in the terminal.** Most terminals print Arabic left to right, with the letters unjoined. Qareed therefore shapes and reorders each line itself. In terminals that handle bidirectional text natively, it prints the text unchanged: macOS Terminal, Konsole, and the GNOME/VTE terminals. If the text looks reversed, set `QAREED_BIDI=native` or `QAREED_BIDI=convert`. The HTML report and the web interface always render Arabic correctly.
- **Intel Macs.** llama.cpp publishes no prebuilt CPU server for Intel Macs, so `local` is unavailable there. Use Docker, Ollama (`-p ollama`), or an API key instead.
- **Speed.** Most of the time goes to repairs. Fewer verses (`/verses 3`) and `--no-blind` make a poem faster.
