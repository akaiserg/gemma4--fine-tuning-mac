# 🚀 gemma4--fine-tuning-mac

A complete, pipeline to fine-tune Google's flagship multimodal **Gemma 4 (Edge 4B)** model natively on Apple Silicon Macs (M1/M2/M3/M4) using Apple's unified **MLX** machine learning framework.

This repository automates the process of recursively parsing an enterprise codebase (e.g., NestJS BFF, Go, Python), synthetically generating high-quality instruction-response training pairs, executing a CPU-safe "model surgery" patch to bypass Google's Gemma 4 weight serialization bugs, and running local QLoRA GPU training in physical unified RAM.

---

## 📋 Pipeline Architecture Workflow

[NestJS BFF Codebase] -> [Recursive Python Crawler] -> [Local Gemma 2 (9B)] -> [train.jsonl / valid.jsonl]
                                                                                      |
[google/gemma-4-e4b-it] -> [patch_model.py (CPU Surgery)] -> [Clean Weights] <--------┘
                                                                    |
                                                            [MLX GPU QLoRA Training]
                                                                    |
[Cline / VS Code] <-------- [mlx_lm.server (Port 8080)] <--- [Fused Custom Model weights]

---

## 💻 Hardware & Software Requirements

| Component | Minimum Specification | Recommended Specification |
|:---|:---|:---|
| Processor | Apple Silicon (M1/M2/M3) | Apple M4 / Pro / Max |
| Unified RAM | 16 GB | 24 GB+ (Provides 0% SSD swap during training) |
| Python Version | Python 3.10 | Python 3.12+ |
| Local LLM Engine | Ollama running gemma2:9b | Ollama running gemma2:9b |

---

## 🛠️ Step 1: Environment & Workspace Setup

Run the following commands in your terminal to create a clean, isolated virtual environment powered by Python 3.12:

# 1. Clone this repository
git clone https://github.com/your-username/gemma4--fine-tuning-mac.git
cd gemma4--fine-tuning-mac

# 2. Initialize a Python 3.12 virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# 3. Upgrade pip and install all project dependencies
pip install --upgrade pip
pip install -r requirements.txt

---

## ⚙️ Step 2: Configure Environment Variables (.env)

To safely handle gated model downloads, proxy bypass layers, and local API routing, configure your environment variables.

1. Create a .env file in the root of your repository:
   touch .env

2. Paste the following configuration, replacing hf_your_token_here with your actual Hugging Face Read Access Token:

# ==============================================================================
# GEMMA 4 MAC FINE-TUNING PIPELINE CONFIGURATIONS
# ==============================================================================

# 1. Hugging Face Authentication Token (Required for Gated Models)
# Generate one at: https://huggingface.co/settings/tokens
HF_TOKEN="hf_your_token_here"

# 2. Hugging Face Mirror Endpoint (Bypasses corporate proxies/firewalls)
HF_ENDPOINT="https://hf-mirror.com"

# 3. Proxy Bypass (Forces python connection to skip company interceptors for localhost)
NO_PROXY="localhost,127.0.0.1,::1"

# 4. Local Ollama Endpoint (Used to generate synthetic dataset)
OLLAMA_API_BASE="http://127.0.0.1:11434/v1"


3. Source the variables into your active shell session before running any scripts:
   export $(grep -v '^#' .env | xargs)

---

## 📦 Step 3: Recursive Dataset Generation

1. Copy your raw codebase files (NestJS, Go, Python, etc.) into the following path:
   ~/gemma4-finetune/data/input/

2. Ensure Ollama is running in the background with gemma2:9b fully downloaded:
   ollama pull gemma2:9b

3. Run the recursive data-generation pipeline to compile your train.jsonl file:
   python generate_dataset.py

4. Once completed, execute this shell script to partition 10% of your training examples into a validation set (valid.jsonl):

# 1. Take the last 10% of generated lines for validation
tail -n $(( $(wc -l < ~/gemma4-finetune/data/final/train.jsonl) / 10 )) ~/gemma4-finetune/data/final/train.jsonl > ~/gemma4-finetune/data/final/valid.jsonl

# 2. Retain the remaining 90% for training
head -n $(( $(wc -l < ~/gemma4-finetune/data/final/train.jsonl) - $(wc -l < ~/gemma4-finetune/data/final/valid.jsonl) )) ~/gemma4-finetune/data/final/train.jsonl > temp.jsonl && mv temp.jsonl ~/gemma4-finetune/data/final/train.jsonl

---

## 🧪 Step 4: Model Surgery Weight Patching

🔍 The Shared KV Cache Bug Explained:
The Gemma 4 architecture introduces a memory-saving "Shared KV Cache" optimization where layers 24 to 41 share Key-Value projections with previous layers. Apple's native MLX loader correctly does not instantiate these parameter slots, but Google's Hugging Face release still ships with 54 redundant "ghost" weights for these layers. This causes a strict loading crash (ValueError: Received 54 parameters not in model).

To resolve this, we execute patch_model.py completely on the CPU (bypassing Metal GPU timeout watchdogs) to strip those 54 ghost weights from your local downloads.

1. Download the raw, unquantized model weights to your Mac:
   huggingface-cli download google/gemma-4-e4b-it --local-dir ~/Downloads/gemma-4-e4b-it

2. Execute the model surgery script:
   python patch_model.py
   
*(This will create a model.safetensors.bak backup file and write a perfectly compliant model.safetensors weight block to disk in ~15 seconds).*

---

## 🚀 Step 5: GPU QLoRA Fine-Tuning Execution

Now that your local base weights perfectly match MLX's instantiated model class, trigger the native GPU training loop:

python -m mlx_lm lora \
    --model ~/Downloads/gemma-4-e4b-it \
    --train \
    --data ~/gemma4-finetune/data/final/ \
    --iters 300 \
    --batch-size 1 \
    --learning-rate 2e-5 \
    --adapter-path ~/gemma4-finetune/adapters

📊 Metric Benchmarks on M4 Mac (24GB RAM):
* Memory Footprint: Peak Mem 16.54 GB (Fits entirely in physical RAM. 0% SSD Swap).
* Training Speed: ~163.9 Tokens/sec natively on Metal GPU pipelines.
* Loss Convergence: Standard training loss will decline from ~2.4 down to < 0.1 at step 300.

---

## 🏁 Step 6: Weight Fusion & Hosting Your Local OpenAI Server

Once your QLoRA adapters have successfully completed, fuse the custom weights back into your model directory and launch a native, OpenAI-compliant local GPU server.

1. Fuse Weight Adapters:
python -m mlx_lm fuse \
    --model ~/Downloads/gemma-4-e4b-it \
    --adapter-path ~/gemma4-finetune/adapters \
    --save-path ~/gemma4-finetune/fused-gemma-4-e4b

2. Launch Local GPU Server:
mlx_lm.server --model ~/gemma4-finetune/fused-gemma-4-e4b --port 8080

---

## 🔌 Step 7: Connecting Your IDE Assistants

🔌 Option A: VS Code Cline Extension
1. Open Cline Settings (the Gear icon in the sidebar).
2. Set the API Provider dropdown to: "OpenAI Compatible".
3. Fill out the fields as follows:
   * Base URL: http://127.0.0.1:8080/v1
   * API Key: local-tuning
   * Model ID: fused-gemma-4-e4b
   * Model Context Window: 16384 (16k context for sub-second prefills)

🔌 Option B: Continue.dev (config.json)
Add the following object to your .continue/config.json file:
{
  "models": [
    {
      "title": "Gemma 4 (Fine-Tuned NestJS BFF)",
      "provider": "openai",
      "model": "fused-gemma-4-e4b",
      "apiBase": "http://localhost:8080/v1",
      "apiKey": "local-tuning"
    }
  ]
}

🔌 Option C: Aider (Console Developer Companion)
aider \
  --openai-api-base http://localhost:8080/v1 \
  --openai-api-key local-tuning \
  --model openai/fused-gemma-4-e4b \
  --edit-format diff

---

## 🔗 Important Links & References

* Hugging Face Gemma 4 Model Page: https://huggingface.co/google/gemma-4-E4B-it
* Hugging Face Token Creation: https://huggingface.co/settings/tokens
* Urllib3 NotOpenSSL Warning Issue: https://github.com/urllib3/urllib3/issues/3020
* Apple ML-Explore MLX-LM Repository: https://github.com/ml-explore/mlx-lm
