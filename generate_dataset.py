import os
import json
import glob
import re
import httpx
from openai import OpenAI

# 1. Force Python to bypass corporate proxy settings for local network connections
os.environ['NO_PROXY'] = 'localhost,127.0.0.1,::1'

# Initialize OpenAI client with a secure, proxy-bypassing HTTP client
client = OpenAI(
    base_url="http://127.0.0.1:11434/v1",
    api_key="ollama",
    http_client=httpx.Client(trust_env=False) # Bypasses all system proxy layers
)

# 2. Configure paths
SOURCE_DIR = os.path.expanduser("~/gemma4-finetune/data/input")
OUTPUT_DIR = os.path.expanduser("~/gemma4-finetune/data/final")
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "train.jsonl")

# File extensions to recursively scan
EXTENSIONS = ["**/*.ts", "**/*.js", "**/*.json", "**/*.md"]

def generate_qa_pair(file_content, file_name):
    prompt = f"""
    Analyze the following NestJS code/configuration file named '{file_name}':
    ---
    {file_content}
    ---
    Generate ONE highly realistic instruction-response pair that a developer would ask about this file or architecture.
    You must output a single JSON object with 'user' and 'assistant' keys.
    
    Example format:
    {{
      "user": "How do I configure the Apigee adapter in this NestJS BFF?",
      "assistant": "To configure the Apigee adapter, you need to..."
    }}
    """
    
    try:
        response = client.chat.completions.create(
            model="gemma2:9b", # Using your local Gemma 2 9B model
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
        )
        content = response.choices[0].message.content.strip()
        
        # Robust JSON extraction: Find the first '{' and the last '}'
        match = re.search(r'\{.*\}', content, re.DOTALL)
        if match:
            json_str = match.group(0)
            
            # CRITICAL FIX: strict=False allows control characters like raw tabs/newlines
            return json.loads(json_str, strict=False)
        else:
            print(f"⚠️ No JSON block found in response for {file_name}")
            return None
            
    except Exception as e:
        print(f"❌ Skipping {file_name} due to parser error: {e}")
        return None

# 3. Process files recursively and write to train.jsonl
print(f"Starting dataset generation from: {SOURCE_DIR}")
with open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:
    processed_count = 0
    
    for pattern in EXTENSIONS:
        files = glob.glob(os.path.join(SOURCE_DIR, pattern), recursive=True)
        for filepath in files:
            # Ignore node_modules, dist, git, lock files, and spec/test files to keep dataset clean
            if any(x in filepath for x in ["node_modules", "dist", ".git", "package-lock.json", ".venv", ".spec.ts"]):
                continue
                
            print(f"Processing file: {os.path.basename(filepath)}")
            try:
                with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                continue
                
            if not content.strip():
                continue
                
            # If the file is too big for a local context chunk, truncate/split it
            if len(content) > 6000:
                chunks = [content[i:i+6000] for i in range(0, len(content), 6000)]
            else:
                chunks = [content]
                
            for chunk in chunks:
                qa = generate_qa_pair(chunk, os.path.basename(filepath))
                if qa and "user" in qa and "assistant" in qa:
                    # Write to the standard MLX chat format on a single line
                    mlx_format = {
                        "messages": [
                            {"role": "user", "content": qa["user"]},
                            {"role": "assistant", "content": qa["assistant"]}
                        ]
                    }
                    outfile.write(json.dumps(mlx_format) + "\n")
                    processed_count += 1
                    print(f"✅ Generated example #{processed_count}")


print(f"\nDone! Created {processed_count} high-quality NestJS training examples in {OUTPUT_FILE}")
