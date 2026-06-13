import os
import mlx.core as mx

# 1. Force MLX to run on CPU to completely avoid macOS Metal GPU watchdogs!
mx.set_default_device(mx.cpu)

model_path = os.path.expanduser("~/Downloads/gemma-4-e4b-it/model.safetensors")
backup_path = model_path + ".bak"

# 2. Restore your original weights file to start fresh
if os.path.exists(backup_path):
    print("🔄 Restoring original model.safetensors from backup...")
    if os.path.exists(model_path):
        os.remove(model_path)
    os.rename(backup_path, model_path)

print(f"Loading {model_path} into memory on CPU...")
weights = mx.load(model_path)

# 3. Dynamic pattern matching for layers 24 to 41 (the shared KV layers)
keys_to_delete = []
for k in weights.keys():
    for i in range(24, 42):
        if (f"layers.{i}.self_attn.k_norm.weight" in k or 
            f"layers.{i}.self_attn.k_proj.weight" in k or 
            f"layers.{i}.self_attn.v_proj.weight" in k):
            keys_to_delete.append(k)

# 4. Remove matching keys
cleaned_weights = {k: v for k, v in weights.items() if k not in keys_to_delete}
deleted_count = len(weights) - len(cleaned_weights)

print(f"🔍 Located and removed {deleted_count} redundant KV-sharing parameters.")

if deleted_count > 0:
    print("First 3 deleted keys to confirm:")
    for dk in keys_to_delete[:3]:
        print(f" - {dk}")

if deleted_count > 0:
    # 5. Move the original to backup
    if not os.path.exists(backup_path):
        print("Creating backup of original model.safetensors...")
        os.rename(model_path, backup_path)
    
    # 6. Save the cleaned file safely
    print("💾 Saving cleaned model.safetensors back to disk (this will take ~10-15 seconds)...")
    mx.save_safetensors(model_path, cleaned_weights)
    print("🎉 Done! The model weights have been patched perfectly and are completely clean.")
else:
    print("❌ No matching keys were found. Let's list some layers.24 keys to see what they look like:")
    for k in weights.keys():
        if "layers.24" in k:
            print(f" - {k}")
