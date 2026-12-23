import time
import platform
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
)
from peft import LoraConfig, get_peft_model

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def benchmark_bert(device):
    print("\n--- [1/3] Probando BERT (Clasificación / Encoder) ---")
    model_name = "bert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
    
    inputs = tokenizer("Probando el rendimiento de BERT en un chip Apple Silicon M4.", return_tensors="pt").to(device)
    
    # Warmup
    with torch.no_grad():
        _ = model(**inputs)
    
    start = time.time()
    for _ in range(10):
        with torch.no_grad():
            _ = model(**inputs)
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = (time.time() - start) / 10
    print(f"✅ BERT inferencia promedio (10 runs): {elapsed*1000:.2f} ms")
    return elapsed

def benchmark_lora(device):
    print("\n--- [2/3] Probando LoRA (Fine-Tuning eficiente en PyTorch/MPS) ---")
    # Usamos un modelo pequeño para que la prueba sea rápida en el repo
    model_name = "distilgpt2" 
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    base_model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["c_attn"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()
    
    inputs = tokenizer("Ejemplo de entrenamiento rápido con LoRA en macOS M4.", return_tensors="pt").to(device)
    labels = inputs["input_ids"].clone()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    start = time.time()
    model.train()
    for _ in range(5):
        optimizer.zero_grad()
        outputs = model(**inputs, labels=labels)
        outputs.loss.backward()
        optimizer.step()
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = (time.time() - start) / 5
    print(f"✅ LoRA paso de entrenamiento promedio (5 steps): {elapsed*1000:.2f} ms")
    return elapsed

def benchmark_qlora_mlx():
    print("\n--- [3/3] Probando QLoRA (4-bit nativo con MLX para Apple Silicon) ---")
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        print("⚠️ MLX solo está disponible en Apple Silicon (M1/M2/M3/M4). Saltando...")
        return None
    
    try:
        from mlx_lm import load, generate
        # Modelo cuantizado a 4 bits optimizado para MLX
        model_name = "mlx-community/Llama-3.2-1B-Instruct-4bit"
        print(f"Cargando {model_name} (4-bit)...")
        
        start_load = time.time()
        model, tokenizer = load(model_name)
        print(f"Modelo cargado en {time.time() - start_load:.2f} s")
        
        start_gen = time.time()
        prompt = "Explica en una frase qué es QLoRA."
        response = generate(model, tokenizer, prompt=prompt, max_tokens=40, verbose=False)
        elapsed = time.time() - start_gen
        
        print(f"Respuesta: {response.strip()}")
        print(f"✅ QLoRA (MLX 4-bit) generación completada en: {elapsed:.2f} s")
        return elapsed
    except ImportError:
        print("⚠️ Instala mlx-lm con: pip install mlx-lm")
        return None

if __name__ == "__main__":
    device = get_device()
    print(f"🖥️  Dispositivo detectado: {device.type.upper()} ({platform.machine()})")
    
    bert_time = benchmark_bert(device)
    lora_time = benchmark_lora(device)
    qlora_time = benchmark_qlora_mlx()
    
    print("\n=== Resumen de Benchmarks ===")
    print(f"BERT (Inferencia): {bert_time*1000:.2f} ms/iter")
    print(f"LoRA (Training):   {lora_time*1000:.2f} ms/step")
    if qlora_time:
        print(f"QLoRA/MLX (4-bit): {qlora_time:.2f} s (40 tokens)")