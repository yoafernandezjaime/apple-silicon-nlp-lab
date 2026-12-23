import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = (predictions == labels).mean()
    return {"accuracy": float(accuracy)}

def main():
    device = get_device()
    print(f"🖥️  Entrenando en dispositivo: {device.upper()}")

    # Usamos DistilBERT (más liviano y rápido que BERT base, ideal para pruebas locales)
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print("📥 Cargando dataset de reseñas (IMDb)...")
    dataset = load_dataset("imdb")

    # Tomamos una muestra pequeña para que el experimento corra en pocos minutos
    train_subset = dataset["train"].shuffle(seed=42).select(range(800))
    test_subset = dataset["test"].shuffle(seed=42).select(range(200))

    def tokenize_fn(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

    print("✂️  Tokenizando textos...")
    tokenized_train = train_subset.map(tokenize_fn, batched=True)
    tokenized_test = test_subset.map(tokenize_fn, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    training_args = TrainingArguments(
        output_dir="./results_bert",
        eval_strategy="epoch",
        save_strategy="no",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=2,
        weight_decay=0.01,
        use_mps_device=(device == "mps"),
        report_to="none",
        logging_steps=10,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        compute_metrics=compute_metrics,
    )

    print("\n🚀 Iniciando fine-tuning...")
    trainer.train()

    print("\n📊 Evaluando en test set...")
    metrics = trainer.evaluate()
    print(f"✅ Accuracy final: {metrics['eval_accuracy']*100:.2f}%")

    # Prueba rápida con frases nuevas
    print("\n🔍 Probando predicciones en tiempo real:")
    sample_texts = [
        "This movie was an absolute masterpiece, I loved every minute!",
        "Terrible plot and boring acting. Complete waste of time.",
        "It had a few good scenes, though the ending felt a bit rushed."
    ]
    model.eval()
    inputs = tokenizer(sample_texts, padding=True, truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)

    for text, prob in zip(sample_texts, probs):
        label = "POSITIVO" if prob.argmax().item() == 1 else "NEGATIVO"
        confidence = prob.max().item() * 100
        print(f"  [{label} - {confidence:.1f}%] \"{text}\"")

if __name__ == "__main__":
    main()