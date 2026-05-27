import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

print("=== LANGKAH 1: MENYIAPKAN DATASET (MINIMAL 500 DATA) ===")

review_positif = [
    "Sangat bagus sekali pelayanan ramah makanan lezat",
    "Produk original berkualitas mantap fast respon",
    "Suka sekali belanja di sini barang cepat sampai dan kurir ramah",
    "Kualitas barang bintang lima harga sangat murah",
    "Aplikasi ini sangat membantu dan mudah digunakan pengguna"
]

review_negatif = [
    "Kecewa banget barang rusak pas datang penjual tidak tanggung jawab",
    "Makanan basi pelayanan buruk sekali menyesal beli di sini",
    "Jangan beli di sini penipu respon lambat barang KW",
    "Kualitas produk sangat jelek tidak sesuai dengan foto",
    "Pengiriman lambat sekali kapok belanja di toko ini"
]

texts = []
labels = []
for _ in range(250):
    texts.append(np.random.choice(review_positif))
    labels.append(1)  # Label 1 = Sentimen Positif
    
    texts.append(np.random.choice(review_negatif))
    labels.append(0)  # Label 0 = Sentimen Negatif

df = pd.DataFrame({"text": texts, "label": labels})
print(f"Total data yang berhasil dibuat: {len(df)} baris.")

df_train = df.sample(frac=0.8, random_state=42)
df_val = df.drop(df_train.index)

train_dataset = Dataset.from_pandas(df_train)
val_dataset = Dataset.from_pandas(df_val)


print("\n=== LANGKAH 2: LOAD MODEL INDOBERT DAN TOKENISASI ===")

model_name = "indolem/indobert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=32)

tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_val = val_dataset.map(tokenize_function, batched=True)


print("\n=== LANGKAH 3: SET METRIK EVALUASI ===")
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    acc = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary')
    
    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


print("\n=== LANGKAH 4: KONFIGURASI TRAINER DAN TRAINING ===")

model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",       
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=2,          
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=10,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    compute_metrics=compute_metrics,
)

print("\n--- Memulai Proses Fine-tuning IndoBERT ---")
trainer.train()


print("\n=== LANGKAH 5: HASIL EVALUASI MODEL AKHIR ===")
eval_results = trainer.evaluate()
print(f"Accuracy  : {eval_results['eval_accuracy']:.4f}")
print(f"Precision : {eval_results['eval_precision']:.4f}")
print(f"Recall    : {eval_results['eval_recall']:.4f}")
print(f"F1-Score  : {eval_results['eval_f1']:.4f}")
print("\nProses selesai!")