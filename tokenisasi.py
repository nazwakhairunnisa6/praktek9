import nltk
import spacy
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

nltk.download('punkt')

corpus = [
    "Pelayanan di restoran ini sangat memuaskan makanan juga enak",
    "Kecewa dengan kualitas produk ini tidak sesuai ekspektasi saya",
    "Aplikasi ini sangat membantu dan mudah digunakan untuk belajar",
    "Saya merasa rugi membeli barang ini karena cepat rusak",
    "Restoran ini memberikan pelayanan terbaik dengan harga murah",
    "Kualitas barang sangat buruk dan pelayanan tidak ramah"
]

# 1. Tokenisasi Teks menggunakan NLTK dan spaCy
print("=== LANGKAH 1: HASIL TOKENISASI ===")

# Tokenisasi dengan NLTK
print("\n--- Hasil Tokenisasi NLTK ---")
nltk_tokenized_corpus = []
for text in corpus:
    tokens = nltk.word_tokenize(text.lower())
    nltk_tokenized_corpus.append(tokens)
    print(tokens)

# Tokenisasi dengan spaCy
print("\n--- Hasil Tokenisasi spaCy ---")
try:
    nlp = spacy.load("en_core_web_sm")
    for text in corpus:
        doc = nlp(text.lower())
        spacy_tokens = [token.text for token in doc]
        print(spacy_tokens)
except Exception as e:
    print("Peringatan: spaCy model belum terunduh sempurna, dilewati dahulu.")

print("\n" + "="*50 + "\n")

# 2. Membuat Word Embeddings Sederhana (Co-occurrence Matrix)
print("=== LANGKAH 2: MEMBUAT WORD EMBEDDINGS ===")

# Ambil semua kata unik dari corpus
vocab = sorted(list(set([word for sentence in nltk_tokenized_corpus for word in sentence])))
word_to_idx = {word: i for i, word in enumerate(vocab)}
vocab_size = len(vocab)

# Buat matriks representasi kata (dimensi: jumlah kata x jumlah kata)
# Menggunakan metode Co-occurrence (kata yang sering muncul bersama dalam satu kalimat)
embeddings_matrix = np.zeros((vocab_size, vocab_size))

for sentence in nltk_tokenized_corpus:
    for i, word in enumerate(sentence):
        for j, context_word in enumerate(sentence):
            if i != j:  # Jika bukan kata yang sama
                embeddings_matrix[word_to_idx[word]][word_to_idx[context_word]] += 1

print(f"Berhasil membuat embedding untuk {vocab_size} kata unik!")
print("Contoh Vektor kata 'pelayanan':\n", embeddings_matrix[word_to_idx['pelayanan']])

print("\n" + "="*50 + "\n")

# 3. Visualisasi Word Embeddings menggunakan PCA
print("=== LANGKAH 3: VISUALISASI DENGAN PCA ===")

# Reduksi dimensi menggunakan PCA dari ukuran vocab menjadi 2 dimensi (X dan Y)
pca = PCA(n_components=2)
vectors_2d = pca.fit_transform(embeddings_matrix)

# Membuat Grafik/Plot menggunakan Matplotlib
plt.figure(figsize=(11, 9))
plt.scatter(vectors_2d[:, 0], vectors_2d[:, 1], color='red', edgecolors='k', s=100)

# Menampilkan teks kata di samping titik koordinatnya
for word, idx in word_to_idx.items():
    plt.annotate(word, xy=(vectors_2d[idx, 0], vectors_2d[idx, 1]), xytext=(5, 2), textcoords='offset points', fontsize=10)

plt.title("Visualisasi Word Embeddings Menggunakan PCA (Latihan 2 - Bebas Gensim)")
plt.xlabel("Komponen PCA 1")
plt.ylabel("Komponen PCA 2")
plt.grid(True)

print("Menampilkan grafik visualisasi... (Cek jendela pop-up grafik kamu)")
plt.show()