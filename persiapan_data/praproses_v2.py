"""
PRAPROSES V2 (revisi) — dipakai bersama oleh siapkan_korpus.py dan skenario v2
===============================================================================
Urutan (sama untuk tweet X dan korpus berita, supaya kosakatanya cocok):
  1. cleaning      : hapus URL, mention, angka, emoji, tanda baca; hashtag disimpan katanya
  2. case folding  : huruf kecil
  3. normalisasi   : huruf berulang (bangettt -> banget) + kata gaul -> baku (kamus alay nasalsabila)
  4. stopword      : dibuang (daftar Sastrawi), KECUALI kata negasi (tidak, bukan, jangan, ...)
  5. stemming      : Sastrawi (hasil di-cache per kata supaya cepat)

Kenapa sekarang pakai stopword + stemming?
  - Korpus berita dari kakak tingkat SUDAH dibuang stopword-nya dan sebagian besar sudah di-stem.
    Tweet harus diproses dengan cara yang sama, kalau tidak "menghina" (tweet) dan "hina" (berita)
    dianggap kata berbeda dan GloVe/TF-IDF tidak nyambung.
  - Fitur utama revisi adalah TF-IDF + ekspansi GloVe (bukan model urutan kata), sehingga
    stopword & stemming lazim dipakai (seperti penelitian kelompok bimbingan).
"""
import html
import re
from functools import lru_cache

import requests

URL_KAMUS = ("https://raw.githubusercontent.com/nasalsabila/kamus-alay/master/"
             "colloquial-indonesian-lexicon.csv")
KAMUS_CADANGAN = {
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "ngga": "tidak", "enggak": "tidak",
    "gk": "tidak", "tdk": "tidak", "g": "tidak", "kagak": "tidak", "tak": "tidak",
    "lu": "kamu", "lo": "kamu", "loe": "kamu", "elu": "kamu", "elo": "kamu",
    "gue": "saya", "gw": "saya", "gua": "saya", "aku": "saya",
    "bgt": "banget", "bngt": "banget", "dgn": "dengan", "yg": "yang", "udah": "sudah", "udh": "sudah",
}
NEGASI = {"tidak", "bukan", "jangan", "belum", "tanpa", "tak", "enggak", "nggak", "gak"}
# Daftar stopword Sastrawi hanya 123 kata baku. Kata penghubung & partikel gaul di bawah ini
# sangat sering muncul di tweet sehingga "menempel" ke hampir semua kata dan merusak similarity GloVe
# (mis. goblok -> memang, kok, lah). Kata ganti orang (kamu, dia, mereka) SENGAJA tidak dibuang
# karena penting untuk menunjukkan sasaran hinaan.
STOP_TAMBAHAN = set("""
kok sih nih lah kan dong deh tuh nya yah loh lho mah tah toh kek
kalo kalau memang emang emg aja gitu gini begini begitu kayak kayaknya kaya banget bgt sangat amat
sudah udah udh telah masih lagi pun juga jadi bisa ada akan karena krn sama terus trus lalu biar supaya
buat untuk dengan dari ke pada oleh seperti hanya cuma cuman doang tapi tetapi namun atau sedang baru
mau ingin harus bahwa sebagai ini itu tersebut sini situ sana mana apa kenapa mengapa gimana bagaimana
yang dan di agar sih wkwk wk ha haha hehe hihi anjir
""".split())
POLA_SAMPAH = re.compile(r"^(?:[wk]{3,}|(?:ha|he|hi|hu){2,}h?|\w+com)$")   # wkwkwk, hahaha, detikcom, dll.
# sisa-sisa halaman web yang ikut tersimpan di korpus berita
SAMPAH_BERITA = [r"\bscroll to continue with content\b", r"\badvertisement\b", r"\bbaca juga\b"]


def muat_kamus():
    import io
    import pandas as pd
    try:
        r = requests.get(URL_KAMUS, timeout=20)
        r.raise_for_status()
        d = pd.read_csv(io.StringIO(r.text))
        kamus = dict(zip(d["slang"].astype(str).str.lower(), d["formal"].astype(str).str.lower()))
        kamus.update(KAMUS_CADANGAN)
        print(f"Kamus slang online dimuat: {len(kamus)} entri")
        return kamus
    except Exception as e:
        print(f"Kamus online gagal diunduh ({e}). Memakai kamus cadangan.")
        return dict(KAMUS_CADANGAN)


class Praproses:
    def __init__(self, kamus, stem=True, stopword=True):
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
        self.kamus = kamus
        self.pakai_stem = stem
        self.stop = (set(StopWordRemoverFactory().get_stop_words()) | STOP_TAMBAHAN) - NEGASI if stopword else set()
        self._stemmer = StemmerFactory().create_stemmer()
        # Sastrawi menyimpan kamus kata dasar sebagai list (pencarian lambat, +-20 ms/kata).
        # Diubah ke set -> +-100x lebih cepat, hasil stemming tetap sama.
        kamus_dasar = self._stemmer.delegatedStemmer.dictionary
        kamus_dasar.words = set(kamus_dasar.words)
        self.stem_kata = lru_cache(maxsize=2_000_000)(self._stemmer.stem)

    def bersihkan(self, teks):
        """Langkah 1-3 (sama seperti persiapan_data.py versi lama)."""
        t = html.unescape(str(teks))
        t = re.sub(r"https?://\S+|www\.\S+", " ", t)
        t = re.sub(r"@\w+", " ", t)
        t = re.sub(r"#(\w+)", r" \1 ", t)
        t = t.lower()
        t = re.sub(r"[^a-z\s]", " ", t)
        t = re.sub(r"(.)\1{2,}", r"\1", t)
        return " ".join(self.kamus.get(w, w) for w in t.split())

    def stopword_stem(self, teks):
        """Langkah 4-5. Dipakai untuk tweet (setelah bersihkan) dan korpus berita."""
        out = []
        for w in teks.split():
            if w in self.stop or POLA_SAMPAH.match(w):
                continue
            if self.pakai_stem and len(w) > 3:
                w = self.stem_kata(w)
            if w and w not in self.stop:
                out.append(w)
        return " ".join(out)

    def tweet(self, teks):
        return self.stopword_stem(self.bersihkan(teks))

    def berita(self, baris):
        t = baris.lower()
        for pola in SAMPAH_BERITA:
            t = re.sub(pola, " ", t)
        t = re.sub(r"[^a-z\s]", " ", t)
        return self.stopword_stem(t)
