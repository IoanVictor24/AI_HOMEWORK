# Clasificarea Multi-Clasă a Gazelor în Condiții de Derivă Temporală a Senzorilor Utilizând Deep Learning

* **Autor:** Șarpe Ioan-Victor — Departamentul Inginerie Software
* **Proiect:** 2.6 — *Gas Sensor Array Drift Dataset* (UCI Machine Learning Repository)
* **Google Colab Notebook (cu output-urile salvate):** [Deschide în Google Colab](https://colab.research.google.com/drive/1XRcp6WozNdi9q8qdMOzqiBqqdnx5xnuK)

---

## 1. Descrierea Problemei și a Setului de Date

Sistemele artificiale de detecție olfactivă (*electronic noses*) bazate pe matrici de senzori chimici cu oxizi metalici semiconductori (MOX) suferă în exploatarea pe termen lung de fenomenul de **derivă temporală (*Sensor Drift*)**: îmbătrânirea stratului sensibil, contaminarea suprafeței și fluctuațiile de umiditate modifică treptat distribuția semnalelor electrice $P_t(X, y)$ față de calibrarea inițială $P_0(X, y)$.

* **Setul de date:** [UCI Gas Sensor Array Drift Dataset](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset)
* **Dimensiune:** 13.910 măsurători colectate pe parcursul a 36 de luni (2008–2011), organizate cronologic în 10 loturi (`Batch 1` → `Batch 10`).
* **Reprezentare:** 16 senzori chimici × 8 trăsături = **128 dimensiuni** (2 trăsături de regim staționar $\Delta R$, $|\Delta R|/R_0$ și 6 trăsături tranzitorii EMA pentru $\alpha \in \{0.001, 0.01, 0.1\}$).
* **Clase (6 gaze):** Etanol, Etilenă, Amoniac, Acetaldehidă, Acetonă și Toluen.

---

## 2. Contribuții și Extensii Implementate

1. **Demonstrarea Capcanei Validării Aleatorii & Time-Series CV (Extensia 1):**
   * Arătăm că `Stratified 5-Fold CV` produce o acuratețe iluzorie de **98,43%** din cauza *data leakage*-ului temporal, în timp ce evaluarea cronologică reală coboară la **71,07%** (`Batch 1–5 → 6–10`) și **42,78%** (`Batch 1 → Batch 10`).
   * Implementăm 3 protocoale strict cronologice (Fără recalibrare, *Expanding Window*, *Sliding Window* $W=3$) cu preprocesare (`StandardScaler`) calibrată exclusiv pe datele de antrenare.
2. **Rețea Convoluțională Unidimensională `1D CNN` (16 × 8) (Extensia 2):**
   * Reformulează vectorul plat de 128 trăsături într-un tensor spațial $X \in \mathbb{R}^{8 \times 16}$ (8 canale de trăsături pe axa celor 16 senzori) pentru a capta corelațiile locale inter-senzor reziliente la derivă.
3. **Reducerea Neliniară a Dimensionalității prin `UMAP + MLP` & Studiu de Ablație (Extensia 3):**
   * Proiecție *out-of-sample* (`.fit_transform()` strict pe train, `.transform()` pe viitor) comparată pe dimensiuni latente $d \in \{8, 16, 32\}$.
4. **Benchmark Clasic (`SVM-RBF`, `XGBoost`) și Stabilitate Multi-Seed (Extensia 4):**
   * Comparație cu metode consacrate pe date tabulare și rulare pe 5 seed-uri independente cu testare statistică pereche (*Wilcoxon signed-rank* & *paired t-test*).
5. **Unsupervised Domain Adaptation prin `1D CNN + DANN` (Extensia 5):**
   * Integrarea unui *Gradient Reversal Layer* (GRL) și a unui discriminator de domeniu (Ganin et al., JMLR 2016) pentru alinierea distribuțiilor latente între loturile trecute etichetate și loturile viitoare complet neetichetate.

---

## 3. Rezultate Experimentale Principale (`Batch 2` → `Batch 10`)

### A. Protocoale Cronologice și Benchmark Clasic vs. Deep Learning

| Model / Arhitectură | Protocol Evaluare | Medie Acc B2..B10 (%) | Macro F1 (%) | Acuratețe Batch 10 (%) |
| :--- | :--- | :---: | :---: | :---: |
| MLP Baseline (128D) | Stratified 5-Fold (Leakage) | 98,43 ± 0,96 | 98,28 | — |
| 1D CNN (16×8) | Fără recalibrare (Train B1) | 37,20 | 32,81 | 40,11 |
| UMAP (16D) + MLP | Expanding Window | 71,81 | 69,80 | 51,53 |
| XGBoost (200 arbori) | Expanding Window | 77,18 | — | 66,89 |
| 1D CNN (16×8) — 5 seeds | Expanding Window | 81,43 | 77,71* | 71,78* |
| MLP Baseline — 5 seeds | Expanding Window | 82,00 | 74,85* | 68,44* |
| SVM (Kernel RBF) | Expanding Window | 83,52 | — | 72,42 |

*\*Valorile Macro F1 și Batch 10 pentru 1D CNN și MLP provin din rularea de referință (`seed = 42`).*

### B. Unsupervised Domain Adaptation (`1D CNN + DANN` — Fără Etichete Noi)

| Protocol Evaluare (1D CNN) | Etichete pe Lotul Viitor | Medie Acc B2..B10 (%) | Macro F1 (%) | Acuratețe Batch 10 (%) |
| :--- | :--- | :---: | :---: | :---: |
| Baseline fără adaptare (`B1 → Bk`) | 0 (Niciuna) | 37,20 | 32,81 | 40,11 |
| **1D CNN + DANN (`B1 + Bk` unlab)** | **0 (Doar $X_t$ neetichetat)** | **52,95 (+15,75%)** | **43,31** | **60,94 (+20,83%)** |
| 1D CNN + DANN (Expanding) | Doar pe istoricul trecut | 74,83 | 69,05 | 71,64 |

---

## 4. Structura Folderului și Reproducere

* `GAS_Sensor.ipynb` *(înlocuiește cu numele exact al fișierului urcat)* — Notebook-ul complet PyTorch / Scikit-Learn / UMAP (optimizat pentru Google Colab GPU).
* `Raport_Tehnic_Gas_Sensor_Drift_Sarpe_Ioan_Victor_v2.docx` — Raportul tehnic complet al proiectului.
* `Prezentare_Gas_Sensor_Drift_Sarpe_Ioan_Victor_v2.pptx` — Prezentarea proiectului (14 slide-uri cu notițe pentru prezentator).

### Rularea codului
1. Deschide notebook-ul direct din [Google Colab](https://colab.research.google.com/drive/1XRcp6WozNdi9q8qdMOzqiBqqdnx5xnuK) sau încarcă fișierul `.ipynb` din acest folder (`Runtime → Change runtime type → T4 GPU`).
2. Asigură-te că fișierele `batch1.dat` – `batch10.dat` sunt disponibile (fie descărcate automat din arhiva UCI, fie încărcate în Google Drive în directorul `GAS_Sensor_Data` și indicate prin `DATA_DIR` — *păstrează varianta folosită în codul tău*).
3. Rulează celulele în ordine (`Runtime → Run all`). Rezultatele sunt generate determinist (`seed = 42` pentru rularea de referință).
