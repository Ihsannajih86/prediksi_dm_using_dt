# Backend — HealthCare (revisi dataset baru)

## Letakkan file:
- Dataset kamu pada: Backend/data/diabetes.csv (kolom wajib: age, gender, pulse_rate, systolic_bp, diastolic_bp, glucose, height, weight, bmi, family_diabetes, hypertensive, family_hypertension, cardiovascular_disease, stroke, diabetic)

## Install & run
1. buat virtualenv, aktifkan
2. pip install -r requirements.txt
3. jalankan training manual:
   python Backend/scripts/train_model.py --data Backend/data/diabetes.csv --test_size 0.25 --random_state 42
   atau panggil endpoint POST /api/train
4. jalankan server:
   python Backend/app.py
5. endpoints:
   - GET /api/features
   - POST /api/train  (json: {"test_size":0.25,"random_state":42})
   - GET /api/model-info
   - POST /api/predict (body: features keys exactly as in /api/features)

## Catatan
- Gender dan binary flags dapat berupa berbagai format (0/1, 'male'/'female', 'yes'/'no'); preprocessor menangani mapping.
- Jika akurasi < 0.8, kita bisa:
  - men-tune lebih agresif,
  - tambahkan ensemble (RandomForest) sebagai opsi,
  - lakukan augmentation (SMOTE) — imbalanced-learn sudah dicantumkan sebagai optional dependency.
