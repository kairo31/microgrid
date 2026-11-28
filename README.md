# Microgrid hibrida PLTMH-PLTS-baterai-genset: environment, baseline, dan tuning SAC/PPO

Semua data sintetis; semua parameter ilustratif (lihat `mg_config.py`).

## Isi
| File | Fungsi |
| --- | --- |
| `mg_config.py` | Parameter sistem dan biaya (kRp), skenario harga solar |
| `mg_data.py` | Generator beban, PLTS, debit sungai (berkorelasi hujan), split, set shift |
| `mg_env.py` | Environment Gymnasium, kebijakan rule-based dan diesel-only |
| `mg_milp.py` | MILP perfect-foresight (batas bawah biaya) |
| `rl_common.py` | Utilitas bersama (model, evaluasi, bootstrap CI) |
| `evaluate_baselines.py` | Biaya diesel-only, rule-based, MILP per hari |
| `calibrate.py` | Saran `reward_scale` dan sweep VoLL |
| `train_optuna.py` | Tuning SAC atau PPO (budget identik, resumable) |
| `train_final.py` | Latih ulang multi-seed, kurva, test + shift, optimality gap |
| `tuning_kaggle.ipynb` | Notebook Kaggle/Colab |
| `test_mg.py`, `test_rl_pipeline.py` | Unit test dan uji alur |

## Urutan kerja
```bash
pip install -r requirements.txt
pytest                                          # 39 tes
python calibrate.py                             # opsional: kalibrasi reward_scale, VoLL
python evaluate_baselines.py --scenario S2 --out out
python train_optuna.py --algo sac --scenario S2 --n-trials 40 --timesteps 100000 --seeds 2 --out out
python train_optuna.py --algo ppo --scenario S2 --n-trials 40 --timesteps 100000 --seeds 2 --out out
python train_final.py --params out/best_sac_S2_small_sedang.json --seeds 5 --timesteps 500000 \
    --baselines out/baselines_S2_sedang.json --out out      # lalu ulangi untuk PPO
```
`--n-trials` adalah target total; menjalankan ulang melanjutkan dari `optuna_*.db`.

## Temuan awal dan masalah yang diketahui (sandbox 1 core, 1 seed, latihan pendek)
- **Aturan baterai:** pelepasan baterai dibatasi pada defisit yang ada (inverter mengikuti beban). Sebelum aturan ini PPO macet di biaya validasi sekitar 300 kRp/hari karena membuang daya baterai; sesudahnya sekitar 27 (rule-based 30, MILP 16).
- **Genset tidak dipakai (PPO):** pada hari kering atau PLTMH padam, PPO standar menyetel `a_gen` ke -1 dan tidak pernah menyalakan genset, sehingga biaya test jauh di atas rule-based (sekitar 170 vs 94). Latihan lebih panjang (300 ribu langkah), entropi lebih tinggi, dan oversampling hari defisit tidak memperbaiki. Penyebab yang terdiagnosis: eksplorasi tanpa korelasi waktu (genset butuh menyala berjam-jam) dan aksi tersaturasi di batas.
- **gSDE (`--sde-freq 16`)** sempat memperbaiki PPO pada 100 ribu langkah (test 127, kemarau 958) tetapi runtuh lagi pada 150-200 ribu langkah. **SAC** (update tiap 4 langkah, 100 ribu langkah) terus membaik dan tetap memakai genset, tetapi belum cukup bukti. Ini harus dijawab lewat tuning dan multi-seed yang adil, atau lewat perubahan formulasi aksi genset (mis. pelindung auto-start pada SoC rendah, yang mengubah apa yang dipelajari agen).
- Opsi `--sde-freq` dan `--oversample-hard` ada di `train_optuna.py` dan `train_final.py`, berlaku sama untuk SAC dan PPO (default mati).

## Catatan
- Test set hanya dipakai di `train_final.py`, sekali, setelah tuning selesai.
- Budget tuning (trial, timestep, seed, hari validasi, sampler, pruner) harus sama untuk SAC dan PPO.
- Genset dikodekan lewat ambang pada aksi kontinu (`a_gen <= 0` berarti mati).
- Kecepatan di sandbox 1 core: PPO sekitar 1 menit, SAC sekitar 6 menit per 100 ribu langkah (`gradient_steps=1`).
