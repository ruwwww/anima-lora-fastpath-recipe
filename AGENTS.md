# AGENTS.md — Playbook Pelatihan & Preparasi Dataset LoRA Anima (Cosmos 2 DiT)

Dokumen ini adalah instruksi operasional untuk AI Agent (**OpenCode, Codex, Freebuff, Hermes, Claude Code, Cursor**) yang bekerja di direktori `/mnt/data/finetune-anima/`.

---

## 1. Quick Invariants (Hal Wajib & Pantangan Keras)

- **Python Binary:** Selalu gunakan `/home/kuroko/.conda/envs/ai/bin/python`
- **Attention Backend:** **WAJIB `--attn_mode="torch"`**. DILARANG menggunakan `sageattn` (tidak ada backward pass di sd-scripts, bobot akan jadi nol).
- **Daemon Environment:** Saat memeriksa status atau submit job ke fastpath runtime daemon, **WAJIB set `PYTHONPATH="/mnt/data/finetune-anima/anima-lora-fastpath-recipe"`**.
- **Model Checkpoint Conversion:** Output LoRA dari Kohya harus dikonversi via `/mnt/data/finetune-anima/sd-scripts/networks/convert_anima_lora_to_comfy.py` ke folder `/home/kuroko/ComfyUI/models/loras/` dengan izin `chmod 664`.
- **GPU Service Restart:** Jangan restart otomatis `comfyui.service` background setelah training kecuali diminta oleh user.

---

## 2. Directory Structure & Key Paths

```
/mnt/data/finetune-anima/
├── sd-scripts/                         # Fork kohya-ss untuk Anima Cosmos 2 DiT
├── anima-lora-fastpath-recipe/         # Engine runtime daemon persistent VRAM
├── runtime_daemon.sqlite3              # Database task queue daemon
├── wd14_tagger_model/                  # Model WD14 ONNX
├── data_root_<concept>/                # Folder dataset per konsep
│   ├── dataset.toml                    # Konfigurasi dataset Kohya
│   └── <repeats>_<concept>/            # File citra + file .txt caption
├── output_lora/<concept>_<epochs>ep/   # Output safetensors hasil training
└── AGENTS.md                           # SOP ini
```

- Base DiT Model: `/home/kuroko/ComfyUI/models/diffusion_models/anima-base-v1.0.safetensors`
- Text Encoder: `/mnt/data/models/text_encoders/qwen_3_06b_base.safetensors`
- Qwen Image VAE: `/home/kuroko/ComfyUI/models/vae/qwen_image_vae.safetensors` (flag: `--qwen_image_vae_2d`)
- ComfyUI Output: `/home/kuroko/ComfyUI/models/loras/`
- Label Studio DB: `/mnt/data/label-studio/data/label_studio.sqlite3`
- Label Studio Media: `/mnt/data/label-studio/data/media`

---

## 3. Workflow Lengkap Eksekusi Tugas

### Tahap 1: Ekstraksi Citra dari Label Studio (Jika Sumbernya Project ID)
Jika user memberikan instruksi seperti *"siapin pelatihan project 11 Lubna"*:
Jalankan query SQLite ke `/mnt/data/label-studio/data/label_studio.sqlite3` pada tabel `task` dengan `project_id = <ID>`. Salin semua file dari media store ke `/mnt/data/finetune-anima/data_root_<concept>/<repeats>_<concept>/`.

### Tahap 2: Auto-Tagging WD14 (ONNX GPU)
Jalankan tagger otomatis:
```bash
/home/kuroko/.conda/envs/ai/bin/python /mnt/data/finetune-anima/sd-scripts/finetune/tag_images_by_wd14_tagger.py \
  /mnt/data/finetune-anima/data_root_<concept>/<repeats>_<concept> \
  --repo_id="SmilingWolf/wd-swinv2-tagger-v3" \
  --batch_size=8 \
  --thresh=0.35 \
  --character_threshold=0.85 \
  --onnx \
  --caption_extension=.txt
```

### Tahap 3: Pembersihan & Penyusunan Caption (Golden Rule)
- **Aturan Entanglement:**
  - **Absorpsi (Dihapus dari caption agar menyatu ke trigger):** Warna rambut, gaya rambut, poni, warna mata, ekspresi senyum/blush/mulut, tag noise (`1girl`, `solo`, `solo_focus`, `text`, `artist_name`, `anime_coloring`).
  - **Decouple (Dipertahankan di caption agar bisa diganti/dihilangkan saat prompting):** Pakaian (seragam, gaun, kemeja, rok), aksesoris pendukung (choker, pita), maskot/partner pendamping (`ghost`, `hitodama`), latar/lokasi.
- **Format awal caption:** `<trigger_word>, 1girl, solo, <decoupled_tags...>`
- **Keep Tokens:** Tetapkan `keep_tokens = 1` agar trigger token tidak bergeser saat shuffle.

### Tahap 4: File `dataset.toml`
Buat `/mnt/data/finetune-anima/data_root_<concept>/dataset.toml`:
```toml
[general]
shuffle_caption = true
keep_tokens = 1
caption_extension = ".txt"

[[datasets]]
resolution = [1024, 1024]
batch_size = 1
enable_bucket = true
min_bucket_reso = 512
max_bucket_reso = 1536
bucket_reso_steps = 32

  [[datasets.subsets]]
  image_dir = "/mnt/data/finetune-anima/data_root_<concept>/<repeats>_<concept>"
  num_repeats = 2
```

### Tahap 5: Eksekusi Job Fastpath Training
1. Tulis Job JSON di `/mnt/data/finetune-anima/<concept>_<epochs>ep_job.json`.
   Parameter inti:
   - `--optimizer_type=Prodigy`
   - `--learning_rate=1.0`
   - `--optimizer_args "weight_decay=0.01" "decouple=True" "use_bias_correction=True" "d_coef=1.0"`
   - `--network_dim=16`
   - `--network_alpha=16.0`
   - `--network_train_unet_only`
   - `--selective_checkpointing=count`
   - `--checkpoint_blocks=1`
   - `--compile`
   - `--compile_mode=default`
   - `--fused_lora`
   - `--fused_mlp`
   - `--fused_mlp_storage=fp8`
   - `--fused_mlp_fp8_backend=triton`
   - `--fused_mlp_fp8_direct_backward`
   - `--attn_mode=torch`
   - `--save_every_n_epochs=2`
   - `--save_state`
   - `--mixed_precision=bf16`
   - `--save_precision=bf16`
   - `--cache_latents`
   - `--qwen_image_vae_2d`
   - `--keep_tokens=1`
   - `--shuffle_caption`
   - `--persistent_session`

2. Submit ke queue daemon:
```bash
PYTHONPATH="/mnt/data/finetune-anima/anima-lora-fastpath-recipe" \
/home/kuroko/.conda/envs/ai/bin/python -m runtime \
  --database=/mnt/data/finetune-anima/runtime_daemon.sqlite3 \
  submit /mnt/data/finetune-anima/<concept>_<epochs>ep_job.json --preflight
```

3. Pantau status:
```bash
PYTHONPATH="/mnt/data/finetune-anima/anima-lora-fastpath-recipe" \
/home/kuroko/.conda/envs/ai/bin/python -m runtime \
  --database=/mnt/data/finetune-anima/runtime_daemon.sqlite3 \
  status <job_id>
```

### Tahap 6: Watcher & Konversi Checkpoint ComfyUI
Buat atau jalankan watcher script `auto_finish_<concept>.py`:
- Polling status hingga berstatus `succeeded`.
- Jalankan konversi untuk setiap checkpoint (`ep2`, `ep4`, ..., `final`):
  ```bash
  /home/kuroko/.conda/envs/ai/bin/python /mnt/data/finetune-anima/sd-scripts/networks/convert_anima_lora_to_comfy.py \
    <src_safetensors> <dst_comfy_safetensors>
  ```
- Terapkan `chmod 664 /home/kuroko/ComfyUI/models/loras/<concept>_*_comfy.safetensors`.
- Berikan ringkasan checkpoint dan contoh prompt siap pakai kepada user.

---

### Tahap 7: Pelatihan Remote Vast.ai via `anima_prep_train.py` (Cloud Pareto-Optimal)
Jika pelatihan dialihkan ke remote instance Vast.ai (misal RTX 5060 Ti / RTX 4090):

1. **Prinsip Pareto-Optimal (Harga vs. Kecepatan Download):**
   - Jangan memilih instance hanya berdasarkan harga termurah per jam (`$/hr`). Instance murah dengan bandwidth 100 Mbps akan memakan waktu download 10 menit lebih lama (menambah biaya idle time).
   - Gunakan evaluasi **Pareto Utility Score**: $\text{Score} = \text{inet\_down (Mbps)} - 2500 \times \text{dph\_total (\$/hr)}$.
   - Filter ketat: `inet_down_cost <= 0.005` (bebas biaya bandwidth siluman), `pcie_bw >= 6.0 GB/s`, dan `cuda_max_good >= 13.0`.
   - Cek daftar ranking host Pareto-optimal:
     ```bash
     /home/kuroko/.conda/envs/ai/bin/python /mnt/data/finetune-anima/anima_prep_train.py find-offers
     ```

2. **Zero-Overhead Cloud Invariants:**
   - **HAPUS `--save_state`:** Jangan pernah simpan optimizer state di cloud. File optimizer `optimizer.bin` berukuran ~320 MB per checkpoint (~2,2 GB total) yang memperlambat transfer hingga 12 menit. Inferensi hanya butuh file `.safetensors` (44 MB).
   - **Mid-Training Async Checkpoint Syncing:** Script otomatis menarik file `.safetensors` secara paralel saat epoch selesai dan langsung mengonversinya di lokal. Begitu training tuntas, instance langsung dihancurkan dalam hitungan detik (`--finish-action destroy`).
   - **Pre-compiled Warm Cache:** Cache Inductor/Triton ditarik dari Hugging Face CDN (`ruwwww/diffusion_loras`), menghilangkan jeda kompilasi 10 menit pada step 1.
   - **Local Pre-Caching (`precache-local` & Skip VAE/Text Encoder):**
     Jalankan pre-caching lokal sebelum provisioning cloud:
     ```bash
     /home/kuroko/.conda/envs/ai/bin/python /mnt/data/finetune-anima/anima_prep_train.py precache-local \
       --job-file /mnt/data/finetune-anima/<concept>_<epochs>ep_job.json \
       --te-variants 16
     ```
     Ini menghasilkan file `*_anima.npz` (latents VAE) dan `*_anima_te.npz` (multi-variant Qwen3 text embeddings) secara lokal. Job JSON otomatis disuntik flag `--skip_vae` dan `--skip_text_encoder`.
     Akibatnya: Instance cloud **TIDAK PERLU** download Qwen3 (1.2 GB) maupun VAE (240 MB). Cloud HANYA mengunduh model DiT base (`anima-base-v1.0.safetensors`)!
   - **Custom Pre-baked Docker Image (`ghcr.io/ruwwww/anima-fastpath:latest`):**
     Gunakan image pre-baked ini (berisi torch 2.13.0+cu130, diffusers, prodigyopt, rsync, tmux, path symlinks). Startup container instan tanpa `pip install` berulang.

3. **Mode End-to-End Otomatis (`remote-auto`):**
   ```bash
   /home/kuroko/.conda/envs/ai/bin/python /mnt/data/finetune-anima/anima_prep_train.py remote-auto \
     --job-file /mnt/data/finetune-anima/<concept>_<epochs>ep_job.json \
     --concept <concept> \
     --epochs <epochs> \
     --image ghcr.io/ruwwww/anima-fastpath:latest \
     --disk-gb 30 \
     --rental-type on-demand \
     --finish-action destroy
   ```
   *(Catatan: Opsi `--offer-id` bersifat opsional. Jika diabaikan, script otomatis memilih penawaran peringkat #1 dari Pareto frontier).*

4. **Perintah Kontrol Remote Modular:**
   - Pre-cache lokal: `python anima_prep_train.py precache-local --job-file <PATH>`
   - Cari penawaran terbaik: `python anima_prep_train.py find-offers`
   - Tunggu instance siap: `python anima_prep_train.py remote-wait --instance-id <ID>`
   - Sync dataset & model: `python anima_prep_train.py remote-provision --instance-id <ID> --job-file <PATH>`
   - Jalankan training: `python anima_prep_train.py remote-train --instance-id <ID> --job-file <PATH> [--background]`
   - Tarik & konversi checkpoint: `python anima_prep_train.py remote-pull --instance-id <ID> --concept <NAME> --epochs <N>`
   - Remote SSH: `python anima_prep_train.py remote-ssh --instance-id <ID> --cmd "<CMD>"`
   - Hapus instance: `python anima_prep_train.py remote-destroy --instance-id <ID>`
