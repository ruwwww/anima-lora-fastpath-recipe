#!/usr/bin/env python3
"""
anima_prep_train.py — Unified Agent Helper for Anima LoRA Preparation & Training
Designed for AI Agents (OpenCode, Codex, Freebuff, Hermes, Claude Code) and Humans.

Usage:
  # 1. Export from Label Studio
  python anima_prep_train.py export-ls --project-id 11 --concept lubna --repeats 2

  # 2. Tag with WD14 ONNX GPU
  python anima_prep_train.py tag --concept lubna --repeats 2

  # 3. Clean and decouple captions
  python anima_prep_train.py clean-captions --concept lubna --repeats 2 --trigger lubna --gender 1girl

  # 4. Create dataset config & Job JSON
  python anima_prep_train.py create-job --concept lubna --repeats 2 --epochs 10

  # 5. Submit to runtime daemon
  python anima_prep_train.py submit --concept lubna --epochs 10

  # 6. Watch and convert checkpoints to ComfyUI
  python anima_prep_train.py watch --job-id lubna-10ep-1200s --concept lubna --epochs 10

  # Or run end-to-end:
  python anima_prep_train.py run-all --project-id 11 --concept lubna --repeats 2 --epochs 10 --trigger lubna
"""

import os
import sys
import json
import glob
import re
import time
import shutil
import sqlite3
import argparse
import subprocess
import threading
from datetime import datetime, timezone

# Invariants & Paths
PYTHON_BIN = "/home/kuroko/.conda/envs/ai/bin/python"
WORKSPACE_DIR = "/mnt/data/finetune-anima"
SD_SCRIPTS_DIR = "/mnt/data/finetune-anima/sd-scripts"
FASTPATH_RECIPE_DIR = "/mnt/data/finetune-anima/anima-lora-fastpath-recipe"
DB_PATH = "/mnt/data/finetune-anima/runtime_daemon.sqlite3"
LS_DB_PATH = "/mnt/data/label-studio/data/label_studio.sqlite3"
LS_MEDIA_DIR = "/mnt/data/label-studio/data/media"
COMFY_LORA_DIR = "/home/kuroko/ComfyUI/models/loras"
CONVERT_SCRIPT = "/mnt/data/finetune-anima/sd-scripts/networks/convert_anima_lora_to_comfy.py"
TAGGER_SCRIPT = "/mnt/data/finetune-anima/sd-scripts/finetune/tag_images_by_wd14_tagger.py"
PRECACHE_SCRIPT = "/mnt/data/finetune-anima/sd-scripts/anima_precache.py"

# Pre-baked remote image (torch 2.13.0+cu130, py3.10, all trainer deps, rsync/tmux, path symlinks).
# Built by .github/workflows/docker-image.yml in ruwwww/anima-lora-fastpath-recipe.
DEFAULT_REMOTE_IMAGE = "ghcr.io/ruwwww/anima-fastpath:latest"
PRECACHE_FLAGS = ("--skip_vae", "--skip_text_encoder")

BASE_DIT = "/home/kuroko/ComfyUI/models/diffusion_models/anima-base-v1.0.safetensors"
QWEN3_ENCODER = "/mnt/data/models/text_encoders/qwen_3_06b_base.safetensors"
QWEN_VAE = "/home/kuroko/ComfyUI/models/vae/qwen_image_vae.safetensors"

DEFAULT_EXCLUDE_TAGS = {
    # Hair features (absorbed to trigger)
    "purple_hair", "pink_hair", "blue_hair", "multicolored_hair", "streaked_hair", "two-tone_hair",
    "long_hair", "very_long_hair", "short_hair", "medium_hair", "hair_over_one_eye", "hair_over_eyes",
    "blunt_bangs", "eyes_visible_through_hair", "bangs", "single_hair_bun", "hair_bun", "ahoge",
    "blonde_hair", "black_hair", "brown_hair", "drill_hair", "colored_inner_hair", "hair_rings",
    # Eye & facial features (absorbed to trigger)
    "yellow_eyes", "amber_eyes", "colored_eyes", "purple_eyes", "blue_eyes", "red_eyes", "blank_eyes",
    "black_eyes", "brown_eyes", "thick_eyebrows", "crying_with_eyes_open", "bags_under_eyes",
    "blush", "smile", "open_mouth", "closed_mouth", "wavy_mouth", "teeth", "upper_teeth_only",
    ":3", ":o", "@_@", "skin_fang", "fang", "closed_eyes",
    "portrait", "close-up", "face",
    # Noise tags
    "virtual_youtuber", "multiple_girls", "2girls", "solo_focus", "text", "english_text",
    "speech_bubble", "watermark", "artist_name", "username", "parody", "anime_coloring"
}


def get_dataset_dir(concept: str, repeats: int) -> str:
    return os.path.join(WORKSPACE_DIR, f"data_root_{concept}", f"{repeats}_{concept}")


def export_label_studio(project_id: int, concept: str, repeats: int) -> int:
    out_dir = get_dataset_dir(concept, repeats)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[*] Querying Label Studio SQLite for project_id={project_id}...")
    
    con = sqlite3.connect(LS_DB_PATH)
    cur = con.cursor()
    cur.execute("SELECT task.id, task.data FROM task WHERE task.project_id = ? ORDER BY task.id ASC", (project_id,))
    rows = cur.fetchall()
    
    count = 0
    for task_id, data_str in rows:
        data = json.loads(data_str)
        img_rel = data.get("image") or data.get("$undefined$")
        if not img_rel:
            continue
        if img_rel.startswith("/data/"):
            img_rel = img_rel[len("/data/"):]
        src_path = os.path.join(LS_MEDIA_DIR, img_rel)
        if not os.path.exists(src_path):
            print(f"[-] Image not found: {src_path}")
            continue
        
        ext = os.path.splitext(src_path)[1]
        count += 1
        dst_name = f"{concept}_{count:03d}_task{task_id}{ext}"
        shutil.copy2(src_path, os.path.join(out_dir, dst_name))
        
    con.close()
    print(f"[+] Successfully exported {count} images to {out_dir}")
    return count


def run_tagging(concept: str, repeats: int, batch_size: int = 8, thresh: float = 0.35):
    image_dir = get_dataset_dir(concept, repeats)
    print(f"[*] Starting WD14 SwinV2 Tagging on GPU for {image_dir}...")
    cmd = [
        PYTHON_BIN, TAGGER_SCRIPT,
        image_dir,
        "--repo_id=SmilingWolf/wd-swinv2-tagger-v3",
        f"--batch_size={batch_size}",
        f"--thresh={thresh}",
        "--character_threshold=0.85",
        "--onnx",
        "--caption_extension=.txt"
    ]
    subprocess.run(cmd, check=True)
    print(f"[+] Tagging complete.")


def clean_captions(concept: str, repeats: int, trigger: str, gender: str = "1girl"):
    image_dir = get_dataset_dir(concept, repeats)
    txt_files = sorted(glob.glob(os.path.join(image_dir, "*.txt")))
    print(f"[*] Cleaning and decoupling captions for {len(txt_files)} files in {image_dir}...")
    
    for tf in txt_files:
        with open(tf, "r", encoding="utf-8") as f:
            content = f.read().strip()
        
        raw_tags = [t.strip().lower() for t in content.split(",") if t.strip()]
        kept = []
        for t in raw_tags:
            t_clean = t.replace(" ", "_")
            if t_clean in {trigger, gender, "solo"}:
                continue
            if t_clean in DEFAULT_EXCLUDE_TAGS or t in DEFAULT_EXCLUDE_TAGS:
                continue
            if (t_clean.endswith("_hair") or t_clean.endswith("_eyes")) and t_clean not in {"brushing_hair"}:
                continue
            kept.append(t_clean)
            
        final_tokens = [trigger]
        if gender:
            final_tokens.append(gender)
        final_tokens.append("solo")
        
        seen = set(final_tokens)
        for t in kept:
            if t not in seen:
                seen.add(t)
                final_tokens.append(t)
                
        caption_str = ", ".join(final_tokens)
        with open(tf, "w", encoding="utf-8") as f:
            f.write(caption_str + "\n")
            
    print(f"[+] All {len(txt_files)} captions cleaned and decoupled.")


def create_dataset_toml(concept: str, repeats: int):
    data_root = os.path.join(WORKSPACE_DIR, f"data_root_{concept}")
    os.makedirs(data_root, exist_ok=True)
    toml_path = os.path.join(data_root, "dataset.toml")
    image_dir = get_dataset_dir(concept, repeats)
    
    content = f"""[general]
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
  image_dir = "{image_dir}"
  num_repeats = {repeats}
"""
    with open(toml_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"[+] Wrote {toml_path}")
    return toml_path


def create_job_json(concept: str, repeats: int, epochs: int, total_images: int = 0) -> str:
    data_root = os.path.join(WORKSPACE_DIR, f"data_root_{concept}")
    dataset_toml = os.path.join(data_root, "dataset.toml")
    output_dir = os.path.join(WORKSPACE_DIR, "output_lora", f"{concept}_{epochs}ep")
    os.makedirs(output_dir, exist_ok=True)
    
    if total_images <= 0:
        image_dir = get_dataset_dir(concept, repeats)
        total_images = len(glob.glob(os.path.join(image_dir, "*.txt")))
    
    total_steps = total_images * repeats * epochs
    job_id = f"{concept}-{epochs}ep-{total_steps}s"
    job_path = os.path.join(WORKSPACE_DIR, f"{concept}_{epochs}ep_job.json")
    
    job_data = {
        "schema_version": 1,
        "job_id": job_id,
        "priority": 10,
        "engine_policy": "allow_build",
        "trainer_argv": [
            f"--pretrained_model_name_or_path={BASE_DIT}",
            f"--dataset_config={dataset_toml}",
            f"--output_dir={output_dir}",
            f"--output_name={concept}_lora",
            "--network_module=networks.lora_anima",
            "--network_dim=16",
            "--network_alpha=16.0",
            "--network_train_unet_only",
            "--selective_checkpointing=count",
            "--checkpoint_blocks=1",
            "--compile",
            "--compile_mode=default",
            "--compile_cache_size_limit=32",
            "--fused_lora",
            "--fused_mlp",
            "--fused_mlp_storage=fp8",
            "--fused_mlp_fp8_backend=triton",
            "--fused_mlp_fp8_direct_backward",
            "--attn_mode=torch",
            "--optimizer_type=Prodigy",
            "--learning_rate=1.0",
            "--lr_scheduler=cosine",
            "--lr_warmup_steps=10",
            "--optimizer_args", "weight_decay=0.01", "decouple=True", "use_bias_correction=True", "d_coef=1.0",
            f"--max_train_epochs={epochs}",
            "--save_every_n_epochs=2",
            "--mixed_precision=bf16",
            "--save_precision=bf16",
            "--seed=2026",
            "--cache_latents",
            "--persistent_data_loader_workers",
            "--max_data_loader_n_workers=4",
            f"--vae={QWEN_VAE}",
            "--qwen_image_vae_2d",
            f"--qwen3={QWEN3_ENCODER}",
            "--caption_extension=.txt",
            "--caption_tag_dropout_rate=0.3",
            "--caption_dropout_rate=0.05",
            "--shuffle_caption",
            "--keep_tokens=1",
            "--persistent_session"
        ],
        "metadata": {
            "engine_config": {
                "trainer": "anima",
                "model": BASE_DIT,
                "network_dim": 16,
                "mixed_precision": "bf16",
                "compile": True,
                "compile_mode": "default",
                "fused_lora": True,
                "fused_mlp": True,
                "fused_mlp_storage": "fp8",
                "fused_mlp_fp8_backend": "triton",
                "fused_mlp_fp8_direct_backward": True,
                "checkpoint_blocks": 1
            }
        }
    }
    
    with open(job_path, "w", encoding="utf-8") as f:
        json.dump(job_data, f, indent=2)
    print(f"[+] Wrote {job_path} (Job ID: {job_id}, total steps: {total_steps})")
    return job_path, job_id


def submit_job(job_path: str):
    env = os.environ.copy()
    env["PYTHONPATH"] = FASTPATH_RECIPE_DIR
    cmd = [
        PYTHON_BIN, "-m", "runtime",
        f"--database={DB_PATH}",
        "submit", job_path, "--preflight"
    ]
    print(f"[*] Submitting job {job_path} to fastpath daemon...")
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=WORKSPACE_DIR, env=env)
    print(res.stdout)
    if res.returncode != 0:
        print(f"[-] Submission failed: {res.stderr}")
        sys.exit(res.returncode)
    print(f"[+] Job submitted successfully!")


def precache_local(job_path: str, te_variants: int = 16, update_job: bool = True) -> str:
    """Encode VAE latents + Qwen3 TE outputs locally so remote runs can use --skip_vae --skip_text_encoder.

    Uses the job's own trainer_argv (same dataset config / caption options / bucket settings), so cache keys match
    exactly what the trainer will look up. Caption shuffle + tag dropout are preserved via N cached caption variants.
    """
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)
    base_argv = [a for a in job["trainer_argv"] if a not in PRECACHE_FLAGS]
    cmd = [PYTHON_BIN, PRECACHE_SCRIPT, *base_argv, f"--te_variants={te_variants}"]
    env = os.environ.copy()
    env["PYTHONPATH"] = SD_SCRIPTS_DIR
    print(f"[*] Pre-caching latents + Qwen3 outputs locally for {job['job_id']} ({te_variants} caption variants)...")
    t0 = time.time()
    res = subprocess.run(cmd, cwd=SD_SCRIPTS_DIR, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"anima_precache.py failed with exit code {res.returncode}")

    dataset_cfg = next((a.split("=", 1)[1] for a in base_argv if a.startswith("--dataset_config=")), None)
    if dataset_cfg:
        data_root = os.path.dirname(dataset_cfg)
        lat = glob.glob(os.path.join(data_root, "**", "*_anima.npz"), recursive=True)
        te = glob.glob(os.path.join(data_root, "**", "*_anima_te.npz"), recursive=True)
        size_mb = sum(os.path.getsize(p) for p in lat + te) / 1e6
        print(f"[+] Pre-cache ready in {time.time() - t0:.0f}s: {len(lat)} latent + {len(te)} TE files ({size_mb:.1f} MB)")

    if update_job:
        argv = list(job["trainer_argv"])
        for flag in PRECACHE_FLAGS:
            if flag not in argv:
                argv.append(flag)
        job["trainer_argv"] = argv
        with open(job_path, "w", encoding="utf-8") as f:
            json.dump(job, f, indent=2)
        print(f"[+] Job {job_path} now uses {' '.join(PRECACHE_FLAGS)} (remote skips VAE + Qwen3 download/load)")
    return job_path


def _job_flags(job: dict) -> set:
    return {a.split("=", 1)[0] for a in job.get("trainer_argv", []) if a.startswith("--")}


def watch_and_convert(job_id: str, concept: str, epochs: int):
    env = os.environ.copy()
    env["PYTHONPATH"] = FASTPATH_RECIPE_DIR
    out_dir = os.path.join(WORKSPACE_DIR, "output_lora", f"{concept}_{epochs}ep")
    
    print(f"[*] Polling daemon status for {job_id}...")
    while True:
        res = subprocess.run([PYTHON_BIN, "-m", "runtime", f"--database={DB_PATH}", "status", job_id],
                             capture_output=True, text=True, cwd=WORKSPACE_DIR, env=env)
        status_line = res.stdout.strip()
        print(f"[{time.strftime('%H:%M:%S')}] Status: {status_line}")
        
        if "succeeded" in status_line:
            print("[+] Job succeeded! Starting ComfyUI checkpoint conversions...")
            ckpts = sorted(glob.glob(os.path.join(out_dir, "*.safetensors")))
            ckpts = [c for c in ckpts if not c.endswith("_comfy.safetensors")]
            
            for c in ckpts:
                fname = os.path.basename(c)
                if "00000" in fname or "epoch" in fname:
                    m = re.search(r"(?:epoch-?0*|00000)(\d+)", fname)
                    ep = int(m.group(1)) if m else "x"
                    dest_name = f"{concept}_ep{ep}_comfy.safetensors"
                else:
                    dest_name = f"{concept}_final_comfy.safetensors"
                
                dst = os.path.join(COMFY_LORA_DIR, dest_name)
                print(f"[*] Converting {fname} -> {dest_name}...")
                subprocess.run([PYTHON_BIN, CONVERT_SCRIPT, c, dst], check=True)
                os.chmod(dst, 0o664)
                print(f"[+] Ready: {dst}")
                
            print("[+] All checkpoints converted with chmod 664. ComfyUI ready!")
            break
        elif "failed" in status_line or "cancelled" in status_line:
            print(f"[-] Job terminated abnormally: {status_line}")
            break
        time.sleep(15)


def _remote_manifest_path(job_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", job_id):
        raise ValueError("job-id may contain only letters, digits, dot, underscore, and hyphen")
    root = os.environ.get("ANIMA_REMOTE_RUNS", os.path.join(WORKSPACE_DIR, "remote_runs"))
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, f"{job_id}.json")


def _save_remote_manifest(path: str, manifest: dict):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _vast(args: list[str], *, json_output=False):
    # Vast reads its API key from ~/.config/vastai/vast_api_key when no explicit
    # environment key is set. Put --raw in the global-option position so callers
    # can parse the current CLI's JSON responses without scraping human output.
    command = ["vastai"] + (["--raw"] if json_output else []) + args
    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    if result.returncode:
        raise RuntimeError(f"Vast command failed ({result.returncode}): {result.stderr.strip()}")
    output = result.stdout.strip()
    if json_output:
        try:
            return json.loads(output)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"Vast returned invalid JSON: {output[:300]}") from error
    return output


def _load_job_inputs(job_path: str):
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)
    if not isinstance(job.get("job_id"), str) or not isinstance(job.get("trainer_argv"), list):
        raise ValueError("job JSON must contain job_id and trainer_argv")
    errors = subprocess.run(
        [PYTHON_BIN, "-c", "import json,sys; sys.path.insert(0, sys.argv[1]); from runtime.preflight import validate_input_paths; e=validate_input_paths(json.load(open(sys.argv[2]))['trainer_argv']); print('\\n'.join(e)); sys.exit(bool(e))", FASTPATH_RECIPE_DIR, job_path],
        capture_output=True, text=True, cwd=WORKSPACE_DIR,
    )
    if errors.returncode:
        raise ValueError(f"job input preflight failed: {errors.stdout.strip() or errors.stderr.strip()}")
    return job


def find_pareto_optimal_offers(gpu_name: str = "RTX_5060_Ti", max_dph: float = 0.25, max_bw_cost: float = 0.005) -> list[dict]:
    """Find Pareto-optimal Vast.ai offers balancing price ($/hr) and internet download speed (Mbps).
    
    Filters out offers with:
    - Low reliability (< 0.95)
    - Low PCIe bandwidth (< 6.0 GB/s)
    - Obsolete driver / CUDA (< 13.0)
    - High bandwidth cost (> max_bw_cost, default 0.005 = ~$5/TB)
    
    A candidate A dominates B if:
      price(A) <= price(B) AND speed(A) >= speed(B) with at least one strictly better.
    
    Pareto frontier offers are ranked by Pareto utility score:
      Score = speed_mbps - 2500.0 * dph_total
      (meaning $0.04/hr price difference is equivalent to 100 Mbps download speed).
    """
    cmd = [
        "vastai", "search", "offers",
        f"gpu_name={gpu_name} rented=False num_gpus=1 dph<{max_dph} inet_down_cost<={max_bw_cost}",
        "-o", "dph", "--raw"
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"vastai search offers failed: {res.stderr}")
    try:
        offers = json.loads(res.stdout)
    except Exception as e:
        raise RuntimeError(f"Failed to parse vastai search results: {e}")
        
    candidates = []
    for o in offers:
        if o.get("reliability", 0) < 0.95:
            continue
        if o.get("pcie_bw", 0) < 6.0:
            continue
        if o.get("cuda_max_good", 0) < 13.0:
            continue
        candidates.append(o)
        
    pareto_frontier = []
    for c in candidates:
        dph_c = c.get("dph_total", 999.0)
        speed_c = c.get("inet_down", 0.0)
        dominated = False
        for other in candidates:
            if other["id"] == c["id"]:
                continue
            dph_o = other.get("dph_total", 999.0)
            speed_o = other.get("inet_down", 0.0)
            if dph_o <= dph_c and speed_o >= speed_c and (dph_o < dph_c or speed_o > speed_c):
                dominated = True
                break
        if not dominated:
            pareto_frontier.append(c)
            
    pareto_frontier.sort(key=lambda o: o.get("inet_down", 0.0) - 2500.0 * o.get("dph_total", 0.0), reverse=True)
    return pareto_frontier


def print_pareto_offers(gpu_name: str = "RTX_5060_Ti", max_dph: float = 0.25):
    offers = find_pareto_optimal_offers(gpu_name=gpu_name, max_dph=max_dph)
    if not offers:
        print(f"[-] No Pareto-optimal offers found for {gpu_name}.")
        return
    print(f"\n[+] Found {len(offers)} Pareto-optimal offers on the frontier for {gpu_name}:")
    print(f"{'#':<3} {'Offer ID':<10} {'Price ($/hr)':<14} {'Inet Down':<14} {'PCIe BW':<10} {'CUDA':<6} {'BW Cost/TB':<12} {'Location':<18} {'Score':<8}")
    print("-" * 95)
    for idx, o in enumerate(offers):
        oid = o["id"]
        dph = o.get("dph_total", 0.0)
        speed = o.get("inet_down", 0.0)
        pcie = o.get("pcie_bw", 0.0)
        cuda = o.get("cuda_max_good", 0.0)
        cost = o.get("inet_down_cost", 0.0) * 1024
        loc = o.get("geolocation", "Unknown")[:16]
        score = speed - 2500.0 * dph
        print(f"#{idx+1:<2} {oid:<10} ${dph:<13.4f} {speed:<10.1f} Mbps {pcie:<6.1f} GB/s {cuda:<6.1f} ${cost:<10.2f} {loc:<18} {score:<8.1f}")
    print()


def _get_ssh_key_paths() -> tuple[str, str]:
    """Return (private_key, public_key) path, checking ed25519 then rsa."""
    for name in ("id_ed25519", "id_rsa"):
        priv = os.path.expanduser(f"~/.ssh/{name}")
        pub = os.path.expanduser(f"~/.ssh/{name}.pub")
        if os.path.exists(priv) and os.path.exists(pub):
            return priv, pub
    raise FileNotFoundError("No SSH key found in ~/.ssh/ (expected id_ed25519 or id_rsa)")


def _get_instance_info(instance_id: int) -> dict:
    return _vast(["show", "instance", str(instance_id)], json_output=True)


def wait_for_instance(instance_id: int, timeout_sec: int = 1200, poll_sec: int = 10) -> dict:
    """Poll until instance is running and confirmed accessible via SSH."""
    print(f"[*] Waiting for Vast instance {instance_id} to be running and SSH reachable...")
    deadline = time.time() + timeout_sec
    priv_key, _ = _get_ssh_key_paths()
    while time.time() < deadline:
        info = _get_instance_info(instance_id)
        status = info.get("actual_status")
        ssh_host = info.get("ssh_host")
        ssh_port = info.get("ssh_port")
        print(f"[{time.strftime('%H:%M:%S')}] Instance {instance_id}: status={status}, ssh={ssh_host}:{ssh_port}")
        if status == "running" and ssh_host and ssh_port:
            test_cmd = [
                "ssh", "-p", str(ssh_port),
                "-i", priv_key,
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-o", "ConnectTimeout=5",
                f"root@{ssh_host}", "echo ssh_ready"
            ]
            res = subprocess.run(test_cmd, capture_output=True, text=True)
            if res.returncode == 0 and "ssh_ready" in res.stdout:
                print(f"[+] Instance {instance_id} is running and verified accessible via SSH!")
                return info
        elif status in ("offline", "stopped"):
            raise RuntimeError(f"Instance {instance_id} entered abnormal status: {status}")
        time.sleep(poll_sec)
    raise TimeoutError(f"Timed out waiting for instance {instance_id} to become ready after {timeout_sec}s")


def remote_ssh(instance_id: int, command: str, stream: bool = True) -> tuple[int, str, str]:
    """Execute a shell command on the remote instance over SSH."""
    info = _get_instance_info(instance_id)
    ssh_host = info.get("ssh_host")
    ssh_port = info.get("ssh_port")
    if not ssh_host or not ssh_port:
        raise ValueError(f"Instance {instance_id} does not have ssh_host/ssh_port populated yet")
    priv_key, _ = _get_ssh_key_paths()
    cmd = [
        "ssh", "-p", str(ssh_port),
        "-i", priv_key,
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        f"root@{ssh_host}", command
    ]
    if stream:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out_lines = []
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            out_lines.append(line)
        p.wait()
        return p.returncode, "".join(out_lines), ""
    else:
        res = subprocess.run(cmd, capture_output=True, text=True)
        return res.returncode, res.stdout, res.stderr


def remote_sync_to(instance_id: int, local_src: str, remote_dst: str, excludes: list[str] = None):
    """Sync local directory or file to the remote instance via rsync over SSH."""
    info = _get_instance_info(instance_id)
    ssh_host = info.get("ssh_host")
    ssh_port = info.get("ssh_port")
    if not ssh_host or not ssh_port:
        raise ValueError(f"Instance {instance_id} does not have ssh_host/ssh_port populated yet")
    priv_key, _ = _get_ssh_key_paths()
    ssh_opt = f"ssh -p {ssh_port} -i {priv_key} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"
    cmd = ["rsync", "-avz", "--partial", "--progress", "-e", ssh_opt]
    if excludes:
        for ex in excludes:
            cmd.extend(["--exclude", ex])
    cmd.extend([local_src, f"root@{ssh_host}:{remote_dst}"])
    print(f"[*] rsync: {local_src} -> root@{ssh_host}:{remote_dst}")
    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"rsync to instance failed with returncode {res.returncode}")
    print(f"[+] Sync to instance complete.")


def remote_sync_from(instance_id: int, remote_src: str, local_dst: str, excludes: list[str] | None = None):
    """Sync remote files or directory back to local via rsync over SSH."""
    info = _get_instance_info(instance_id)
    ssh_host = info.get("ssh_host")
    ssh_port = info.get("ssh_port")
    if not ssh_host or not ssh_port:
        raise ValueError(f"Instance {instance_id} does not have ssh_host/ssh_port populated yet")
    priv_key, _ = _get_ssh_key_paths()
    os.makedirs(local_dst, exist_ok=True)
    ssh_opt = f"ssh -p {ssh_port} -i {priv_key} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"
    cmd = ["rsync", "-avz", "--partial", "--progress"]
    if excludes:
        for ex in excludes:
            cmd.extend(["--exclude", ex])
    cmd.extend(["-e", ssh_opt, f"root@{ssh_host}:{remote_src}", local_dst])
    print(f"[*] rsync: root@{ssh_host}:{remote_src} -> {local_dst}")
    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"rsync from instance failed with returncode {res.returncode}")
    print(f"[+] Sync from instance complete.")


def remote_provision(instance_id: int, job_path: str, sync_cache: bool = True):
    """Set up remote environment, symlink paths, and sync code, datasets, and models."""
    job = _load_job_inputs(job_path)
    job_id = job["job_id"]
    
    # Wait for SSH readiness
    wait_for_instance(instance_id)
    
    print("[*] Setting up directory structure and path compatibility symlinks on remote instance...")
    setup_cmd = (
        "mkdir -p /workspace/finetune-anima/models "
        "/workspace/finetune-anima/output_lora "
        "/workspace/models/text_encoders "
        "/workspace/ComfyUI/models/diffusion_models "
        "/workspace/ComfyUI/models/vae "
        "/workspace/.cache/torchinductor "
        "/workspace/.cache/triton "
        "/mnt/data /home/kuroko/ComfyUI/models\n"
        "ln -sfn /workspace/finetune-anima /mnt/data/finetune-anima\n"
        "ln -sfn /workspace/models /mnt/data/models\n"
        "ln -sfn /workspace/ComfyUI /home/kuroko/ComfyUI\n"
        "command -v rsync >/dev/null 2>&1 || (apt-get update && apt-get install -y rsync)\n"
    )
    remote_ssh(instance_id, setup_cmd, stream=True)
    
    print("[*] Syncing sd-scripts to remote...")
    remote_sync_to(instance_id, f"{SD_SCRIPTS_DIR}/", "/workspace/finetune-anima/sd-scripts/",
                   excludes=[".git", "__pycache__", "*.pyc"])
    
    _, baked_out, _ = remote_ssh(instance_id, "test -f /opt/anima-fastpath/READY && echo BAKED_IMAGE || echo PLAIN_IMAGE", stream=False)
    if "BAKED_IMAGE" in baked_out:
        print("[+] Pre-baked anima-fastpath image detected: skipping pip install.")
    else:
        print("[*] Ensuring required python packages on remote...")
        pip_cmd = "pip install -q torchvision opencv-python-headless ftfy sentencepiece accelerate transformers diffusers prodigyopt toml voluptuous einops rich safetensors imagesize bitsandbytes huggingface_hub"
        remote_ssh(instance_id, pip_cmd, stream=True)
    
    print("[*] Syncing job JSON to remote...")
    remote_sync_to(instance_id, job_path, f"/workspace/finetune-anima/{os.path.basename(job_path)}")
    
    # Locate dataset config
    dataset_cfg = None
    for arg in job["trainer_argv"]:
        if arg.startswith("--dataset_config="):
            dataset_cfg = arg.split("=", 1)[1]
            break
    if dataset_cfg and os.path.exists(dataset_cfg):
        cfg_dir = os.path.dirname(dataset_cfg)
        concept_dir_name = os.path.basename(cfg_dir)
        print(f"[*] Syncing dataset {cfg_dir} -> /workspace/finetune-anima/{concept_dir_name}/...")
        remote_sync_to(instance_id, f"{cfg_dir}/", f"/workspace/finetune-anima/{concept_dir_name}/")
        
    # Check if models exist on remote
    skip_vae = "--skip_vae" in job.get("trainer_argv", [])
    skip_te = "--skip_text_encoder" in job.get("trainer_argv", [])

    required_models = [BASE_DIT]
    if not skip_te:
        required_models.append(QWEN3_ENCODER)
    if not skip_vae:
        required_models.append(QWEN_VAE)

    check_models = " && ".join(f"test -f {m}" for m in required_models) + " && echo models_present || echo models_missing"
    _, out, _ = remote_ssh(instance_id, check_models, stream=False)
    if "models_missing" in out:
        print(f"[*] Required base models missing on remote (skip_vae={skip_vae}, skip_te={skip_te}). Downloading from HuggingFace CDN...")
        dirs_to_make = " ".join(f"$(dirname {m})" for m in required_models)
        remote_ssh(instance_id, f"mkdir -p {dirs_to_make}", stream=False)
        dl_cmds = [
            f"test -f {BASE_DIT} || wget -q --show-progress -c https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-base-v1.0.safetensors -O {BASE_DIT}"
        ]
        if not skip_te:
            dl_cmds.append(
                f"test -f {QWEN3_ENCODER} || wget -q --show-progress -c https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/text_encoders/qwen_3_06b_base.safetensors -O {QWEN3_ENCODER}"
            )
        if not skip_vae:
            dl_cmds.append(
                f"test -f {QWEN_VAE} || wget -q --show-progress -c https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors -O {QWEN_VAE}"
            )
        dl_cmd = "\n".join(dl_cmds) + "\n"
        ret, _, _ = remote_ssh(instance_id, dl_cmd, stream=True)
        if ret != 0:
            print("[!] Hugging Face download failed; falling back to local rsync...")
            for m in required_models:
                remote_sync_to(instance_id, m, m)
        else:
            print("[+] Base models downloaded successfully on remote instance.")
    else:
        print(f"[+] Required base models already present on remote instance (skip_vae={skip_vae}, skip_te={skip_te}).")

    if sync_cache:
        # Check if pre-compiled cache exists on Hugging Face (zero local ISP upload)
        hf_cache_url = "https://huggingface.co/ruwwww/diffusion_loras/resolve/main/anima/cache_5060ti/anima_cache.tar.gz"
        print("[*] Checking for pre-compiled cache on Hugging Face...")
        dl_hf = (
            f"wget -q --spider {hf_cache_url} && "
            f"mkdir -p /workspace/.cache && "
            f"wget -q --show-progress -c {hf_cache_url} -O /tmp/anima_cache.tar.gz && "
            f"tar -xzf /tmp/anima_cache.tar.gz -C /workspace/.cache/ && "
            f"rm /tmp/anima_cache.tar.gz && echo HF_CACHE_RESTORED || echo HF_CACHE_NOT_FOUND"
        )
        _, hf_out, _ = remote_ssh(instance_id, dl_hf, stream=False)
        if "HF_CACHE_RESTORED" in hf_out:
            print("[+] Successfully restored pre-compiled Inductor/Triton cache from Hugging Face (0 KB ISP upload)!")
        else:
            print("[*] HF cache not found yet. Falling back to local cache stream if available...")
            local_inductor = "/tmp/torchinductor_kuroko"
            local_triton = os.path.expanduser("~/.triton/cache")
            info = _get_instance_info(instance_id)
            ssh_host = info.get("ssh_host")
            ssh_port = info.get("ssh_port")
            priv_key, _ = _get_ssh_key_paths()
            ssh_cmd = f"ssh -p {ssh_port} -i {priv_key} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@{ssh_host}"

            if os.path.exists(local_inductor):
                print(f"[*] Fast tar streaming TorchInductor cache ({local_inductor}) to remote...")
                remote_ssh(instance_id, "mkdir -p /workspace/.cache/torchinductor", stream=False)
                pipe_cmd = f"tar -czf - -C {local_inductor} . | {ssh_cmd} 'tar -xzf - -C /workspace/.cache/torchinductor'"
                res = subprocess.run(pipe_cmd, shell=True)
                if res.returncode == 0:
                    print("[+] TorchInductor cache streamed successfully.")
                else:
                    print(f"[!] Warning: TorchInductor streaming exited with {res.returncode}")

            if os.path.exists(local_triton):
                print(f"[*] Fast tar streaming Triton cache ({local_triton}) to remote...")
                remote_ssh(instance_id, "mkdir -p /workspace/.cache/triton", stream=False)
                pipe_cmd = f"tar -czf - -C {local_triton} . | {ssh_cmd} 'tar -xzf - -C /workspace/.cache/triton'"
                res = subprocess.run(pipe_cmd, shell=True)
                if res.returncode == 0:
                    print("[+] Triton cache streamed successfully.")
                else:
                    print(f"[!] Warning: Triton streaming exited with {res.returncode}")
        
    print("[+] Remote provisioning complete!")


def _convert_single_checkpoint(src_path: str, concept: str):
    """Convert a single sd-scripts LoRA safetensors to ComfyUI format with chmod 664."""
    if not os.path.exists(src_path) or src_path.endswith("_comfy.safetensors"):
        return
    fname = os.path.basename(src_path)
    if "00000" in fname or "epoch" in fname:
        m = re.search(r"(?:epoch-?0*|00000)(\d+)", fname)
        ep = int(m.group(1)) if m else "x"
        dest_name = f"{concept}_ep{ep}_comfy.safetensors"
    else:
        dest_name = f"{concept}_final_comfy.safetensors"
    dst = os.path.join(COMFY_LORA_DIR, dest_name)
    try:
        print(f"[*] Converting {fname} -> {dest_name}...")
        subprocess.run([PYTHON_BIN, CONVERT_SCRIPT, src_path, dst], check=True, capture_output=True)
        os.chmod(dst, 0o664)
        print(f"[+] Converted for ComfyUI: {dst} (chmod 664)")
    except Exception as e:
        print(f"[!] Warning: conversion of {fname} failed: {e}")


def remote_train(instance_id: int, job_path: str, background: bool = False,
                 async_pull_concept: str | None = None, epochs: int | None = None):
    """Launch training on the remote instance, with optional background checkpoint sync."""
    job = _load_job_inputs(job_path)
    job_id = job["job_id"]
    
    train_script = "/mnt/data/finetune-anima/sd-scripts/anima_train_network.py"
    argv_str = " ".join(f"'{a}'" for a in job["trainer_argv"])
    log_file = f"/workspace/finetune-anima/train_{job_id}.log"
    env_vars = (
        "PYTHONPATH=/mnt/data/finetune-anima/sd-scripts "
        "TORCHINDUCTOR_CACHE_DIR=/workspace/.cache/torchinductor "
        "TRITON_CACHE_DIR=/workspace/.cache/triton"
    )
    run_cmd = f"bash -c 'set -o pipefail; {env_vars} python3 {train_script} {argv_str} 2>&1 | tee {log_file}'"
    
    print(f"[*] Starting remote training for {job_id} on instance {instance_id}...")
    if background:
        tmux_cmd = f"command -v tmux >/dev/null 2>&1 || (apt-get update && apt-get install -y tmux) && tmux new-session -d -s train_{job_id} '{run_cmd}'"
        remote_ssh(instance_id, tmux_cmd, stream=True)
        print(f"[+] Training running in remote tmux session `train_{job_id}`.")
        print(f"[*] Monitor logs: python anima_prep_train.py remote-ssh --instance-id {instance_id} --cmd 'tail -f {log_file}'")
        return

    # Start mid-training async checkpoint watcher thread if concept is specified
    stop_event = threading.Event()
    puller_thread = None
    if async_pull_concept and epochs:
        local_dir = os.path.join(WORKSPACE_DIR, "output_lora", f"{async_pull_concept}_{epochs}ep")
        os.makedirs(local_dir, exist_ok=True)
        def _puller():
            seen = set()
            while not stop_event.is_set():
                stop_event.wait(25)
                if stop_event.is_set():
                    break
                try:
                    rc, out, _ = remote_ssh(instance_id, f"ls -1 /workspace/finetune-anima/output_lora/{async_pull_concept}_{epochs}ep/*.safetensors 2>/dev/null", stream=False)
                    if rc == 0 and out.strip():
                        files = [f.strip() for f in out.strip().splitlines() if f.strip() and not f.endswith("_comfy.safetensors")]
                        for rf in files:
                            fname = os.path.basename(rf)
                            if fname not in seen:
                                ldest = os.path.join(local_dir, fname)
                                print(f"\n[Mid-Training Sync] New checkpoint detected on remote: {fname}. Pulling in background...")
                                remote_sync_from(instance_id, rf, ldest)
                                seen.add(fname)
                                _convert_single_checkpoint(ldest, async_pull_concept)
                except Exception:
                    pass

        puller_thread = threading.Thread(target=_puller, daemon=True)
        puller_thread.start()

    try:
        ret, _, _ = remote_ssh(instance_id, run_cmd, stream=True)
        if ret != 0:
            raise RuntimeError(f"Remote training failed with exit code {ret}")
        print(f"[+] Remote training finished successfully!")
        
        # Automatically pack and upload warm compile cache to Hugging Face
        try:
            remote_upload_cache_to_hf(instance_id)
        except Exception as e:
            print(f"[!] Warning: HF cache upload failed: {e}")
    finally:
        stop_event.set()
        if puller_thread:
            puller_thread.join(timeout=5)


def remote_upload_cache_to_hf(instance_id: int):
    token_file = os.path.expanduser("~/.cache/huggingface/token")
    if not os.path.exists(token_file):
        return
    with open(token_file) as f:
        token = f.read().strip()
    if not token:
        return
    print("[*] Uploading warm Inductor & Triton cache from remote instance to Hugging Face...")
    up_cmd = (
        f"python3 -c \""
        f"import os, subprocess; "
        f"from huggingface_hub import HfApi; "
        f"archive = '/workspace/anima_cache.tar.gz'; "
        f"subprocess.run('tar -czf ' + archive + ' -C /workspace/.cache torchinductor triton', shell=True, check=True); "
        f"api = HfApi(token='{token}'); "
        f"api.upload_file(path_or_fileobj=archive, path_in_repo='anima/cache_5060ti/anima_cache.tar.gz', repo_id='ruwwww/diffusion_loras', repo_type='model'); "
        f"print('[+] Warm compile cache successfully published to Hugging Face!');"
        f"\""
    )
    remote_ssh(instance_id, up_cmd, stream=True)


def remote_pull_checkpoints(instance_id: int, concept: str, epochs: int, convert: bool = True):
    """Pull trained checkpoints from remote instance and optionally convert to ComfyUI format."""
    remote_out_dir = f"/workspace/finetune-anima/output_lora/{concept}_{epochs}ep/"
    local_out_dir = os.path.join(WORKSPACE_DIR, "output_lora", f"{concept}_{epochs}ep")
    os.makedirs(local_out_dir, exist_ok=True)
    
    print(f"[*] Pulling checkpoints from instance {instance_id}...")
    remote_sync_from(instance_id, remote_out_dir, local_out_dir, excludes=["*-state", "*-state/**"])
    
    if convert:
        print("[*] Converting pulled checkpoints to ComfyUI format...")
        ckpts = sorted(glob.glob(os.path.join(local_out_dir, "*.safetensors")))
        ckpts = [c for c in ckpts if not c.endswith("_comfy.safetensors")]
        for c in ckpts:
            _convert_single_checkpoint(c, concept)
        print("[+] All checkpoints converted and ready for ComfyUI inference!")


def remote_destroy(instance_id: int):
    """Destroy Vast instance to prevent idle rental charges."""
    print(f"[*] Destroying Vast instance {instance_id}...")
    _vast(["destroy", "instance", str(instance_id), "-y"])
    print(f"[+] Instance {instance_id} destroyed.")


def remote_stop(instance_id: int):
    """Stop Vast instance to preserve disk/cache while setting GPU cost to $0."""
    print(f"[*] Stopping Vast instance {instance_id} (GPU cost becomes $0, disk cache preserved)...")
    _vast(["stop", "instance", str(instance_id)])
    print(f"[+] Instance {instance_id} stopped.")


def remote_start(instance_id: int):
    """Start previously stopped Vast instance."""
    print(f"[*] Starting Vast instance {instance_id}...")
    _vast(["start", "instance", str(instance_id)])
    wait_for_instance(instance_id)
    print(f"[+] Instance {instance_id} is running and ready for training!")


def remote_run(job_path: str, rental_type: str, bucket_prefix: str, offer_id: int,
               image: str, disk_gb: int, max_bid: float | None, checkpoint_steps: int,
               max_retries: int) -> dict:
    """Provision a Vast instance for a prepared job and persist a resumable run record."""
    key_file = os.path.expanduser("~/.config/vastai/vast_api_key")
    if not os.environ.get("VAST_API_KEY") and not os.path.isfile(key_file):
        raise ValueError("Configure Vast with `vastai set api-key` or set VAST_API_KEY")
    if bucket_prefix != "direct" and not bucket_prefix.startswith("s3://"):
        raise ValueError("--storage-prefix must be 'direct' or an s3:// URI")
    if rental_type == "interruptible" and max_bid is None:
        raise ValueError("--max-bid is required for interruptible rentals")
    if checkpoint_steps <= 0 or max_retries < 0 or disk_gb <= 0:
        raise ValueError("checkpoint steps and disk size must be positive; retry count cannot be negative")
        
    job = _load_job_inputs(job_path)
    argv = [a for a in job["trainer_argv"] if a != "--save_state"]
    for prefix in ("--save_every_n_steps=", "--save_every_n_steps"):
        argv = [a for a in argv if not a.startswith(prefix)]
    argv.append(f"--save_every_n_steps={checkpoint_steps}")
    if "--attn_mode=torch" not in argv:
        argv = [a for a in argv if not a.startswith("--attn_mode=")]
        argv.append("--attn_mode=torch")
    job["trainer_argv"] = argv
    
    run_path = _remote_manifest_path(job["job_id"])
    run = {
        "job_id": job["job_id"], "job_file": os.path.abspath(job_path),
        "rental_type": rental_type, "storage_prefix": bucket_prefix.rstrip("/"),
        "offer_id": offer_id, "instance_id": None, "status": "provisioning",
        "attempt": 0, "max_retries": max_retries, "created_at": datetime.now(timezone.utc).isoformat(),
        "trainer_argv": argv
    }
    _save_remote_manifest(run_path, run)
    
    # Auto-inject SSH public key in onstart command so direct SSH access works cleanly
    _, pub_path = _get_ssh_key_paths()
    with open(pub_path, "r", encoding="utf-8") as f:
        pub_content = f.read().strip()
    onstart = f"mkdir -p /root/.ssh && echo '{pub_content}' >> /root/.ssh/authorized_keys && chmod 700 /root/.ssh && chmod 600 /root/.ssh/authorized_keys"
    
    create = [
        "create", "instance", str(offer_id),
        "--image", image,
        "--disk", str(disk_gb),
        "--ssh", "--direct",
        "--onstart-cmd", onstart
    ]
    if rental_type == "interruptible":
        create.extend(["--bid_price", str(max_bid)])
    elif rental_type != "on-demand":
        raise ValueError("rental type must be on-demand or interruptible")
        
    instance_response = _vast(create, json_output=True)
    instance_id = instance_response.get("new_contract") if isinstance(instance_response, dict) else None
    if instance_id is None:
        raise RuntimeError(f"Vast create response did not include new_contract: {instance_response!r}")
    run["instance_id"] = int(instance_id)
    try:
        _vast(["attach", "ssh", str(instance_id), pub_path])
    except Exception as e:
        print(f"[!] Warning: vast attach ssh returned: {e}")
    run["status"] = "created"
    _save_remote_manifest(run_path, run)
    print(f"[+] Created Vast instance {run['instance_id']}; run record: {run_path}")
    return run


def remote_auto(job_path: str, rental_type: str, offer_id: int | None, image: str, disk_gb: int,
                concept: str, epochs: int, max_bid: float | None = None, checkpoint_steps: int = 200,
                max_retries: int = 5, finish_action: str = "stop"):
    """Execute complete autonomous Vast remote training pipeline with Pareto auto-selection & async sync."""
    if offer_id is None:
        print("[*] No offer ID specified. Searching for Pareto-optimal Vast.ai offers...")
        offers = find_pareto_optimal_offers()
        if not offers:
            raise RuntimeError("No Pareto-optimal RTX 5060 Ti offers found on Vast.ai meeting criteria.")
        best = offers[0]
        offer_id = best["id"]
        dph = best.get("dph_total", 0.0)
        speed = best.get("inet_down", 0.0)
        loc = best.get("geolocation", "Unknown")
        print(f"[+] Auto-selected top Pareto-optimal offer #{offer_id} (${dph:.4f}/hr, {speed:.1f} Mbps, Loc: {loc})")

    run = remote_run(job_path, rental_type, "direct", offer_id, image, disk_gb, max_bid,
                     checkpoint_steps, max_retries)
    instance_id = run["instance_id"]
    try:
        remote_provision(instance_id, job_path)
        remote_train(instance_id, job_path, background=False, async_pull_concept=concept, epochs=epochs)
        remote_pull_checkpoints(instance_id, concept, epochs, convert=True)
        print(f"[+] Autonomous remote training pipeline complete for {concept}!")
    finally:
        if finish_action == "destroy":
            remote_destroy(instance_id)
        elif finish_action == "stop":
            remote_stop(instance_id)
        else:
            print(f"[*] Instance {instance_id} retained running as requested.")


def remote_status(job_id: str):
    path = _remote_manifest_path(job_id)
    with open(path, encoding="utf-8") as f:
        run = json.load(f)
    print(json.dumps(run, indent=2))
    if run.get("instance_id"):
        instance = _vast(["show", "instance", str(run["instance_id"])], json_output=True)
        print(json.dumps(instance, indent=2))


def remote_cancel(job_id: str):
    path = _remote_manifest_path(job_id)
    with open(path, encoding="utf-8") as f:
        run = json.load(f)
    if run.get("instance_id"):
        _vast(["stop", "instance", str(run["instance_id"])])
        run["status"] = "stopped"
        _save_remote_manifest(path, run)
    print(f"Stopped remote run {job_id}")


def main():
    parser = argparse.ArgumentParser(description="Anima LoRA Preparation & Training Agent Helper")
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # export-ls
    p_exp = subparsers.add_parser("export-ls", help="Export images from Label Studio project")
    p_exp.add_argument("--project-id", type=int, required=True)
    p_exp.add_argument("--concept", type=str, required=True)
    p_exp.add_argument("--repeats", type=int, default=2)
    
    # tag
    p_tag = subparsers.add_parser("tag", help="Run WD14 ONNX tagging on GPU")
    p_tag.add_argument("--concept", type=str, required=True)
    p_tag.add_argument("--repeats", type=int, default=2)
    p_tag.add_argument("--batch-size", type=int, default=8)
    p_tag.add_argument("--thresh", type=float, default=0.35)
    
    # clean-captions
    p_clean = subparsers.add_parser("clean-captions", help="Clean & decouple caption tags")
    p_clean.add_argument("--concept", type=str, required=True)
    p_clean.add_argument("--repeats", type=int, default=2)
    p_clean.add_argument("--trigger", type=str, required=True)
    p_clean.add_argument("--gender", type=str, default="1girl")
    
    # create-job
    p_job = subparsers.add_parser("create-job", help="Generate dataset.toml and Job JSON")
    p_job.add_argument("--concept", type=str, required=True)
    p_job.add_argument("--repeats", type=int, default=2)
    p_job.add_argument("--epochs", type=int, default=10)
    
    # submit
    p_sub = subparsers.add_parser("submit", help="Submit Job JSON to daemon")
    p_sub.add_argument("--concept", type=str, required=True)
    p_sub.add_argument("--epochs", type=int, default=10)
    
    # watch
    p_wat = subparsers.add_parser("watch", help="Watch daemon job and convert checkpoints")
    p_wat.add_argument("--job-id", type=str, required=True)
    p_wat.add_argument("--concept", type=str, required=True)
    p_wat.add_argument("--epochs", type=int, default=10)
    
    # run-all
    p_all = subparsers.add_parser("run-all", help="Execute complete pipeline from Label Studio to ComfyUI")
    p_all.add_argument("--project-id", type=int, required=True)
    p_all.add_argument("--concept", type=str, required=True)
    p_all.add_argument("--trigger", type=str, required=True)
    p_all.add_argument("--repeats", type=int, default=2)
    p_all.add_argument("--epochs", type=int, default=10)
    p_all.add_argument("--gender", type=str, default="1girl")

    # Remote Vast provisioning
    p_remote = subparsers.add_parser("remote-run", help="Provision a Vast GPU for a prepared job")
    p_remote.add_argument("--job-file", required=True)
    p_remote.add_argument("--rental-type", choices=("on-demand", "interruptible"), required=True)
    p_remote.add_argument("--storage-prefix", default="direct", help="Storage mode: 'direct' (SSH/rsync) or an s3:// URI")
    p_remote.add_argument("--offer-id", type=int, required=True, help="Vast offer ID")
    p_remote.add_argument("--image", default=DEFAULT_REMOTE_IMAGE, help=f"Container image (default: {DEFAULT_REMOTE_IMAGE})")
    p_remote.add_argument("--disk-gb", type=int, required=True)
    p_remote.add_argument("--max-bid", type=float, default=None, help="Required for interruptible instances")
    p_remote.add_argument("--checkpoint-steps", type=int, default=200)
    p_remote.add_argument("--max-retries", type=int, default=5)

    p_remote_wait = subparsers.add_parser("remote-wait", help="Wait for instance to be running and SSH ready")
    p_remote_wait.add_argument("--instance-id", type=int, required=True)

    p_remote_prov = subparsers.add_parser("remote-provision", help="Sync code, dataset, and models to remote instance")
    p_remote_prov.add_argument("--instance-id", type=int, required=True)
    p_remote_prov.add_argument("--job-file", required=True)

    p_remote_train = subparsers.add_parser("remote-train", help="Launch training on remote instance")
    p_remote_train.add_argument("--instance-id", type=int, required=True)
    p_remote_train.add_argument("--job-file", required=True)
    p_remote_train.add_argument("--background", action="store_true", help="Run in remote tmux session")

    p_remote_pull = subparsers.add_parser("remote-pull", help="Pull checkpoints from remote and convert for ComfyUI")
    p_remote_pull.add_argument("--instance-id", type=int, required=True)
    p_remote_pull.add_argument("--concept", required=True)
    p_remote_pull.add_argument("--epochs", type=int, required=True)
    p_remote_pull.add_argument("--no-convert", action="store_true", help="Skip conversion to ComfyUI format")

    p_remote_destroy = subparsers.add_parser("remote-destroy", help="Destroy remote instance")
    p_remote_destroy.add_argument("--instance-id", type=int, required=True)

    p_remote_stop = subparsers.add_parser("remote-stop", help="Stop remote instance to preserve cache at $0 GPU cost")
    p_remote_stop.add_argument("--instance-id", type=int, required=True)

    p_remote_start = subparsers.add_parser("remote-start", help="Start stopped remote instance")
    p_remote_start.add_argument("--instance-id", type=int, required=True)

    p_remote_ssh = subparsers.add_parser("remote-ssh", help="Execute shell command on remote instance via SSH")
    p_remote_ssh.add_argument("--instance-id", type=int, required=True)
    p_remote_ssh.add_argument("--cmd", required=True, help="Command to run on instance")

    # Pre-cache local
    p_prec = subparsers.add_parser("precache-local", help="Pre-cache VAE latents and Qwen3 embeddings locally")
    p_prec.add_argument("--job-file", required=True, help="Path to Job JSON")
    p_prec.add_argument("--te-variants", type=int, default=16, help="Number of caption variants to pre-cache (default: 16)")
    p_prec.add_argument("--no-update-job", action="store_true", help="Do not inject --skip_vae and --skip_text_encoder into Job JSON")

    # Pareto offers finder
    p_find = subparsers.add_parser("find-offers", help="Search and rank Pareto-optimal Vast.ai offers")
    p_find.add_argument("--gpu-name", default="RTX_5060_Ti", help="GPU name to search (default: RTX_5060_Ti)")
    p_find.add_argument("--max-dph", type=float, default=0.25, help="Maximum price per hour (default: 0.25)")
    p_find.add_argument("--max-bw-cost", type=float, default=0.005, help="Maximum download bandwidth cost ($/GB, default: 0.005)")

    p_remote_auto = subparsers.add_parser("remote-auto", help="End-to-end autonomous remote training")
    p_remote_auto.add_argument("--job-file", required=True)
    p_remote_auto.add_argument("--concept", required=True)
    p_remote_auto.add_argument("--epochs", type=int, required=True)
    p_remote_auto.add_argument("--offer-id", type=int, default=None, help="Vast offer ID (omit to auto-pick Pareto-optimal offer)")
    p_remote_auto.add_argument("--image", default=DEFAULT_REMOTE_IMAGE, help=f"Container image (default: {DEFAULT_REMOTE_IMAGE})")
    p_remote_auto.add_argument("--disk-gb", type=int, default=30)
    p_remote_auto.add_argument("--rental-type", choices=("on-demand", "interruptible"), default="on-demand")
    p_remote_auto.add_argument("--max-bid", type=float, default=None)
    p_remote_auto.add_argument("--checkpoint-steps", type=int, default=200)
    p_remote_auto.add_argument("--finish-action", choices=("stop", "destroy", "keep"), default="stop",
                               help="Action on completion (default: stop to preserve disk & cache)")

    p_remote_status = subparsers.add_parser("remote-status", help="Show saved remote run state")
    p_remote_status.add_argument("--job-id", required=True)
    
    p_remote_cancel = subparsers.add_parser("remote-cancel", help="Stop the instance for a remote run")
    p_remote_cancel.add_argument("--job-id", required=True)
    
    args = parser.parse_args()
    
    if args.command == "export-ls":
        export_label_studio(args.project_id, args.concept, args.repeats)
    elif args.command == "tag":
        run_tagging(args.concept, args.repeats, args.batch_size, args.thresh)
    elif args.command == "clean-captions":
        clean_captions(args.concept, args.repeats, args.trigger, args.gender)
    elif args.command == "create-job":
        create_dataset_toml(args.concept, args.repeats)
        create_job_json(args.concept, args.repeats, args.epochs)
    elif args.command == "submit":
        job_path = os.path.join(WORKSPACE_DIR, f"{args.concept}_{args.epochs}ep_job.json")
        submit_job(job_path)
    elif args.command == "watch":
        watch_and_convert(args.job_id, args.concept, args.epochs)
    elif args.command == "run-all":
        count = export_label_studio(args.project_id, args.concept, args.repeats)
        run_tagging(args.concept, args.repeats)
        clean_captions(args.concept, args.repeats, args.trigger, args.gender)
        create_dataset_toml(args.concept, args.repeats)
        job_path, job_id = create_job_json(args.concept, args.repeats, args.epochs, total_images=count)
        submit_job(job_path)
        watch_and_convert(job_id, args.concept, args.epochs)
    elif args.command == "find-offers":
        print_pareto_offers(args.gpu_name, args.max_dph)
    elif args.command == "precache-local":
        precache_local(args.job_file, te_variants=args.te_variants, update_job=not args.no_update_job)
    elif args.command == "remote-run":
        remote_run(args.job_file, args.rental_type, args.storage_prefix, args.offer_id,
                   args.image, args.disk_gb, args.max_bid, args.checkpoint_steps,
                   args.max_retries)
    elif args.command == "remote-wait":
        wait_for_instance(args.instance_id)
    elif args.command == "remote-provision":
        remote_provision(args.instance_id, args.job_file)
    elif args.command == "remote-train":
        remote_train(args.instance_id, args.job_file, args.background)
    elif args.command == "remote-pull":
        remote_pull_checkpoints(args.instance_id, args.concept, args.epochs, convert=not args.no_convert)
    elif args.command == "remote-destroy":
        remote_destroy(args.instance_id)
    elif args.command == "remote-stop":
        remote_stop(args.instance_id)
    elif args.command == "remote-start":
        remote_start(args.instance_id)
    elif args.command == "remote-ssh":
        remote_ssh(args.instance_id, args.cmd, stream=True)
    elif args.command == "remote-auto":
        remote_auto(args.job_file, args.rental_type, args.offer_id, args.image, args.disk_gb,
                    args.concept, args.epochs, args.max_bid, args.checkpoint_steps,
                    finish_action=args.finish_action)
    elif args.command == "remote-status":
        remote_status(args.job_id)
    elif args.command == "remote-cancel":
        remote_cancel(args.job_id)


if __name__ == "__main__":
    main()
