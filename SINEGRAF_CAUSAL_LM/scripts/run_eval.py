# run_eval.py


import sys
import json
import os
from pathlib import Path
from subprocess import check_output, CalledProcessError


def _read_stdin_json():
    """
    stdin'den gelen metni JSON olarak parse etmeye çalış.
    Boşsa {} döndür.
    Hatalıysa None döndürür.
    """
    raw_payload = sys.stdin.read().strip()
    if not raw_payload:
        return {}
    try:
        return json.loads(raw_payload)
    except Exception:
        return None


def _write_tmp_prompt_file(prompt_text: str) -> Path:
    """
    Prompt'ı geçici bir txt dosyasına yaz.
    run_inference.py'de --prompt_file olarak kullanılacak.
    """
    tmp_path = Path("outputs/runs/eval_prompt.txt")
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path.write_text(prompt_text, encoding="utf-8")
    return tmp_path


def _env_or_error(var_name: str) -> str:
    """
    Ortam değişkenini oku. Yoksa "" döner.
    """
    return os.environ.get(var_name, "").strip()


def _build_inference_cmd(
    python_exec: str,
    ckpt_path: str,
    tok_path: str,
    prompt_file_path: Path,
    override_heads: str,
):
    """
    run_inference.py'yi çağırmak için komut dizisini hazırla.
    override_heads boş değilse --override_num_heads ekle.
    """
    cmd = [
        python_exec,
        "scripts/run_inference.py",
        "--checkpoint",
        ckpt_path,
        "--tokenizer",
        tok_path,
        "--prompt_file",
        str(prompt_file_path),
        "--max_new_tokens",
        "128",
        "--temperature",
        "1.0",
        "--top_k",
        "32",
        "--top_p",
        "0.9",
    ]
    if override_heads:
        cmd += ["--override_num_heads", override_heads]
    return cmd


def _run_subprocess(cmd_list):
    """
    Dış komutu (run_inference.py) çalıştırır.
    Başarıyla tamamlanırsa stdout'u döndürür.
    Hata olursa None ve hata detayı döner.
    """
    try:
        output_text = check_output(cmd_list, text=True)
        return output_text, None
    except CalledProcessError as e:
        detail_msg = e.stderr if hasattr(e, "stderr") else str(e)
        return None, detail_msg


def main():
    # -------------------------------------------------
    # 1) stdin'den JSON oku
    # -------------------------------------------------
    request_obj = _read_stdin_json()
    if request_obj is None:
        print(json.dumps({"error": "invalid_json"}))
        return

    prompt_val = request_obj.get("prompt", "")
    if not prompt_val:
        print(json.dumps({"error": "missing_prompt"}))
        return

    # -------------------------------------------------
    # 2) Prompt'ı geçici dosyaya dök
    # -------------------------------------------------
    tmp_file = _write_tmp_prompt_file(prompt_val)

    # -------------------------------------------------
    # 3) Ortam değişkenlerinden checkpoint/tokenizer yollarını al
    # -------------------------------------------------
    ckpt_env = _env_or_error("TRLLM_CKPT")
    tok_env = _env_or_error("TRLLM_TOK")
    override_heads_env = _env_or_error("TRLLM_OVERRIDE_HEADS")

    if not ckpt_env or not tok_env:
        print(
            json.dumps(
                {
                    "error": "missing_env",
                    "detail": "TRLLM_CKPT ve TRLLM_TOK env değişkenlerini ayarla.",
                },
                ensure_ascii=False,
            )
        )
        return

    # -------------------------------------------------
    # 4) run_inference.py komutunu hazırla
    # -------------------------------------------------
    cmd_list = _build_inference_cmd(
        python_exec=sys.executable,
        ckpt_path=ckpt_env,
        tok_path=tok_env,
        prompt_file_path=tmp_file,
        override_heads=override_heads_env,
    )

    # -------------------------------------------------
    # 5) Komutu çalıştır
    # -------------------------------------------------
    model_out, err_msg = _run_subprocess(cmd_list)

    if err_msg is not None:
        print(
            json.dumps(
                {
                    "error": "inference_failed",
                    "detail": err_msg,
                },
                ensure_ascii=False,
            )
        )
        return

    # -------------------------------------------------
    # 6) Başarı: cevabı JSON olarak yaz
    # -------------------------------------------------
    print(
        json.dumps(
            {"output": model_out.strip()},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
