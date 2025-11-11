import requests
import time
from concurrent.futures import ThreadPoolExecutor
import subprocess
import platform
from config import base_dir, model_failures

OLLAMA_URL = "http://localhost:11434/api/generate"


# ---- FAILURE LOGGING ----
def log_failure(model, message, prompt=None):
    """Append error information to the model's fail_log.txt."""
    model_dir = base_dir / model.replace(":", "_")
    model_dir.mkdir(exist_ok=True)
    with open(model_dir / "fail_log.txt", "a", encoding="utf-8") as f:
        f.write(f"\n--- Failure Log Entry ---\n")
        f.write(f"Model: {model}\n")
        f.write(f"Error: {message}\n")
        if prompt:
            f.write(f"Prompt:\n{prompt}\n")
        f.write("-------------------------\n")


# ---- FAST OLLAMA CALL ----
def ask_ollama(prompt, model="gemma3:12b", temperature=0.7, max_retries=1, timeout=60):
    """
    Query Ollama via REST API (much faster than subprocess).
    Supports temperature and short retries.
    """
    global model_failures
    if model not in model_failures:
        model_failures[model] = {"fails": 0, "calls": 0}

    model_failures[model]["calls"] += 1

    payload = {
        "model": model,
        "prompt": prompt,
        "temperature": temperature,
        "stream": False
    }

    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
            response.raise_for_status()

            result = response.json().get("response", "").strip()
            if result:
                return result
            else:
                raise ValueError("Empty response from Ollama.")

        except Exception as e:
            msg = f"Error on attempt {attempt}/{max_retries}: {e}"
            print(f"[Error] {model}: {msg}")
            log_failure(model, msg, prompt)
            time.sleep(0.2)

    # Track model failure
    model_failures[model]["fails"] += 1
    fail_rate = model_failures[model]["fails"] / model_failures[model]["calls"]
    if fail_rate > 0.8:
        print(f"[SKIP] {model}: Model skipped due to excessive failures ({fail_rate:.0%})")
        log_failure(model, f"Skipped due to excessive failures ({fail_rate:.0%})")
        return None

    return ""


# ---- PRELOAD MODEL ----
def preload_model(model_name: str):
    """Quickly loads model into memory for faster first response."""
    print(f"Preloading model: {model_name} ...")
    try:
        _ = requests.post(OLLAMA_URL, json={"model": model_name, "prompt": "Ready", "stream": False}, timeout=60)
        print(f"{model_name} preloaded.")
    except Exception as e:
        print(f"[Warning] Preload failed for {model_name}: {e}")



def restart_ollama_service():
    """Restart the Ollama local service for faster and reliable responses."""
    system = platform.system()
    print("...Restarting Ollama service...")

    if system == "Windows":
        # Kill all Ollama processes
        subprocess.run(["taskkill", "/IM", "ollama.exe", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2)

        # Start Ollama in a new console
        try:
            subprocess.Popen(["ollama", "serve"], creationflags=subprocess.CREATE_NEW_CONSOLE)
            print("[INFO] Ollama service restarted on Windows.")
        except Exception as e:
            print(f"[Warning] Failed to auto-start Ollama: {e}")
            print("You can manually start it by running `ollama serve` in a new terminal.")

    else:  # Linux / macOS
        try:
            subprocess.run(["sudo", "systemctl", "restart", "ollama"], check=False)
            print("[INFO] Ollama service restarted via systemctl.")
        except Exception as e:
            print(f"[Warning] Failed to restart Ollama via systemctl: {e}")
            print("You may need to restart manually using `sudo systemctl restart ollama`.")

    # Optional: wait a few seconds for the service to become ready
    time.sleep(5)
    print("Ollama restart complete.")

