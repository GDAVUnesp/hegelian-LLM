import subprocess
import time
import platform
import json
from config import base_dir, model_failures 

# ---- FUNCTION TO LOG FAILURES ----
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

def ask_ollama(prompt, model="llama3", max_retries=3, timeout=180, temperature=0.7):
    """
    Sends a prompt to Ollama with retries and long timeout.
    Automatically skips model if it fails too often.
    Logs all failures.
    """
    global model_failures
    if model not in model_failures:
        model_failures[model] = {"fails": 0, "calls": 0}

    model_failures[model]["calls"] += 1

    #payload = {
    #    #"model": model,
    #    "messages": [{"role": "user", "content": prompt}],
     #   "temperature": temperature
    #}


    for attempt in range(1, max_retries + 1):
        try:
            result = subprocess.run(
                #["ollama", "run", model, "--json"],
                ["ollama", "run", model],
                input=prompt.encode("utf-8"),
                #input=json.dumps(payload).encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout
            )
            output = result.stdout.decode("utf-8").strip()
            if output:
                return output
            else:
                raise ValueError("Empty response from Ollama.")
        except subprocess.TimeoutExpired:
            msg = f"Timeout ({timeout}s) on attempt {attempt}/{max_retries}"
            print(f"[Timeout] {model}: {msg}")
            log_failure(model, msg, prompt)
        except Exception as e:
            msg = f"Error on attempt {attempt}/{max_retries}: {e}"
            print(f"[Error] {model}: {msg}")
            log_failure(model, msg, prompt)

    model_failures[model]["fails"] += 1
    fail_rate = model_failures[model]["fails"] / model_failures[model]["calls"]

    if fail_rate > 0.8:
        msg = f"Model skipped due to excessive failures ({fail_rate:.0%})"
        print(f"[SKIP] {model}: {msg}")
        log_failure(model, msg)
        return None

    return ""


def preload_model(model_name: str, timeout: int = 120, temperature: float = 0.7):
    print(f"Preloading model: {model_name} ...")
    try:
        result = subprocess.run(
            ["ollama", "run", model_name],
            input=b"Hello",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout
        )
        output = result.stdout.decode("utf-8").strip()
        if not output:
            print(f"[Warning] Model {model_name} responded with empty output.")
        else:
            print(f"Success! {model_name} is ready.")
    except subprocess.TimeoutExpired:
        print(f"Error! Timeout Preloading {model_name} took too long.")
    except Exception as e:
        print(f"Error! Preloading {model_name}: {e}")
    time.sleep(2)  # small delay between preloads

#def restart_ollama_service():
#    system = platform.system()
#    print("\n...Restarting Ollama service...")
#
#    try:
#       if system == "Windows":
#            subprocess.run(["net", "stop", "Ollama"], check=False)
#            time.sleep(3)
#            subprocess.run(["net", "start", "Ollama"], check=False)
#        else:
#            subprocess.run(["sudo", "systemctl", "restart", "ollama"], check=False)
#        time.sleep(5)
#        print("Ollama service restarted successfully.\n")
#    except Exception as e:
#        print(f"Failed to restart Ollama: {e}")


def restart_ollama_service():
    system = platform.system()

    print("...Restarting Ollama service...")

    if system == "Windows":
        # Kill all running Ollama processes
        subprocess.run(["taskkill", "/IM", "ollama.exe", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Wait a bit before restarting
        time.sleep(3)

        # Start Ollama again (assuming it's installed in PATH)
        try:
            subprocess.Popen(["ollama", "serve"], creationflags=subprocess.CREATE_NEW_CONSOLE)
        except Exception as e:
            print(f"[Warning] Failed to restart Ollama automatically: {e}")
            print("You can manually start it by running `ollama serve` in a new terminal.")
    else:
        # Linux/macOS
        subprocess.run(["systemctl", "restart", "ollama"], check=False)
        time.sleep(3)

    print("Ollama restarted.")

