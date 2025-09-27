import subprocess
import time
import os
import requests
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn
import threading

# --- Mock Server Setup ---
# This server will act as the LLM provider (e.g., OpenAI)
# It allows us to inspect the headers sent by the LiteLLM proxy.

mock_server_host = "127.0.0.1"
mock_server_port = 8080
received_headers = {}

app = FastAPI()

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    global received_headers
    received_headers = dict(request.headers)
    # A standard OpenAI-compatible response
    return JSONResponse(content={
        "id": "chatcmpl-test", "object": "chat.completion", "created": 1677652288, "model": "test-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "I am a mock server."}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    })

def run_mock_server():
    # Disable uvicorn's access logs for cleaner test output
    uvicorn.run(app, host=mock_server_host, port=mock_server_port, log_config=None)

@pytest.fixture(scope="module", autouse=True)
def mock_llm_server():
    # Run the server in a separate thread
    server_thread = threading.Thread(target=run_mock_server, daemon=True)
    server_thread.start()
    time.sleep(2) # Give the server time to start
    yield
    # No cleanup needed as it's a daemon thread

# --- LiteLLM Proxy Setup ---

@pytest.fixture(scope="module")
def litellm_proxy():
    # Create a temporary config file for the test
    config_data = f"""
model_list:
  - model_name: test-model
    litellm_params:
      model: openai/deepseek-ai/DeepSeek-V3.1-Terminus
      api_base: "http://{mock_server_host}:{mock_server_port}/v1"
      api_key: "anything" # Not used by mock server, but required by litellm
      drop_params: true
      temperature: 0.5

litellm_settings:
  callbacks: ["custom_callbacks.proxy_handler_instance"]
"""
    with open("config.test.yaml", "w") as f:
        f.write(config_data)

    # Log proxy output to files for debugging
    stdout_log = open("proxy_stdout.log", "w")
    stderr_log = open("proxy_stderr.log", "w")

    # Start the LiteLLM proxy as a subprocess
    proxy_process = subprocess.Popen(
        ["litellm", "--config", "config.test.yaml", "--port", "8001", "--debug"],
        stdout=stdout_log,
        stderr=stderr_log
    )

    # Wait for the proxy to be ready
    retries = 10
    proxy_ready = False
    while retries > 0:
        try:
            response = requests.get("http://127.0.0.1:8001/health")
            if response.status_code == 200:
                proxy_ready = True
                break # success
        except requests.ConnectionError:
            time.sleep(1)
            retries -= 1

    if not proxy_ready:
        proxy_process.terminate()
        stdout_log.close()
        stderr_log.close()
        with open("proxy_stdout.log", "r") as f:
            stdout_content = f.read()
        with open("proxy_stderr.log", "r") as f:
            stderr_content = f.read()
        pytest.fail(f"LiteLLM proxy failed to start.\nSTDOUT:\n{stdout_content}\nSTDERR:\n{stderr_content}")


    yield "http://127.0.0.1:8001"

    proxy_process.terminate()
    proxy_process.wait()
    stdout_log.close()
    stderr_log.close()

    # Print logs for debugging, will only show up on test failure
    with open("proxy_stdout.log", "r") as f:
        print("\n--- PROXY STDOUT ---")
        print(f.read())
    with open("proxy_stderr.log", "r") as f:
        print("\n--- PROXY STDERR ---")
        print(f.read())

    os.remove("config.test.yaml")
    os.remove("proxy_stdout.log")
    os.remove("proxy_stderr.log")


# --- Test Cases ---

def test_header_added_with_think(litellm_proxy):
    """
    Tests that the 'X-Enable-Thinking' header is added when 'think' is in the prompt.
    """
    global received_headers
    received_headers = {}

    response = requests.post(
        f"{litellm_proxy}/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "Please think about this problem."}]
        }
    )

    assert response.status_code == 200
    assert "x-enable-thinking" in received_headers
    assert received_headers["x-enable-thinking"] == "true"

def test_header_not_added_without_think(litellm_proxy):
    """
    Tests that the 'X-Enable-Thinking' header is NOT added when 'think' is not in the prompt.
    """
    global received_headers
    received_headers = {}

    response = requests.post(
        f"{litellm_proxy}/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "This is a standard request."}]
        }
    )

    assert response.status_code == 200
    assert "x-enable-thinking" not in received_headers