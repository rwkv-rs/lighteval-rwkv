# MIT License

# Copyright (c) 2024 The HuggingFace Team

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import json
import logging
import random
import ssl
from concurrent.futures import ThreadPoolExecutor
from itertools import count
from threading import Barrier, Event
from types import SimpleNamespace

import httpcore
import httpx
import pytest
import yaml

from lighteval.models.endpoints.endpoint_model import InferenceEndpointModelConfig
from lighteval.tasks.requests import Doc


class TestInferenceEndpointModelConfig:
    @pytest.mark.parametrize(
        "config_path, expected_config",
        [
            (
                "examples/model_configs/endpoint_model.yaml",
                {
                    "model_name": "meta-llama/Llama-2-7b-hf",
                    "dtype": "float16",
                    "revision": "main",
                    "endpoint_name": None,
                    "reuse_existing": False,
                    "accelerator": "gpu",
                    "region": "eu-west-1",
                    "vendor": "aws",
                    "instance_type": "nvidia-a10g",
                    "batch_size": 1,
                    "instance_size": "x1",
                    "framework": "pytorch",
                    "endpoint_type": "protected",
                    "namespace": None,
                    "image_url": None,
                    "env_vars": None,
                    "add_special_tokens": True,
                    "system_prompt": None,
                    "generation_parameters": {
                        "num_blocks": None,
                        "block_size": None,
                        "cache_implementation": None,
                        "early_stopping": None,
                        "frequency_penalty": None,
                        "length_penalty": None,
                        "max_new_tokens": 256,
                        "min_new_tokens": None,
                        "min_p": None,
                        "presence_penalty": None,
                        "repetition_penalty": None,
                        "seed": None,
                        "stop_tokens": None,
                        "temperature": 0.2,
                        "top_k": None,
                        "top_p": 0.9,
                        "truncate_prompt": None,
                        "response_format": None,
                    },
                    "cache_dir": "~/.cache/huggingface/lighteval",
                },
            ),
        ],
    )
    def test_from_path(self, config_path, expected_config):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        config = InferenceEndpointModelConfig.from_path(config_path)
        assert config.model_dump() == expected_config


@pytest.fixture
def rwkv_client(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    pytest.importorskip("litellm")
    from src.rwkv_eval.rwkv_model import ModelEndpoint, RWKVClient, _litelm_model

    monkeypatch.setattr("lighteval.models.endpoints.litellm_model.SampleCache", lambda config: None)
    endpoint = ModelEndpoint(
        "https://gateway.invalid", "test-key", "rwkv7-g1h-7.2b-20260710-ctx10240", 4, is_preview=False
    )
    config = _litelm_model(endpoint, [endpoint], "CoT", "rwkv", 24576, 42)
    config.api_retry_sleep = 0.005
    return RWKVClient(config)


def _stream_response(prompt_text="User: test\nAssistant: <think>", empty=False):
    deltas = [{"role": "assistant", "content": ""}]
    if not empty:
        deltas.extend([{"reasoning_content": "step "}, {"reasoning": "two"}, {"content": "A"}, {"content": "."}])
    chunks = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]} for delta in deltas]
    if prompt_text is not None:
        chunks[0]["prompt_text"] = prompt_text
    chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]})
    chunks.append({"choices": [], "usage": {"prompt_tokens": 17, "completion_tokens": 4, "total_tokens": 21}})
    data = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream", "x-litellm-call-id": "gateway-stream"},
        content=data + "data: [DONE]\n\n",
    )


def test_rwkv_streaming_completion(rwkv_client, monkeypatch, caplog):
    requests = []

    def handle_request(self, request):
        requests.append(request)
        return _stream_response(empty=len(requests) == 1)

    # Keep LiteLLM and its OpenAI SSE decoder in the request path.
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    caplog.set_level(logging.INFO, logger="src.rwkv_eval.rwkv_model")
    doc = Doc(query="test", choices=["A"], gold_index=0, stop_sequences=["\n"])
    (response,) = rwkv_client.greedy_until([doc])
    assert len(requests) == 2
    for request in requests:
        body = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert body["stream"] and body["stream_options"] == {"include_usage": True}
        assert body["return_prompt_text"] and body["messages"] == [{"role": "user", "content": "test"}]
        assert body["max_tokens"] == body["max_completion_tokens"] == 24576
        assert body["seed"] == 42 and body["stop"] == []
        assert request.extensions["timeout"]["read"] == float(request.headers["X-Litellm-Timeout"]) == 300
    assert response.input == response.rendered_prompt == "User: test\nAssistant: <think>"
    assert response.text == ["A."] and response.reasonings == ["step two"]
    assert response.finish_reasons == ["length"] and response.prompt_token_count == 17
    assert response.seeds == [42] and response.effective_max_new_tokens == 24576
    assert "gateway_call_id=gateway-stream" in caplog.text


def test_rwkv_stream_missing_prompt(rwkv_client, monkeypatch):
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda self, request: _stream_response(prompt_text=None)
    )
    with pytest.raises(RuntimeError, match="prompt_text"):
        rwkv_client.greedy_until([Doc(query="test", choices=["A"], gold_index=0)])


def test_rwkv_stream_deadline_and_connection_reuse(rwkv_client, monkeypatch):
    from src.rwkv_eval.rwkv_model import _RWKVByteStream

    now = 100
    timeouts = []

    class Stream(httpcore.MockStream):
        def read(self, max_bytes, timeout):
            nonlocal now
            timeouts.append(timeout)
            now += 1
            return super().read(max_bytes, timeout)

    def response(body):
        return [f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode(), body]

    # EOF after usage lets HTTPX reuse the same HTTP/1.1 connection for the empty retry.
    empty = _stream_response(empty=True).content.split(b"data: [DONE]")[0]
    stream = Stream(response(empty) + response(_stream_response().content))
    monkeypatch.setattr("src.rwkv_eval.rwkv_model.get_environment_proxies", dict)
    monkeypatch.setattr(httpcore.SyncBackend, "connect_tcp", lambda *args, **kwargs: stream)
    monkeypatch.setattr("src.rwkv_eval.rwkv_model.time", SimpleNamespace(monotonic=lambda: now))
    rwkv_client.timeout = 5
    (result,) = rwkv_client.greedy_until([Doc(query="test", choices=["A"], gold_index=0)])
    assert result.text == ["A."]
    assert timeouts == [5, 4, 5, 4]

    network = Stream([b"x"])
    wrapper = _RWKVByteStream(httpx.Response(200, extensions={"network_stream": network}), deadline=now + 3)
    assert network.read(1, timeout=None) == b"x" and timeouts[-1] == 3
    wrapper.close()
    wrapper.close()


@pytest.mark.parametrize("use_logits", [True, False])
def test_rwkv_non_streaming_response(rwkv_client, monkeypatch, use_logits):
    import litellm

    def completion(**kwargs):
        if use_logits:
            assert not kwargs.get("stream") and "stream_options" not in kwargs
            assert kwargs["timeout"].read == float(kwargs["extra_headers"]["X-Litellm-Timeout"]) == 12288
        return litellm.ModelResponse(
            choices=[{"message": {"content": "A"}}], usage={"prompt_tokens": 3}, rendered_prompt="server prompt"
        )

    monkeypatch.setattr(litellm, "completion", completion)
    doc = Doc(query="test", choices=["A"], gold_index=0, use_logits=use_logits, num_samples=2)
    (response,) = rwkv_client.greedy_until([doc])
    assert response.text == ["A", "A"] and response.seeds == [42, 43]
    assert response.rendered_prompt == "server prompt" and response.prompt_token_count == 3


def test_rwkv_stream_disconnect(rwkv_client, monkeypatch, caplog):
    class BrokenStream(httpx.SyncByteStream):
        closed = False

        def __iter__(self):
            yield b'data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}\n\n'
            raise httpx.ReadTimeout("socket\nstalled test-key " + "x" * 300)

        def close(self):
            self.closed = True

    broken = BrokenStream()
    responses = iter(
        [httpx.Response(200, headers={"x-litellm-call-id": "partial-id"}, stream=broken), _stream_response()]
    )
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self, request: next(responses))
    (response,) = rwkv_client.greedy_until([Doc(query="test", choices=["A"], gold_index=0)])
    assert broken.closed and response.text == ["A."]
    (warning,) = [message for message in caplog.messages if "RWKV GENERATIVE transport failure" in message]
    assert "gateway_call_id=partial-id" in warning
    detail = warning.split("detail=")[1]
    assert detail.startswith("socket stalled [REDACTED]") and len(detail) == 200


@pytest.fixture
def retry_delays(rwkv_client, monkeypatch):
    delays = []
    now = 100

    def wait(delay):
        nonlocal now
        now += delay
        delays.append(delay)

    clock = SimpleNamespace(monotonic=lambda: now, sleep=wait)
    monkeypatch.setattr("src.rwkv_eval.rwkv_model.time", clock)
    monkeypatch.setattr(rwkv_client._retry_condition, "wait", wait)
    rwkv_client.API_RETRY_SLEEP = 1
    return delays


def test_rwkv_gateway_retry_after_and_json(rwkv_client, retry_delays, monkeypatch, caplog):
    responses = iter(
        [
            httpx.Response(
                429,
                headers={"Retry-After": "1.5", "x-litellm-call-id": "limited"},
                json={"error": {"message": "busy"}},
            ),
            httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "A"}}],
                    "usage": {"prompt_tokens": 3},
                    "rendered_prompt": "server prompt",
                },
            ),
        ]
    )
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self, request: next(responses))
    (result,) = rwkv_client.greedy_until([Doc(query="test", choices=["A"], gold_index=0)])
    assert retry_delays == [1.5] and "gateway_call_id=limited" in caplog.text
    assert result.text == ["A"] and result.rendered_prompt == "server prompt"


def test_rwkv_retry_after_and_backoff(rwkv_client, retry_delays, caplog):
    statuses = iter([408, 429, 502, 503, 504, 500, "timeout", 502, 200])

    def handle_request(request):
        status = next(statuses)
        if status == "timeout":
            raise httpx.ReadTimeout("read\nstalled")
        headers = {"Retry-After": "90"} if status == 429 else {}
        return httpx.Response(status, headers=headers, json={"choices": [{"prompt_token_ids": [1]}]})

    with httpx.Client(transport=httpx.MockTransport(handle_request)) as session:
        state = random.getstate()
        assert rwkv_client._prompt_logprobs_request("test", session=session) == [{"prompt_token_ids": [1]}]
        assert random.getstate() == state
    assert len(retry_delays) == 8 and retry_delays[1] == pytest.approx(90)
    for delay, upper in zip(retry_delays[2:], [4, 8, 16, 32, 60, 60], strict=True):
        assert upper / 2 <= delay <= upper
    assert any("RWKV LOGPROBS transport failure" in msg and "detail=read stalled" in msg for msg in caplog.messages)


def test_rwkv_shared_circuit_breaker(rwkv_client, monkeypatch):
    workers = 4
    initial = Barrier(workers, timeout=5)
    recovered = Barrier(workers, timeout=5)
    probing, release, resumed = Event(), Event(), Event()
    calls = count(1)

    def handle_request(self, request):
        attempt = next(calls)
        if attempt <= workers:
            initial.wait()
            return httpx.Response(502)
        if attempt == workers + 1:
            probing.set()
            assert release.wait(5)
        else:
            resumed.set()
            recovered.wait()
        if request.url.path == "/model/info":
            return httpx.Response(
                200,
                json={"data": [{"model_name": rwkv_client.model, "litellm_params": {"max_parallel_requests": 128}}]},
            )
        return httpx.Response(200, json={"choices": [{}]})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    with httpx.Client() as session, ThreadPoolExecutor(workers + 1) as executor:
        jobs = [executor.submit(rwkv_client._prompt_logprobs_request, "test", session=session) for _ in range(workers)]
        try:
            assert probing.wait(5)
            capacity = executor.submit(rwkv_client._get_concurrent_requests)
            assert not resumed.wait(0.1)
        finally:
            release.set()
        assert capacity.result(timeout=5) == 135
        assert [job.result(timeout=5) for job in jobs] == [[{}]] * workers


@pytest.mark.parametrize("status", [400, "ssl"])
def test_rwkv_permanent_error(rwkv_client, monkeypatch, status):
    import litellm

    calls = []

    def handle_request(self, request):
        calls.append(request)
        if len(calls) > 1:
            return _stream_response()
        if status == "ssl":
            raise ssl.SSLError("invalid certificate")
        return httpx.Response(status, json={"error": {"message": "invalid request"}})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    with pytest.raises(litellm.BadRequestError if status == 400 else litellm.InternalServerError) as exc:
        rwkv_client.greedy_until([Doc(query="test", choices=["A"], gold_index=0)])
    assert len(calls) == exc.value.rwkv_retry_rounds == 1 and not exc.value.rwkv_retry_exhausted
