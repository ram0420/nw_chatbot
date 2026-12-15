"""Local llama.cpp client. Python 3.9+, standard library only.
Run: python llm_engine.py [--port 8080] [--no-stream]
Import: from llm_engine import generate, stream_generate

Streaming: pass on_token=callback to generate(), or iterate stream_generate().
Text then appears as the server produces it instead of after the whole answer.
"""
import argparse
import http.client
import json
import re

MAX_RESPONSE_BYTES = 4 * 1024 * 1024


class LLMError(RuntimeError):
    """Local inference request failed or returned an unusable response."""


def _build_request(prompt, system, temperature, max_tokens, response_format,
                   stream, port, timeout, history=None):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('prompt must be a nonempty string')
    if not 1 <= port <= 65535 or max_tokens < 1 or timeout <= 0:
        raise ValueError('Invalid port, max_tokens or timeout')
    messages = []
    if system:
        messages.append({'role': 'system', 'content': system})
    for turn in history or ():
        # Earlier conversation, oldest first: {'role': 'user'|'assistant', 'content': str}
        if (not isinstance(turn, dict) or turn.get('role') not in ('user', 'assistant')
                or not isinstance(turn.get('content'), str)):
            raise ValueError("history items must be {'role': 'user'|'assistant', 'content': str}")
        messages.append({'role': turn['role'], 'content': turn['content']})
    messages.append({'role': 'user', 'content': prompt})
    # Disable reasoning mode for templates that support it (Qwen3). Thinking
    # output would break JSON parsing and multiply latency; other models'
    # templates ignore this flag.
    request = {'model': 'local', 'messages': messages,
               'temperature': temperature, 'max_tokens': max_tokens,
               'stream': stream,
               'chat_template_kwargs': {'enable_thinking': False}}
    # Granite: start llama-server with --reasoning-format none. Otherwise the
    # server can misread Granite output as reasoning: content comes back empty,
    # a JSON schema is not applied, and max_tokens is used up. Not set here
    # per request, because with Qwen3 it makes JSON-schema requests fail (HTTP 400).
    if response_format is not None:
        request['response_format'] = response_format
    return json.dumps(request, ensure_ascii=False).encode('utf-8')


def _send(conn, payload):
    """POST the request; return the response once its status is 200."""
    conn.request('POST', '/v1/chat/completions', body=payload,
                 headers={'Content-Type': 'application/json; charset=utf-8'})
    response = conn.getresponse()
    if response.status != 200:
        # Do not print the full request or document text on errors.
        raise LLMError(f'HTTP {response.status}. Check llama-server console, '
                       'model readiness and context limit.')
    return response


class LLMLengthError(LLMError):
    """Output stopped at max_tokens. A subclass, so `except LLMError` still catches it."""


def _length_error():
    return LLMLengthError('Model output reached max_tokens; shorten the request '
                    'or adjust the output limit within the context budget.')


def _clean(content):
    if not isinstance(content, str):
        raise LLMError('Unexpected chat completion response format')
    # Defensive: drop a leftover reasoning block if a template still emits one.
    content = re.sub(r'^\s*<think>.*?</think>', '', content, flags=re.S)
    if not content.strip():
        raise LLMError('Unexpected chat completion response format')
    return content.strip()


def stream_generate(prompt, *, system=None, port=8080, temperature=0.1,
                    max_tokens=512, timeout=180, response_format=None,
                    history=None):
    """Yield pieces of the model's text as llama-server produces them.

    Same request as generate(), with stream=True (Server-Sent Events).
    timeout applies to each read, so a long answer that keeps arriving is not
    cut off; a server that stops sending for `timeout` seconds is.
    Raises LLMError after the last piece if the output hit max_tokens.
    history: optional earlier turns, see generate().
    """
    payload = _build_request(prompt, system, temperature, max_tokens,
                             response_format, True, port, timeout, history)
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        response = _send(conn, payload)
        received = 0
        finish_reason = None
        while True:
            line = response.readline(MAX_RESPONSE_BYTES + 1)
            if not line:
                break
            received += len(line)
            if received > MAX_RESPONSE_BYTES:
                raise LLMError('Unexpectedly large server response')
            line = line.strip()
            if not line.startswith(b'data:'):
                continue  # blank separators, comments, other SSE fields
            data = line[5:].strip()
            if data == b'[DONE]':
                break
            try:
                chunk = json.loads(data.decode('utf-8'))
            except (UnicodeDecodeError, ValueError) as exc:
                raise LLMError('Unexpected streaming response format') from exc
            if not isinstance(chunk, dict):
                raise LLMError('Unexpected streaming response format')
            if 'error' in chunk:
                raise LLMError('Server reported an error during streaming. '
                               'Check llama-server console and context limit.')
            choices = chunk.get('choices') or []
            if not choices or not isinstance(choices[0], dict):
                continue
            choice = choices[0]
            piece = (choice.get('delta') or {}).get('content')
            if isinstance(piece, str) and piece:
                yield piece
            finish_reason = choice.get('finish_reason') or finish_reason
        if finish_reason == 'length':
            raise _length_error()
    except (OSError, http.client.HTTPException) as exc:
        raise LLMError(f'Local server request failed: {type(exc).__name__}. '
                       'Check llama-server and its port.') from exc
    finally:
        conn.close()


def generate(prompt, *, system=None, port=8080, temperature=0.1,
             max_tokens=512, timeout=180, response_format=None, on_token=None,
             history=None):
    """Send a stateless chat request to localhost; return the model's text.

    No proxy, external endpoint, redirect following, or conversation storage.
    Context size is set by llama-server, not by this function.
    Optional response_format constrains structured output when supported.
    on_token: optional callable; when given, the answer is streamed and
    on_token(piece) is called for each piece as it arrives. The full cleaned
    text is still returned. Leave it out for JSON/structured calls.
    history: optional earlier turns, oldest first, as
    [{'role': 'user'|'assistant', 'content': str}, ...]. Sent between the
    system message and this prompt. Nothing is stored here; the caller keeps it.
    """
    if on_token is not None:
        parts = []
        for piece in stream_generate(prompt, system=system, port=port,
                                     temperature=temperature,
                                     max_tokens=max_tokens, timeout=timeout,
                                     response_format=response_format,
                                     history=history):
            parts.append(piece)
            on_token(piece)
        return _clean(''.join(parts))

    payload = _build_request(prompt, system, temperature, max_tokens,
                             response_format, False, port, timeout, history)
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        response = _send(conn, payload)
        raw = response.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise LLMError('Unexpectedly large server response')
    except (OSError, http.client.HTTPException) as exc:
        raise LLMError(f'Local server request failed: {type(exc).__name__}. '
                       'Check llama-server and its port.') from exc
    finally:
        conn.close()
    try:
        data = json.loads(raw.decode('utf-8'))
        choice = data['choices'][0]
        content = choice['message']['content']
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise LLMError('Unexpected chat completion response format') from exc
    if choice.get('finish_reason') == 'length':
        raise _length_error()
    return _clean(content)


def print_token(piece):
    """on_token callback for terminals: print each piece immediately."""
    print(piece, end='', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--max-tokens', type=int, default=512)
    p.add_argument('--timeout', type=float, default=180)
    p.add_argument('--no-stream', action='store_true',
                   help='Print the answer only after it is complete')
    p.add_argument('prompt', nargs='*')
    a = p.parse_args()
    def run(q):
        options = dict(system='Answer in Korean. Be concise and do not invent facts.',
                       port=a.port, max_tokens=a.max_tokens, timeout=a.timeout)
        if a.no_stream:
            print(generate(q, **options))
        else:
            generate(q, on_token=print_token, **options)
            print()
    if a.prompt:
        try:
            run(' '.join(a.prompt))
        except (LLMError, ValueError) as exc:
            p.exit(1, f'\nERROR: {exc}\n')
        return
    print('Local LLM test (stateless). /exit to stop.')
    while True:
        try:
            q = input('LLM > ').strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q == '/exit':
            break
        if q:
            try:
                run(q)
            except (LLMError, ValueError) as exc:
                print(f'\nERROR: {exc}')


if __name__ == '__main__':
    main()
