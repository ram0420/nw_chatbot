"""Local llama.cpp client. Python 3.9+, standard library only.
Run: python llm_engine.py [--port 8080]
Import: from llm_engine import generate
"""
import argparse
import http.client
import json


class LLMError(RuntimeError):
    """Local inference request failed or returned an unusable response."""


def generate(prompt, *, system=None, port=8080, temperature=0.1,
             max_tokens=512, timeout=180, response_format=None):
    """Send a stateless chat request to localhost; return the model's text.

    No proxy, external endpoint, redirect following, or conversation storage.
    Context size is set by llama-server, not by this function.
    Optional response_format constrains structured output when supported.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('prompt must be a nonempty string')
    if not 1 <= port <= 65535 or max_tokens < 1 or timeout <= 0:
        raise ValueError('Invalid port, max_tokens or timeout')
    messages = []
    if system:
        messages.append({'role': 'system', 'content': system})
    messages.append({'role': 'user', 'content': prompt})
    request = {'model': 'local', 'messages': messages,
               'temperature': temperature, 'max_tokens': max_tokens,
               'stream': False}
    if response_format is not None:
        request['response_format'] = response_format
    payload = json.dumps(request, ensure_ascii=False).encode('utf-8')
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        conn.request('POST', '/v1/chat/completions', body=payload,
                     headers={'Content-Type': 'application/json; charset=utf-8'})
        response = conn.getresponse()
        raw = response.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024:
            raise LLMError('Unexpectedly large server response')
        if response.status != 200:
            # Do not print the full request or document text on errors.
            raise LLMError(f'HTTP {response.status}. Check llama-server console, '
                           'model readiness and context limit.')
    except (OSError, http.client.HTTPException) as exc:
        raise LLMError(f'Local server request failed: {type(exc).__name__}. '
                       'Check llama-server and its port.') from exc
    finally:
        conn.close()
    try:
        data = json.loads(raw.decode('utf-8'))
        choice = data['choices'][0]
        content = choice['message']['content']
        if choice.get('finish_reason') == 'length':
            raise LLMError('Model output reached max_tokens; shorten the request '
                           'or adjust the output limit within the context budget.')
        if not isinstance(content, str) or not content.strip():
            raise ValueError('Empty response')
        return content.strip()
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise LLMError('Unexpected chat completion response format') from exc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--max-tokens', type=int, default=512)
    p.add_argument('--timeout', type=float, default=180)
    p.add_argument('prompt', nargs='*')
    a = p.parse_args()
    def run(q):
        print(generate(q, system='Answer in Korean. Be concise and do not invent facts.',
                       port=a.port, max_tokens=a.max_tokens, timeout=a.timeout))
    if a.prompt:
        try:
            run(' '.join(a.prompt))
        except (LLMError, ValueError) as exc:
            p.exit(1, f'ERROR: {exc}\n')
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
                print(f'ERROR: {exc}')


if __name__ == '__main__':
    main()
