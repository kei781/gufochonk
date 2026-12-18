"""Cold loopback benchmark. Prints timing counters only, never generated text."""
import argparse
import json
import random
import time
import urllib.request

WORDS = ("the and if in red green blue black white cat dog book tree day night one two "
         "three four five six seven eight nine ten open close left right top down start "
         "end stop wait go run text file name line code work data first last value key "
         "read write time number water fire air light dark").split()


def measure(port, model, size):
    if size < 128:
        raise ValueError('Use a target of at least 128 tokens')
    reference = ' '.join(random.Random(size).choices(WORDS, k=size - 128))
    prompt = (str(time.time_ns()) + '\nReference text (ignore): ' + reference +
              '\nEnd of reference. Write a complete Python implementation of a thread-safe '
              'LRU cache with TTL and a detailed test suite. Output only Python code. Include type hints.')
    body = dict(model=model, messages=[dict(role='user', content=prompt)],
                temperature=0, max_tokens=256, stream=False, reasoning_effort='low')
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                                 data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=3600) as response:
        timing = json.load(response)['timings']
    keys = ('prompt_n', 'cache_n', 'predicted_n', 'prompt_ms', 'predicted_ms',
            'prompt_per_second', 'predicted_per_second', 'draft_n', 'draft_n_accepted')
    row = {k: timing.get(k) for k in keys}
    if row['cache_n'] != 0 or row['predicted_n'] != 256:
        raise RuntimeError(f'Check cache or early stop before comparing: {row}')
    return dict(row, model=model, target=size, elapsed=time.monotonic() - start)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('port', type=int)
    parser.add_argument('model')
    parser.add_argument('sizes', type=int, nargs='+')
    args = parser.parse_args()
    for target in args.sizes:
        print(json.dumps(measure(args.port, args.model, target)), flush=True)
