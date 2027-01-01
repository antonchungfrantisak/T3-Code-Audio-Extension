import json, re, subprocess, itertools, sys
from pathlib import Path

folder = Path(__file__).resolve().parent

def korean(piece):
    return bool(re.search('[가-힣]', piece['text']))

def speaker_groups(pieces):
    return [list(group) for _, group in itertools.groupby(
        (piece for piece in pieces if piece['text'].strip()), lambda piece: piece['speaker'])]

def windows(recording):
    pieces = recording['pieces']
    substantial = [piece for piece in pieces if piece["durationSec"] >= 2]
    threshold = 2 if len(substantial) >= 5 and all(map(korean, substantial)) else 1.5
    reliable = [piece for piece in pieces if piece['durationSec'] >= threshold]
    for index, piece in enumerate(pieces):
        if piece['durationSec'] >= threshold or korean(piece) or not piece['text'].strip():
            continue
        nearby = sorted(reliable, key=lambda other: abs(other['startSec'] - piece['startSec']))[:5]
        if len(nearby) >= 3 and all(map(korean, nearby)):
            yield 'ko', [piece]
    for group in speaker_groups(pieces):
        pending = []
        for piece in group:
            if pending and (piece['endSec'] - pending[0]['startSec'] > 24 or
                            piece['startSec'] - pending[-1]['endSec'] > 1.5 or
                            korean(piece) != korean(pending[-1])):
                if len(pending) > 1:
                    yield None, pending
                pending = []
            pending.append(piece)
        if len(pending) > 1:
            yield None, pending

def decode(recording, destination):
    chunks = [dict(startSec=group[0]['startSec'], endSec=group[-1]['endSec'], language=language)
              for language, group in windows(recording)]
    request = dict(audioPath=recording['audioPath'], chunks=chunks, mode='explicit_chunks',
                   model='cohere2', backend='auto', maxPieceSec=25)
    request_path = destination.with_suffix('.request.json')
    request_path.write_text(json.dumps(request), encoding='utf8')
    subprocess.run(['node', folder/'transcribe_chunks.mjs', request_path, destination], check=True)

if __name__ == '__main__':
    for name in sys.argv[1:]:
        baseline = folder.parent/'together'/'runs'/('final_mixed_en_ko.json' if name == 'mixed_en_ko' else
            f'j_full_{name}__hybrid__speaker_and_pause.json')
        decode(json.loads(baseline.read_text(encoding='utf8')), folder/f'{name}.context.json')

