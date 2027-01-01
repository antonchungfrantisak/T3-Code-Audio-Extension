from difflib import SequenceMatcher
import json, re
from repair import speaker_groups, windows

def normalized(token):
    return token.rstrip('.,?!;:').casefold()

def restore_boundaries(group, context):
    tokens = [piece['text'].split() for piece in group]
    original = [word for words in tokens for word in words]
    heard = context.split()
    alignment = SequenceMatcher(None, list(map(normalized, original)),
                                list(map(normalized, heard)), autojunk=False)
    matches = {block.a + offset: block.b + offset
               for block in alignment.get_matching_blocks() for offset in range(block.size)}
    boundary = 0
    for left, right in zip(tokens, tokens[1:]):
        boundary += len(left)
        position = matches.get(boundary - 1)
        following = matches.get(boundary)
        if position is None or following is None or not 1 <= following - position <= 2:
            continue
        if following > position + 1 and (not right[0][0].islower() or not heard[position + 1].islower() or heard[position + 1].endswith(('.', '?', '!'))):
            continue
        if left[-1].endswith(('.', '?')) and not heard[position].endswith(('.', '?', '!')):
            if left[-1].endswith('...') or not normalized(left[-1]):
                continue
            left[-1] = left[-1].rstrip('.?') + (',' if heard[position].endswith(',') else '')
            if right[0].istitle() and heard[following].islower():
                right[0] = right[0].lower()
    for piece, words in zip(group, tokens):
        piece['text'] = ' '.join(words)

def restore(recording, context_path):
    context = json.loads(context_path.read_text(encoding='utf8'))
    if context['errors']:
        raise ValueError(context['errors'])
    groups = speaker_groups(recording['pieces'])
    pairs = list(zip(groups, recording['turns'], strict=True))
    for group, turn in pairs:
        if group[0]['speaker'] != turn['rawSpeaker'] or ' '.join(p['text'] for p in group) != turn['text']:
            raise ValueError('Speaker or text mismatch before repair')
    for (language, group), decoded in zip(list(windows(recording)), context['pieces'], strict=True):
        if abs(group[0]['startSec'] - decoded['startSec']) > .002 or abs(group[-1]['endSec'] - decoded['endSec']) > .002:
            raise ValueError('Audio window mismatch')
        if language:
            replacement = decoded['text'].strip()
            if re.search('[가-힣]', replacement):
                group[0]['text'] = replacement
        else:
            restore_boundaries(group, decoded['text'])
    for group, turn in pairs:
        for left, right in zip(group, group[1:]):
            if (right['startSec'] - left['endSec'] <= 0.5 and right['text'][0].islower()
                    and re.search(r'[a-z]{2,}\.$', left['text'])):
                left['text'] = left['text'][:-1]
        turn['text'] = ' '.join(p['text'] for p in group)
        turn['wordCount'] = len(turn['text'].split())
        for piece in group:
            piece['wordCount'] = len(piece['text'].split())
    recording['contextSeconds'] = context['totalSeconds']
