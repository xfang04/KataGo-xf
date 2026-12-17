"""Read complete main lines from KataGo's current selfplay SGFS only."""
import random
import re
from pathlib import Path


def positions(size, setup, moves):
    board = ['.'] * (size * size)

    def point(loc):
        x, y = (ord(ch) - 97 for ch in loc)
        if not (0 <= x < size and 0 <= y < size):
            raise ValueError("Bad SGF coordinate")
        return y * size + x

    def neighbors(i):
        if i % size:
            yield i - 1
        if i % size < size - 1:
            yield i + 1
        if i >= size:
            yield i - size
        if i + size < len(board):
            yield i + size

    def remove_if_dead(start):
        color = board[start]
        group, stack = {start}, [start]
        while stack:
            for j in neighbors(stack.pop()):
                if board[j] == '.':
                    return
                if board[j] == color and j not in group:
                    group.add(j)
                    stack.append(j)
        for j in group:
            board[j] = '.'

    for color, loc in setup:
        board[point(loc)] = color
    yield ''.join(board)
    for color, loc in moves:
        if loc and loc != 'tt':
            i = point(loc)
            if board[i] != '.':
                raise ValueError("Occupied point")
            board[i] = color
            for j in neighbors(i):
                if board[j] not in ('.', color):
                    remove_if_dead(j)
            remove_if_dead(i)  # multi-stone suicide under sui1
        yield ''.join(board)


def current_file(base, folder):
    recorded = folder/'selfplay.sgf.path'
    if recorded.is_file():
        path = Path(recorded.read_text().strip()).resolve()
        if (path.is_relative_to((base/'selfplay').resolve()) and path.suffix == '.sgfs'
                and path.parent.name == 'sgfs' and path.is_file()):
            return path
        return None
    before = folder/'sgfs.before'
    if not before.is_file():
        return None
    old = set(before.read_text().splitlines())
    new = [p for p in (base/'selfplay').glob('*/sgfs/*.sgfs') if str(p) not in old]
    return new[0] if len(new) == 1 else None


def sample(base, only19=True, previous=''):
    folder = Path((base/'current').read_text().strip())
    path = current_file(base, folder)
    games = []
    if path:
        with path.open('rb') as stream:
            for line in stream:
                if not line.endswith(b'\n') or not line.rstrip().endswith(b')'):
                    continue
                root = line.split(b';', 2)[1:2]
                if not root:
                    continue
                tags = dict(re.findall(rb'(SZ|KM|RU|RE|PB|PW)\[([^]]*)\]', root[0]))
                uid = re.search(rb'gameHash=([a-fA-F0-9]+)', root[0])
                if (not uid or len(tags) != 6 or not tags[b'SZ'].isdigit()
                        or (only19 and tags[b'SZ'] != b'19')):
                    continue
                size = int(tags[b'SZ'])
                length = line.count(b';B[') + line.count(b';W[')
                if 7 <= size <= 19 and length >= 100:
                    games.append((length, uid[1].decode(), size, tags, line))
    games.sort(key=lambda g: -g[0])
    pool = games[:max(3, (len(games)+3)//4)]
    choices = [g for g in pool if g[1] != previous] or pool
    random.shuffle(choices)
    for _, uid, size, tags, raw in choices:
        sgf = raw.decode().rstrip()
        clean = re.sub(r'C\[(?:\\.|[^\\\]])*\]', '', sgf)
        moves = re.findall(r';([BW])\[([a-z]*)\]', clean)
        setup = [(c, loc) for c, group in re.findall(r'A([BW])((?:\[[a-z]{2}\])+)', clean)
                 for loc in re.findall(r'\[([a-z]{2})\]', group)]
        try:
            frames = list(positions(size, setup, moves))
        except ValueError:
            continue
        return dict(cycle=folder.name, uid=uid, size=size, moves=moves, frames=frames,
                    sgf=sgf, pool=len(pool), tags={k.decode(): v.decode() for k,v in tags.items()})
    return dict(cycle=folder.name, pool=0)
