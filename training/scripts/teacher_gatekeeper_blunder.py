#!/usr/bin/env python3
"""teacher_gatekeeper_blunder.py — 最新 gatekeeper 轮次教师相对恶手分析（单轮，无趋势线）。

对 training/gatekeepersgf/ 中最新一轮（step 最大的轮次目录）的全部 19 路对局，
用教师模型 b10c384h6nbttflrs 以 50 visits next-root 分析前 50 手，
  按黑白双方模型分别统计"恶手"比例：实际落子的得分(落子方视角)比教师最优着差 >2/3/5 点（regret）。

  结果按 (protocol, game_key, turn) 缓存于 sqlite（与旧百万抽样脚本共用同一协议/缓存，
  重复运行或轮次尚未跑完时先命中缓存，只补缺失 turn，不重跑 katago）。
  缓存文件位于本脚本同目录 .teacher_blunder_cache.sqlite（首次运行自动从旧 /tmp 路径迁移）。

用法:
  python3 teacher_gatekeeper_blunder.py                     # 最新一轮
  python3 teacher_gatekeeper_blunder.py --dir <轮次目录名>  # 指定轮次
  python3 teacher_gatekeeper_blunder.py --visits 100 --max-turn 80
输出: JSON /tmp/opencode/teacher_gatekeeper_blunder.json（summary=按模型聚合, raw=每手明细）
"""
import argparse, hashlib, json, math, os, re, sqlite3, statistics, subprocess, threading, time
from collections import defaultdict
from pathlib import Path

ROOT = Path('/home/xfang/KataGo-xf')
SGFROOT = ROOT / 'training/gatekeepersgf'
KATAGO = '/home/xfang/KataGo/cpp/katago'
TEACHER = '/mnt/d/weiqi/weight/b10c384h6nbttflrs.bin.gz'
CFG = Path(__file__).parent / 'teacher_analysis_50v.cfg'
DB = Path(__file__).parent / '.teacher_blunder_cache.sqlite'
OUT = '/tmp/opencode/teacher_gatekeeper_blunder.json'
OLD_DB = Path('/tmp/opencode/teacher_blunder_cache.sqlite')


def prop(s, k, d=None):
    m = re.search(r'(?<![A-Z])' + k + r'\[([^]]*)\]', s)
    return m.group(1) if m else d


def coord(v):
    return 'pass' if not v or v == 'tt' else 'ABCDEFGHJKLMNOPQRSTUVWXYZ'[ord(v[0]) - 97] + str(19 - (ord(v[1]) - 97))


def rules(ru):
    def g(p, d):
        m = re.search(p, ru)
        return m.group(1) if m else d
    return {'ko': g(r'ko(POSITIONAL|SITUATIONAL|SIMPLE)', 'SITUATIONAL'),
            'scoring': g(r'score(AREA|TERRITORY)', 'AREA'),
            'tax': g(r'tax(NONE|SEKI|ALL)', 'NONE'),
            'suicide': 'sui1' in ru}


def protocol(visits, max_turn, teacher=TEACHER):
    st = os.stat(teacher)
    raw = f'nextroot-v1|{teacher}|{st.st_size}|{st.st_mtime_ns}|visits={visits}|turns={max_turn}|black|nnRandomize=false'
    return hashlib.sha256(raw.encode()).hexdigest()


def round_dirs():
    out = []
    for p in SGFROOT.iterdir():
        m = re.search(r'-s(\d+)-', p.name)
        if m and p.is_dir():
            out.append((int(m.group(1)), p))
    return sorted(out)


def load_round_games(rdir, step):
    games = []
    for f in sorted(rdir.glob('*.sgfs')):
        for i, line in enumerate(f.read_text(errors='ignore').splitlines()):
            if not line.startswith('(') or 'SZ[19]' not in line:
                continue
            moves = [(c, coord(v)) for c, v in re.findall(r';([BW])\[([^]]*)\]', line)]
            pb, pw = prop(line, 'PB'), prop(line, 'PW')
            if not pb or not pw or not moves:
                continue
            games.append({'game_key': hashlib.sha256(line.encode()).hexdigest(),
                          'round': step, 'candidate': rdir.name,
                          'source': str(f.relative_to(ROOT)) + f':{i}',
                          'pb': pb, 'pw': pw, 'komi': float(prop(line, 'KM', '7.5')),
                          'rules': rules(prop(line, 'RU', '')), 'moves': moves})
    return games


def init_db():
    if not DB.exists() and OLD_DB.exists():
        OLD_DB.replace(DB)
        print('migrated cache:', OLD_DB, '->', DB, flush=True)
    c = sqlite3.connect(DB)
    c.execute('pragma journal_mode=WAL')
    c.execute('pragma synchronous=NORMAL')
    c.execute('create table if not exists analysis(protocol text, game_key text, turn integer, response text, primary key(protocol,game_key,turn))')
    c.execute('create table if not exists games(game_key text primary key, metadata text)')
    c.commit()
    return c


def run_missing(proto, games, missing, visits, teacher=TEACHER):
    if not CFG.exists():
        CFG.write_text('numSearchThreads = 8\nnumAnalysisThreads = 8\nnnMaxBatchSize = 8\n')
    qs = []
    for g in games:
        turns = missing.get(g['game_key'], [])
        if turns:
            qs.append({'id': g['game_key'], 'moves': g['moves'], 'rules': g['rules'], 'komi': g['komi'],
                       'boardXSize': 19, 'boardYSize': 19, 'analyzeTurns': turns,
                       'maxVisits': visits, 'analysisPVLen': 1})
    if not qs:
        return 0
    env = dict(os.environ)
    env['LD_LIBRARY_PATH'] = '/usr/lib/wsl/lib:' + env.get('LD_LIBRARY_PATH', '')
    p = subprocess.Popen([KATAGO, 'analysis', '-config', CFG, '-model', teacher],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, bufsize=1, env=env)
    state = {'n': 0}
    errs = []
    t0 = time.time()

    def reader():
        db = init_db()
        pending = 0
        for line in p.stdout:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if 'error' in r:
                errs.append(r)
                continue
            if r.get('isDuringSearch'):
                continue
            db.execute('insert or replace into analysis values(?,?,?,?)',
                       (proto, r['id'], int(r['turnNumber']), json.dumps(r, separators=(',', ':'))))
            pending += 1
            state['n'] += 1
            if pending >= 100:
                db.commit()
                pending = 0
            if state['n'] % 500 == 0:
                print('progress', state['n'], '/', sum(map(len, missing.values())),
                      'elapsed', round(time.time() - t0, 1), flush=True)
        db.commit()
        db.close()

    th = threading.Thread(target=reader)
    th.start()
    for q in qs:
        p.stdin.write(json.dumps(q, separators=(',', ':')) + '\n')
    p.stdin.close()
    th.join()
    rc = p.wait()
    err = p.stderr.read()
    if rc or errs:
        raise RuntimeError((rc, errs[:3], err[-2000:]))
    return state['n']


def analyze(proto, games, max_turn):
    db = init_db()
    rows = []
    for g in games:
        rs = {t: json.loads(v) for t, v in db.execute(
            'select turn,response from analysis where protocol=? and game_key=?', (proto, g['game_key']))}
        for t, (pla, mv) in enumerate(g['moves'][:max_turn]):
            if t not in rs or t + 1 not in rs:
                continue
            cur, nxt = rs[t], rs[t + 1]
            best = min(cur['moveInfos'], key=lambda x: x.get('order', 999))
            after = nxt['rootInfo']['scoreLead']
            # scoreLead 是"轮到谁走谁视角": best=落子方走教师最优着后的得分(P视角),
            # after=t+1 轮到对方走时的得分(Q视角) → 实际落的得分(P视角) = -after
            # regret(正值=恶手) = 最优着得分 - 实际着得分 = best - (-after) = best + after
            regret = best['scoreLead'] + after
            # 公平口径(同一次 t 手分析, 同视角): 最优着得分 - 实际着得分
            ami = next((x for x in cur['moveInfos'] if x.get('move') == mv), None)
            regret_fair = (best['scoreLead'] - ami['scoreLead']) if ami is not None else None
            rows.append({'game_key': g['game_key'], 'source': g['source'], 'turn': t + 1, 'color': pla,
                         'model': g['pb'] if pla == 'B' else g['pw'],
                         'opponent': g['pw'] if pla == 'B' else g['pb'],
                         'best_move': best['move'], 'actual_move': mv,
                         'best_score': best['scoreLead'], 'after_score': after, 'regret': regret,
                         'regret_fair': regret_fair,
                         'actual_visits': ami.get('visits') if ami is not None else None})
    db.close()
    return rows


def summarize(rows):
    by = defaultdict(list)
    for x in rows:
        by[x['model']].append(x)
    summ = []
    for name in sorted(by):
        xs = by[name]
        gameset = sorted(set(x['game_key'] for x in xs))
        gr = []
        for k in gameset:
            z = [x for x in xs if x['game_key'] == k]
            gr.append(sum(x['regret'] > 2 for x in z) / len(z))
        se = statistics.stdev(gr) / math.sqrt(len(gr)) if len(gr) > 1 else 0

        def rate(th, z):
            return sum(x['regret'] > th for x in z) / len(z) if z else None

        def rate_f(th, z):
            z = [x for x in z if x['regret_fair'] is not None]
            return sum(x['regret_fair'] > th for x in z) / len(z) if z else None

        b = [x for x in xs if x['color'] == 'B']
        w = [x for x in xs if x['color'] == 'W']
        fa = [x['regret_fair'] for x in xs if x['regret_fair'] is not None]
        summ.append({'model': name, 'games': len(gameset), 'moves': len(xs),
                     'gt2': rate(2, xs), 'gt2_black': rate(2, b), 'gt2_white': rate(2, w),
                     'gt2_ci95': 1.96 * se, 'gt3': rate(3, xs), 'gt5': rate(5, xs),
                     'mean_regret': statistics.mean(x['regret'] for x in xs),
                     'fair_n': len(fa),
                     'gt2_fair': rate_f(2, xs), 'gt3_fair': rate_f(3, xs), 'gt5_fair': rate_f(5, xs),
                     'mean_regret_fair': statistics.mean(fa) if fa else None})
    return summ


def short_name(name):
    m = re.search(r'-s(\d+)-', name)
    return f's{m.group(1)}' if m else name


def fmt(v):
    return '  -  ' if v is None else f'{100 * v:5.1f}%'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', help='指定轮次目录名（缺省取 step 最大的最新一轮）')
    ap.add_argument('--visits', type=int, default=50)
    ap.add_argument('--max-turn', type=int, default=50)
    ap.add_argument('--teacher', default=TEACHER, help='参考模型路径(缺省 b10c384h6nbttflrs)')
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    teacher = a.teacher

    rds = round_dirs()
    if not rds:
        print('no gatekeeper round dirs found', flush=True)
        return 1
    if a.dir:
        rds = [x for x in rds if x[1].name == a.dir]
        if not rds:
            print('round dir not found:', a.dir, flush=True)
            return 1
    step, rdir = rds[-1]
    games = load_round_games(rdir, step)
    if not games:
        print('no 19x19 games in round', rdir.name, flush=True)
        return 1

    proto = protocol(a.visits, a.max_turn, teacher)
    db = init_db()
    for g in games:
        db.execute('insert or replace into games values(?,?)', (g['game_key'], json.dumps(g, separators=(',', ':'))))
    db.commit()
    missing = {}
    for g in games:
        have = {x[0] for x in db.execute(
            'select turn from analysis where protocol=? and game_key=?', (proto, g['game_key']))}
        need = set(range(min(len(g['moves']), a.max_turn) + 1))
        z = sorted(need - have)
        if z:
            missing[g['game_key']] = z
    db.close()
    total = sum(map(len, missing.values()))
    cached = sum(min(len(g['moves']), a.max_turn) + 1 for g in games) - total
    print('round', rdir.name, 'step', step, 'games', len(games), 'cached', cached, 'missing', total, flush=True)

    t0 = time.time()
    added = run_missing(proto, games, missing, a.visits, teacher)
    rows = analyze(proto, games, a.max_turn)
    summ = summarize(rows)
    el = time.time() - t0

    newest = max((f.stat().st_mtime for f in rdir.glob('*.sgfs')), default=0)
    flag = '  [轮次进行中，结果非最终]' if time.time() - newest < 180 else ''
    print(f'\nround: {rdir.name}  (step {short_name(rdir.name)}){flag}', flush=True)
    print(f'games: {len(games)} (19x19)   moves: {len(rows)}   cached: {cached}   new: {added}   elapsed: {el:.1f}s', flush=True)
    print(f'teacher: {Path(teacher).name}, {a.visits} visits next-root, 前 {a.max_turn} 手', flush=True)
    print('恶手 = 实际落子得分比教师最优着差 >2/3/5 点；regret=nextroot口径(有再搜索偏差), fair=同轮分析口径', flush=True)
    byname = {r['model']: r for r in summ}
    for r in sorted(summ, key=lambda z: 0 if z['model'] == rdir.name else 1):
        role = '候选' if r['model'] == rdir.name else '对手'
        print(f'\n{role}  {short_name(r["model"])}', flush=True)
        print(f'  对局          {r["games"]}', flush=True)
        print(f'  手数          {r["moves"]}', flush=True)
        print(f'  >2pt 恶手     {fmt(r["gt2"])}   ±95%CI {100 * r["gt2_ci95"]:.1f}   [nextroot]', flush=True)
        print(f'  平均 regret   {r["mean_regret"]:.2f}   [nextroot]', flush=True)
        print(f'  >2pt 恶手     {fmt(r["gt2_fair"])}  >3pt {fmt(r["gt3_fair"])}  >5pt {fmt(r["gt5_fair"])}   [fair, n={r["fair_n"]}]', flush=True)
        print(f'  平均 regret   {r["mean_regret_fair"] if r["mean_regret_fair"] is not None else float("nan"):.2f}   [fair]', flush=True)
        print(f'  执黑 >2pt     {fmt(r["gt2_black"])}   [nextroot]', flush=True)
        print(f'  执白 >2pt     {fmt(r["gt2_white"])}   [nextroot]', flush=True)
    cand = byname.get(rdir.name)
    opps = [v for k, v in byname.items() if k != rdir.name]
    if cand is not None and opps:
        opp = opps[0]
        d = cand['gt2'] - opp['gt2'] if (cand['gt2'] is not None and opp['gt2'] is not None) else None
        if d is not None:
            se = math.sqrt((cand['gt2_ci95'] / 1.96) ** 2 + (opp['gt2_ci95'] / 1.96) ** 2)
            if cand['gt2'] == 0 and opp['gt2'] == 0:
                verdict = '双方 >2pt 均为 0%，教师分辨率下无法区分'
            elif abs(d) < 1.96 * se:
                verdict = f'候选与对手 >2pt 差 {d * 100:+.1f}pt，95%CI 重叠，无明显差异'
            elif d < 0:
                verdict = f'候选 >2pt 比对手低 {-d * 100:.1f}pt，明显更好'
            else:
                verdict = f'候选 >2pt 比对手高 {d * 100:.1f}pt，明显更差'
            print(f'\n结论: {verdict}', flush=True)

    payload = {'round_dir': rdir.name, 'step': step, 'protocol': proto,
               'settings': {'visits': a.visits, 'max_turn': a.max_turn},
               'games': len(games), 'moves_analyzed': len(rows), 'new_analyzed': added,
               'summary': summ, 'raw': rows}
    Path(a.out).write_text(json.dumps(payload, indent=2))
    print('json', a.out, flush=True)
    return 0


if __name__ == '__main__':
    main()