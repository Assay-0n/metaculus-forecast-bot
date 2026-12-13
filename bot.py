#!/usr/bin/env python3
"""metaculus-forecast-bot: a small, self-contained forecasting bot for Metaculus bot tournaments.

  python3 bot.py                    loop: poll the tournaments, forecast each newly opened question once
  python3 bot.py --once             one poll now
  python3 bot.py --test <post_id>   forecast one post and submit it (e.g. a question in the bot testing area)
  python3 bot.py --dry  <post_id>   same, but print the payload instead of submitting

Each question gets one or more independent research-and-forecast passes from an LLM that can only search and read
the web, run in an empty working directory. The answer is parsed into Metaculus's forecast payload, checked
against the server's validation rules, submitted, and followed by a private comment with the reasoning.
No human in the loop.

Configuration (environment variables):
  METACULUS_TOKEN   bot account API token (required)
  TOURNAMENTS       comma-separated project ids to cover, besides the live MiniBench round (default: none)
  ENSEMBLE          "project_id:passes,..." independent passes per question for those projects (default: 1 pass)
  REFRESH_DAYS      "project_id:days,..." re-forecast open questions in these projects this often
  CALL_BUDGET       LLM calls per UTC day across every project (default 44)
  BOT_STATE_DIR     where the log, state file and STOP file live (default ./state)
  FORECAST_MODEL    model name passed to the CLI (default "opus")
  BOT_END           ISO date after which the loop exits (default 2027-12-31)
Create the file $BOT_STATE_DIR/STOP to pause it.

License: MIT.
"""
import json, os, re, sys, time, math, shutil, subprocess, datetime as dt, urllib.request, urllib.error


def _pairs(s):
    out = {}
    for part in filter(None, (s or '').split(',')):
        k, v = part.split(':'); out[int(k)] = int(v)
    return out


DIR = os.path.abspath(os.environ.get('BOT_STATE_DIR', 'state'))
LOG, STATE, STOP = f"{DIR}/bot.log", f"{DIR}/state.json", f"{DIR}/STOP"
WORK = os.path.join(DIR, 'llm-work')   # empty working dir for the model: nothing local reaches it
API = "https://www.metaculus.com/api"
UA = 'metaculus-forecast-bot'
FIXED = [int(x) for x in filter(None, os.environ.get('TOURNAMENTS', '').split(','))]
REFRESH_DAYS = _pairs(os.environ.get('REFRESH_DAYS'))
CALL_TIMEOUT, POLL = 30 * 60, 600
ENSEMBLE = _pairs(os.environ.get('ENSEMBLE'))
CALL_BUDGET = int(os.environ.get('CALL_BUDGET', 44))
FE_SOLO_BELOW = 10                   # once fewer calls than this remain today, every question gets 1 pass
MIN_LEFT = dt.timedelta(minutes=25)  # don't start a question that closes sooner than this
END = dt.datetime.fromisoformat(os.environ.get('BOT_END', '2027-12-31')).replace(tzinfo=dt.timezone.utc)
MODEL = os.environ.get('FORECAST_MODEL', 'opus')
CLAUDE = shutil.which('claude') or os.path.expanduser('~/.local/bin/claude')


def now(): return dt.datetime.now(dt.timezone.utc)


def log(msg):
    line = f"{now().strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    os.makedirs(DIR, exist_ok=True)
    with open(LOG, 'a') as f: f.write(line + '\n')


def jload(p, d):
    try: return json.load(open(p))
    except (FileNotFoundError, json.JSONDecodeError): return d


def jsave(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + '.tmp'
    with open(tmp, 'w') as f: json.dump(o, f, indent=1)
    os.replace(tmp, p)


def token():
    t = os.environ.get('METACULUS_TOKEN')
    if not t: sys.exit('set METACULUS_TOKEN to the bot account API token')
    return t


def http(method, path, body=None, timeout=90, tries=3):
    h = {'User-Agent': UA, 'Content-Type': 'application/json', 'Accept': 'application/json',
         'Authorization': f"Token {token()}"}
    for i in range(tries):
        req = urllib.request.Request(API + path, data=None if body is None else json.dumps(body).encode(),
                                     headers=h, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read(); return r.status, (json.loads(raw) if raw else None)
        except urllib.error.HTTPError as e:
            raw = e.read()
            if e.code in (429, 502, 503, 504) and i < tries - 1: time.sleep(20 * (i + 1)); continue
            try: return e.code, json.loads(raw)
            except Exception: return e.code, raw[:400].decode('utf-8', 'replace')
        except Exception as e:     # timeouts, IncompleteRead on big pages
            if i < tries - 1: time.sleep(10 * (i + 1)); continue
            return 0, f"{type(e).__name__}: {e}"


# ---------- what is open ----------
def projects():
    ids = list(FIXED)
    code, ts = http('GET', '/projects/tournaments/')
    if code == 200 and isinstance(ts, list):
        for t in ts:
            if t.get('is_ongoing') and 'minibench' in (t.get('slug') or '').lower() + (t.get('name') or '').lower():
                ids.append(t['id'])
    code, mb = http('GET', '/projects/tournaments/minibench/')   # a question_series; the slug follows the live round
    if code == 200 and isinstance(mb, dict) and mb.get('id'): ids.append(mb['id'])
    return sorted(set(ids))


def open_questions():
    out = []
    for pid in projects():
        code, d = http('GET', f"/posts/?tournaments={pid}&statuses=open&limit=50&with_cp=false")
        if code != 200 or not isinstance(d, dict):
            log(f"list {pid} failed ({code}): {str(d)[:150]}"); continue
        for p in d.get('results', []):
            q = p.get('question')
            if q and q.get('type') in ('binary', 'numeric', 'discrete', 'multiple_choice'):
                out.append((pid, p))
    return out


# ---------- prompt ----------
SYSTEM = """You are a careful, well-calibrated forecaster competing in a forecasting tournament scored by log score
relative to other forecasters. Your job: research one question on the live web and give your best probability
or distribution. Work like a superforecaster:
- Read the resolution criteria and fine print literally. Resolution is decided only by what they say.
- Find the latest facts: today's news, the resolution source's most recent data, official schedules.
- Take the outside view first (base rates, how often such things happen in this much time), then adjust for
  the specifics. Remember that the status quo usually holds over short windows, and count the time left.
- For numeric questions, anchor on the latest value of the series and its typical move over the horizon;
  make the tails wide enough for surprises, but put the bulk where the evidence is.
- For traded prices, yields, spreads and exchange rates, size the spread from volatility, not from feel: find the
  latest value and the recent typical daily move (realized volatility, sigma), let t = trading days until the
  value is fixed, and set the 10th-90th percentiles near latest x (1 -/+ 1.28 x sigma x sqrt(t)) and the
  1st-99th near (1 -/+ 2.33 x sigma x sqrt(t)), then widen both by about 20% for fat tails. Center on the latest
  value unless there is a known scheduled shift. A yes/no question on such a price crossing a level follows from
  the same distribution: P(above K) is about Phi(ln(latest/K) / (sigma x sqrt(t))).
- Check what time and which data release the resolution uses; a value already published may decide it.
- Be decisive when the evidence is strong, and don't push to extremes when it isn't.
Do not ask questions. Do not refuse. Finish with the required JSON block."""

FORMATS = {
    'binary': '{"probability": <number between 0.01 and 0.99: P(question resolves Yes)>, "rationale": "<summary>"}',
    'multiple_choice': '{"probabilities": {<every option string exactly as given>: <probability>, ...}, "rationale": "<summary>"}  (probabilities sum to 1)',
    'numeric': '{"percentiles": {"1": v, "5": v, "10": v, "20": v, "30": v, "40": v, "50": v, "60": v, "70": v, "80": v, "90": v, "95": v, "99": v}, "rationale": "<summary>"}  (values in the question\'s units, strictly increasing)',
}


def prompt(p):
    q = p['question']; typ = q['type']
    sc = q.get('scaling') or {}
    lines = [f"Today is {now().strftime('%Y-%m-%d %H:%M UTC')}.", '', f"QUESTION: {p['title']}", '',
             f"Question type: {typ}"]
    if typ == 'multiple_choice':
        lines.append(f"Options (use these exact strings as keys): {json.dumps(q['options'])}")
    if typ in ('numeric', 'discrete'):
        lo, hi = sc.get('nominal_min', sc.get('range_min')), sc.get('nominal_max', sc.get('range_max'))
        lines.append(f"Unit: {q.get('unit') or '(none given)'}")
        lines.append(f"Question range: {lo} to {hi}. Lower bound {'open: values below ' + str(lo) + ' are possible' if q.get('open_lower_bound') else 'closed: the value cannot be below ' + str(lo)}; "
                     f"upper bound {'open: values above ' + str(hi) + ' are possible' if q.get('open_upper_bound') else 'closed: the value cannot be above ' + str(hi)}.")
        if typ == 'discrete': lines.append("The outcome is one of a discrete set of values within that range.")
        if sc.get('zero_point') is not None: lines.append("The question uses a logarithmic scale.")
    lines += ['', f"Opened for forecasting: {q.get('open_time')}. Closes for forecasting: {q.get('scheduled_close_time')}. "
              f"Resolves: {q.get('scheduled_resolve_time')}.", '',
              'RESOLUTION CRITERIA:', q.get('resolution_criteria') or '(none)', '',
              'FINE PRINT:', q.get('fine_print') or '(none)', '',
              'BACKGROUND:', (q.get('description') or '(none)')[:6000], '',
              'Research before answering: run at least three web searches (the latest news from the past week, the',
              'resolution source\'s current value or status, and a base rate), fetch the most relevant pages, then reason it through.',
              'End your answer with exactly one fenced ```json block in this format:',
              FORMATS['numeric' if typ in ('numeric', 'discrete') else typ],
              'The rationale is 4-10 sentences: the key evidence (with dates), the base rate, and why you landed on this number.']
    return '\n'.join(lines)


def ask(p):
    os.makedirs(WORK, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('CLAUDE', 'AI_AGENT', 'MCP'))}
    cmd = [CLAUDE, '-p', prompt(p), '--model', MODEL, '--output-format', 'json', '--tools', 'WebSearch,WebFetch',
           '--allowedTools', 'WebSearch,WebFetch', '--strict-mcp-config', '--setting-sources', '',
           '--no-session-persistence', '--system-prompt', SYSTEM]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=WORK, env=env, capture_output=True, text=True, timeout=CALL_TIMEOUT)
    took = time.time() - t0
    try: out = json.loads(r.stdout)
    except json.JSONDecodeError: raise RuntimeError(f"claude exit {r.returncode}: {(r.stdout or r.stderr)[-300:]}")
    text = out.get('result') or ''
    m = re.findall(r'```json\s*(\{.*?\})\s*```', text, re.S) or re.findall(r'(\{[^{}]*"rationale".*\})', text, re.S)
    if not m: raise RuntimeError(f"no json block (exit {r.returncode}, {took:.0f}s): {text[-300:]}")
    ans = json.loads(m[-1])
    return ans, {'secs': round(took), 'turns': out.get('num_turns'), 'cost_equiv': out.get('total_cost_usd')}


# ---------- payloads ----------
def cdf_from_percentiles(pcts, q):
    sc = q['scaling']; grid = sc['continuous_range']; n = len(grid) - 1
    pts = sorted((float(v), float(k) / 100) for k, v in pcts.items())
    if q['type'] == 'discrete':                         # "50: 3" means P(X <= 3) >= .5: ties keep the top p,
        half = (grid[1] - grid[0]) / 2                   # and each value sits on its bin's upper edge
        best = {}
        for x, pr in pts: best[x] = max(best.get(x, 0), pr)
        pts = sorted((x + half, pr) for x, pr in best.items())
    xs, ps = [], []
    for x, pr in pts:                                   # force strictly increasing values and probabilities
        if xs and (x <= xs[-1] or pr <= ps[-1]): continue
        xs.append(x); ps.append(pr)
    if len(xs) < 3: raise ValueError(f"too few usable percentiles: {pcts}")
    logx = sc.get('zero_point') is not None and xs[0] > 0
    T = (lambda v: math.log(max(v, 1e-12))) if logx else (lambda v: v)
    X = [T(x) for x in xs]
    s_lo = max((X[1] - X[0]) / max(math.log(ps[1] / ps[0]), 1e-6), 1e-9)
    s_hi = max((X[-1] - X[-2]) / max(math.log((1 - ps[-2]) / (1 - ps[-1])), 1e-6), 1e-9)

    def F(v):
        t = T(v)
        if t <= X[0]: return ps[0] * math.exp(-(X[0] - t) / s_lo)
        if t >= X[-1]: return 1 - (1 - ps[-1]) * math.exp(-(t - X[-1]) / s_hi)
        for i in range(len(X) - 1):
            if X[i] <= t <= X[i + 1]:
                return ps[i] + (ps[i + 1] - ps[i]) * (t - X[i]) / (X[i + 1] - X[i])
    raw = [F(g) for g in grid]
    olo, ohi = q.get('open_lower_bound'), q.get('open_upper_bound')
    a = min(max(raw[0], 0.001), 0.3) if olo else 0.0
    b = max(min(raw[-1], 0.999), 0.7) if ohi else 1.0
    span = raw[-1] - raw[0]
    H = [(r - raw[0]) / span if span > 1e-9 else i / n for i, r in enumerate(raw)]
    m = 0.03                                             # uniform floor: every bin keeps >= m/n of the inner mass
    H = [(1 - m) * h + m * i / n for i, h in enumerate(H)]
    L = 0.2 * 200 / n * 0.95
    for _ in range(400):                                 # smooth any bin above the max-step rule
        d = [H[i + 1] - H[i] for i in range(n)]
        if max(d) * (b - a) <= L: break
        d = [0.25 * d[max(i - 1, 0)] + 0.5 * d[i] + 0.25 * d[min(i + 1, n - 1)] for i in range(n)]
        s = sum(d); d = [x / s for x in d]
        H = [0.0]
        for x in d: H.append(H[-1] + x)
    cdf = [round(a + (b - a) * h, 8) for h in H]
    cdf[0] = round(a, 8) if olo else 0.0
    cdf[-1] = round(b, 8) if ohi else 1.0
    return cdf


def validate_cdf(cdf, q):
    n = len(q['scaling']['continuous_range']) - 1
    if len(cdf) != n + 1: return f"len {len(cdf)} != {n + 1}"
    st = [y - x for x, y in zip(cdf, cdf[1:])]
    if min(st) < 0.01 / n - 1e-12: return f"min step {min(st):.2e}"
    if max(st) > 0.2 * 200 / n + 1e-12: return f"max step {max(st):.3f}"
    if q.get('open_lower_bound') and cdf[0] < 0.001: return 'cdf[0] < 0.001'
    if not q.get('open_lower_bound') and cdf[0] != 0: return 'closed lower needs 0'
    if q.get('open_upper_bound') and cdf[-1] > 0.999: return 'cdf[-1] > 0.999'
    if not q.get('open_upper_bound') and cdf[-1] != 1: return 'closed upper needs 1'
    return None


def payload(q, ans):
    typ = q['type']
    if typ == 'binary':
        pr = min(max(float(ans['probability']), 0.015), 0.985)
        return {'question': q['id'], 'probability_yes': round(pr, 4)}, f"P(Yes) = {pr:.1%}"
    if typ == 'multiple_choice':
        got = {str(k).strip(): float(v) for k, v in ans['probabilities'].items()}
        opts = q['options']
        probs = {o: max(got.get(o, got.get(o.strip(), 0.0)), 0.0) for o in opts}
        missing = [o for o in opts if o not in got]
        if len(missing) == len(opts): raise ValueError(f"no option matched: {list(got)[:5]}")
        tot = sum(probs.values()) or 1.0
        probs = {o: max(v / tot, 0.01) for o, v in probs.items()}
        tot = sum(probs.values()); probs = {o: round(v / tot, 6) for o, v in probs.items()}
        drift = round(1 - sum(probs.values()), 6); top = max(probs, key=probs.get); probs[top] = round(probs[top] + drift, 6)
        return ({'question': q['id'], 'probability_yes_per_category': probs},
                '; '.join(f"{o}: {v:.0%}" for o, v in probs.items()))
    cdf = cdf_from_percentiles(ans['percentiles'], q)
    err = validate_cdf(cdf, q)
    if err: raise ValueError(f"cdf invalid: {err}")
    pc = ans['percentiles']
    return ({'question': q['id'], 'continuous_cdf': cdf},
            f"median {pc.get('50')}, 80% interval {pc.get('10')} to {pc.get('90')}")


# ---------- one question ----------
def grid_q(cdf, grid, pr):
    for i in range(1, len(cdf)):
        if cdf[i] >= pr:
            f = (pr - cdf[i - 1]) / max(cdf[i] - cdf[i - 1], 1e-12)
            return grid[i - 1] + f * (grid[i] - grid[i - 1])
    return grid[-1]


def combine(q, bodies):
    """Average of independent passes: probabilities for binary / MC, pointwise CDF mean for numeric (stays valid)."""
    k = len(bodies); typ = q['type']
    if k == 1: b = bodies[0]
    elif typ == 'binary':
        b = {'question': q['id'], 'probability_yes': round(sum(x['probability_yes'] for x in bodies) / k, 4)}
    elif typ == 'multiple_choice':
        pr = {o: sum(x['probability_yes_per_category'][o] for x in bodies) / k for o in q['options']}
        pr = {o: round(v, 6) for o, v in pr.items()}; top = max(pr, key=pr.get); pr[top] = round(pr[top] + 1 - sum(pr.values()), 6)
        b = {'question': q['id'], 'probability_yes_per_category': pr}
    else:
        cdfs = [x['continuous_cdf'] for x in bodies]
        b = {'question': q['id'], 'continuous_cdf': [round(sum(c[i] for c in cdfs) / k, 8) for i in range(len(cdfs[0]))]}
    if typ == 'binary': summ = f"P(Yes) = {b['probability_yes']:.1%}"
    elif typ == 'multiple_choice': summ = '; '.join(f"{o}: {v:.0%}" for o, v in b['probability_yes_per_category'].items())
    else:
        g, c = q['scaling']['continuous_range'], b['continuous_cdf']
        if validate_cdf(c, q): raise ValueError(f"combined cdf invalid: {validate_cdf(c, q)}")
        summ = f"median {grid_q(c, g, .5):.4g}, 80% interval {grid_q(c, g, .1):.4g} to {grid_q(c, g, .9):.4g}"
    return b, summ


def do_post(p, dry=False, n=1):
    q = p['question']
    bodies, notes, infos = [], [], []
    for i in range(n):
        try:
            ans, info = ask(p)
            body, summary = payload(q, ans)
        except Exception as e:
            log(f"pass {i + 1}/{n} on {p['id']} failed: {type(e).__name__}: {str(e)[:200]}"); continue
        bodies.append(body); infos.append(info)
        notes.append((summary, str(ans.get('rationale', '')).strip()))
    if not bodies: raise RuntimeError('all passes failed')
    body, summary = combine(q, bodies)
    if len(notes) == 1: comment = f"Forecast: {summary}.\n\n{notes[0][1]}"
    else:
        comment = f"Forecast: {summary} (average of {len(notes)} independent research passes).\n\n" + \
                  '\n\n'.join(f"Pass {i + 1} ({s}): {r}" for i, (s, r) in enumerate(notes))
    info = {'passes': len(infos), 'secs': sum(x['secs'] for x in infos), 'cost_equiv': round(sum(x['cost_equiv'] or 0 for x in infos), 3)}
    if dry:
        log(f"DRY {p['id']} {q['type']}: {summary} | {info}")
        print(json.dumps({'payload': {k: (v if k != 'continuous_cdf' else f'[{len(v)} pts]') for k, v in body.items()}, 'comment': comment}, indent=1))
        return 'dry'
    code, r = http('POST', '/questions/forecast/', [body])
    if code not in (200, 201, 204):
        log(f"post {p['id']} q{q['id']} FAILED {code}: {str(r)[:200]}"); return f"fail {code}"
    c2, r2 = http('POST', '/comments/create/', {'text': comment[:9000], 'parent': None, 'included_forecast': True,
                                               'is_private': True, 'on_post': p['id']})
    log(f"posted {p['id']} q{q['id']} {q['type']}: {summary} | comment {c2} | {info} | {p['title'][:70]}")
    return 'ok' if c2 in (200, 201) else f"ok, comment {c2}"


def poll(state):
    if os.path.exists(STOP): return
    day = now().strftime('%Y-%m-%d')
    qs = sorted(open_questions(), key=lambda t: t[1]['question'].get('scheduled_close_time') or '')  # closing soonest first
    for pid, p in qs:
        q = p['question']; key = str(q['id'])
        prev = state['done'].get(key)
        if prev and pid in REFRESH_DAYS and isinstance(prev, dict) and prev.get('at') and \
                now() - dt.datetime.fromisoformat(prev['at']) > dt.timedelta(days=REFRESH_DAYS[pid]):
            state['done'].pop(key); state['tries'].pop(key, None); prev = None     # time to update it
        if prev: continue
        mf = q.get('my_forecasts') or {}
        if mf.get('latest') or mf.get('history'):
            state['done'][key] = 'had forecast'; continue
        close = dt.datetime.fromisoformat(q['scheduled_close_time'].replace('Z', '+00:00'))
        if close - now() < MIN_LEFT: continue
        ck = f"{day}:calls"; left = CALL_BUDGET - state['calls'].get(ck, 0)
        n = ENSEMBLE.get(pid, 1) if left >= FE_SOLO_BELOW else 1
        if left < 1:
            log(f"daily call budget {CALL_BUDGET} used; skipping {p['id']}"); continue
        tries = state['tries'].get(key, 0)
        if tries >= 2: continue
        state['tries'][key] = tries + 1
        state['calls'][ck] = state['calls'].get(ck, 0) + n
        jsave(STATE, state)
        try:
            res = do_post(p, n=n)
        except Exception as e:
            log(f"error on {p['id']} ({pid}): {type(e).__name__}: {str(e)[:300]}"); res = None
        if res and res.startswith('ok'):
            state['done'][key] = {'post': p['id'], 'project': pid, 'at': now().isoformat(), 'res': res}
        jsave(STATE, state)


def main():
    a = sys.argv[1:]
    state = jload(STATE, {'done': {}, 'calls': {}, 'tries': {}})
    if a and a[0] in ('--test', '--dry'):
        code, p = http('GET', f"/posts/{a[1]}/")
        if code != 200: sys.exit(f"get post {a[1]}: {code} {str(p)[:200]}")
        n = int(a[2]) if len(a) > 2 else 1
        print(do_post(p, dry=(a[0] == '--dry'), n=n)); return
    log(f"start pid {os.getpid()} model={MODEL} call_budget={CALL_BUDGET}/day ensemble={ENSEMBLE}")
    while True:
        try: poll(state)
        except Exception as e: log(f"poll error: {type(e).__name__}: {e}")
        state['heartbeat'] = now().isoformat(); state['pid'] = os.getpid()
        jsave(STATE, state)
        if '--once' in a or now() >= END: break
        time.sleep(POLL)
    log('stop')


if __name__ == '__main__':
    main()
