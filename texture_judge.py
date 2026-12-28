r"""
texture_judge.py - 芭樂質地 / 口感判斷 (2026-12-08)

只判斷「質地軸」：硬脆 <-> 偏軟 (硬度、脆度、芯柔軟度一起變)。
甜度、澀度、濃郁度和敲擊聲無相關，這支程式不判斷。

用法 (放在和 tap_features.py 同一個資料夾):
  py texture_judge.py calibrate                 用自己的資料 + ratings.csv 建模型 (texture_model.json) 並驗證
  py texture_judge.py judge G18                 判斷一顆 (從 measurements\ 找 fruit_id=G18 的錄音)
  py texture_judge.py judge G18 --baseline CTRL08   加上當天桌面基準
  py texture_judge.py compare G18 G19           同一時段比兩顆，哪顆比較硬脆 (最可靠)
  py texture_judge.py check-rejected            用 measurements_rejected\ 測品質檢查擋不擋得住
  py texture_judge.py test-other                用 sample\ 裡的 G01/G02 (指腹) 和同學 G11-G14 測換人、換敲法

共通選項 (寫在子指令後面):
  --data measurements sample    要掃的資料夾 (預設 measurements 和 sample)
  --model texture_model.json
  例: py texture_judge.py judge G18 --data measurements

需要: numpy, scipy；同一個資料夾要有 tap_features.py
"""

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

import tap_features as tf

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "texture_cache.json")

# ---------- 品質檢查 (和 capture_auto.py 預設一樣) ----------
MIN_TAPS, MAX_TAPS, MAX_NOISE = 3, 6, 1
MAX_PEAK_CV, MAX_C30_CV = 40.0, 20.0
PEAK_RANGE = 2.0          # 該筆音量要在這顆中位數的 1/2 ~ 2 倍
MIN_SNR, MAX_TAIL = 8.0, 1.0

# ---------- 判斷用 ----------
DAY_DRIFT = 0.13          # 跨天桌面基準漂移 (CTRL03 -> CTRL04)
CONF_HIGH, CONF_MID = 0.10, 0.05   # 離門檻多遠算高 / 中信心 (比例)


# ================================================================ 讀資料
def find_samples(roots):
    """同一筆錄音 (資料夾名稱一樣) 若在 measurements 和 sample 都有，只算一次"""
    out, seen = [], set()
    for root in roots:
        root = root if os.path.isabs(root) else os.path.join(HERE, root)
        found = []
        for d, _, files in os.walk(root):
            if "audio.wav" in files and "meta.json" in files:
                found.append(d)
        for d in sorted(found):
            name = os.path.basename(d)
            if name not in seen:
                seen.add(name)
                out.append(d)
    return out


def load_cache():
    try:
        with open(CACHE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def cv_pct(v):
    v = np.asarray(v, float)
    return float(np.std(v, ddof=1) / np.mean(v) * 100) if len(v) >= 2 else 0.0


def analyze_recording(folder, cache):
    """一筆錄音 -> 每下的特徵 + 品質檢查結果 (有快取，第二次很快)"""
    wav = os.path.join(folder, "audio.wav")
    key = os.path.abspath(folder)
    stamp = os.path.getmtime(wav)
    hit = cache.get(key)
    if hit and hit.get("mtime") == stamp:
        return hit
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    taps = tf.analyze_sample(folder, MIN_SNR, MAX_TAIL)
    kept = [t for t in taps if t["kept"] and not math.isnan(t["c30"])]
    noisy = [t for t in taps if not t["kept"] and t["reason"] not in ("end", "start")]
    reasons = []
    if len(kept) < MIN_TAPS:
        reasons.append(f"乾淨的敲擊只有 {len(kept)} 下")
    if len(kept) > MAX_TAPS:
        reasons.append(f"敲了 {len(kept)} 下，太多")
    if len(noisy) > MAX_NOISE:
        reasons.append(f"雜訊候選 {len(noisy)} 個")
    if len(kept) >= 2 and cv_pct([t["peak"] for t in kept]) > MAX_PEAK_CV:
        reasons.append("力道不一致")
    if len(kept) >= 2 and cv_pct([t["c30"] for t in kept]) > MAX_C30_CV:
        reasons.append("聲音不穩")
    rec = {
        "mtime": stamp,
        "folder": key,
        "fruit_id": meta.get("fruit_id", ""),
        "support": meta.get("support", ""),
        "tap_method": meta.get("tap_method", ""),
        "saved_at": meta.get("saved_at", ""),
        "was_rejected": "rejected" in key.replace("\\", "/").split("/")[-2],
        "n_kept": len(kept),
        "c30": float(np.median([t["c30"] for t in kept])) if kept else None,
        "peak": float(np.median([t["peak"] for t in kept])) if kept else None,
        "reasons": reasons,
    }
    cache[key] = rec
    return rec


def load_all(roots):
    cache = load_cache()
    recs = []
    folders = find_samples(roots)
    new = 0
    for d in folders:
        before = len(cache)
        try:
            recs.append(analyze_recording(d, cache))
        except Exception as e:
            print(f"[跳過] {d}: {e}")
        if len(cache) > before:
            new += 1
            if new % 50 == 0:
                print(f"  已分析新錄音 {new} 筆...", file=sys.stderr)
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(cache, f)
    return recs


def volume_check(recs):
    """同一顆裡音量離中位數超過 2 倍 -> 距離或敲法變了，標成不合格"""
    ok = [r for r in recs if not r["reasons"] and r["peak"]]
    if len(ok) >= 3:
        med = float(np.median([r["peak"] for r in ok]))
        for r in ok:
            ratio = r["peak"] / med
            if ratio > PEAK_RANGE or ratio < 1 / PEAK_RANGE:
                r["reasons"] = r["reasons"] + [f"音量是這顆中位數的 {ratio:.1f} 倍"]
    return recs


def fruit_stats(recs, fruit_id, include_rejected=False):
    rs = [r for r in recs if r["fruit_id"] == fruit_id
          and (include_rejected or not r["was_rejected"])]
    # 同一個編號可能有不同敲法 / 擺放 (例如 sample\G03 舊資料是 knuckle)，
    # 只取一組：優先指背敲 (knuckle_back)，其次筆數最多的那組
    groups = defaultdict(list)
    for r in rs:
        groups[(r["support"], r["tap_method"])].append(r)
    if not groups:
        return None
    pick = max(groups, key=lambda g: (g[1] == "knuckle_back", len(groups[g])))
    rs = groups[pick]
    rs.sort(key=lambda r: r["saved_at"])
    rs = volume_check([dict(r) for r in rs])
    good = [r for r in rs if not r["reasons"] and r["c30"]]
    if not good:
        return None
    v = np.array([r["c30"] for r in good])
    # 去掉最高、最低各 10% 再平均 (抵抗偶爾一筆敲歪)
    k = int(len(v) * 0.1)
    vs = np.sort(v)
    mean = float(vs[k:len(vs) - k].mean()) if len(vs) - 2 * k >= 2 else float(v.mean())
    se = float(v.std(ddof=1) / math.sqrt(len(v)) / mean) if len(v) >= 2 else float("nan")
    drift = None
    if len(v) >= 8:
        r, p = stats.pearsonr(np.arange(len(v)), v)
        h = len(v) // 2
        change = v[h:].mean() / v[:h].mean() - 1
        if p < 0.05 and abs(change) > 0.05:
            drift = change
    return {"fruit_id": fruit_id, "n_total": len(rs), "n_good": len(good),
            "n_taps": sum(r["n_kept"] for r in good), "c30": mean, "se": se,
            "values": v.tolist(), "drift": drift,
            "date": good[0]["saved_at"][:10], "support": good[0]["support"],
            "tap_method": good[0]["tap_method"]}


def baseline_c30(recs, ids):
    vals = [fruit_stats(recs, b) for b in ids.split("+") if b]
    vals = [v["c30"] for v in vals if v]
    return float(np.mean(vals)) if vals else None


# ================================================================ 評分
def load_ratings(path):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("硬度", "脆度", "芯柔軟度"):
            r[k] = float(r[k])
        # 質地指數：0 = 很軟，10 = 很硬脆 (三項平均；芯柔軟度反過來)
        r["index"] = (r["硬度"] + r["脆度"] + (10 - r["芯柔軟度"])) / 3
    return rows


def label(index):
    return "硬脆" if index >= 5 else "偏軟"


# ================================================================ 模型
def fit(xs, ys, labels):
    xs, ys = np.asarray(xs), np.asarray(ys)
    slope, icpt = np.polyfit(xs, ys, 1)
    hard = [x for x, l in zip(xs, labels) if l == "硬脆"]
    soft = [x for x, l in zip(xs, labels) if l == "偏軟"]
    if hard and soft and min(hard) > max(soft):
        thr = math.sqrt(min(hard) * max(soft))          # 兩群中間 (幾何平均)
    else:
        thr = float((5 - icpt) / slope)                  # 分不開 -> 用回歸線上指數 5 的位置
    resid = ys - (slope * xs + icpt)
    rmse = float(math.sqrt(np.sum(resid ** 2) / max(1, len(xs) - 2)))
    return {"slope": float(slope), "intercept": float(icpt), "threshold": float(thr), "rmse": rmse}


def classify(value, thr, extra_unc=0.0):
    margin = value / thr - 1
    if abs(margin) < CONF_MID + extra_unc / 2:
        return "中間 (分不出來)", "低", margin
    verdict = "硬脆" if margin > 0 else "偏軟"
    conf = "高" if abs(margin) >= CONF_HIGH + extra_unc / 2 else "中"
    return verdict, conf, margin


def cmd_calibrate(args):
    recs = load_all(args.data)
    ratings = [r for r in load_ratings(args.ratings) if r["use"] == "fit"]
    rows = []
    for r in ratings:
        s = fruit_stats(recs, r["fruit_id"])
        if not s:
            print(f"[沒有資料] {r['fruit_id']}")
            continue
        b = baseline_c30(recs, r["baseline_id"]) if r["baseline_id"] else None
        rows.append({**r, **s, "ratio": s["c30"] / b if b else None})
    xs = [r["c30"] for r in rows]
    ys = [r["index"] for r in rows]
    labs = [label(r["index"]) for r in rows]
    m = fit(xs, ys, labs)
    rr = [r for r in rows if r["ratio"]]
    mr = fit([r["ratio"] for r in rr], [r["index"] for r in rr], [label(r["index"]) for r in rr]) if len(rr) >= 4 else None

    print(f"\n建模用 {len(rows)} 顆：質地指數 = (硬度 + 脆度 + (10 - 芯柔軟度)) / 3，>= 5 算硬脆")
    print(f"{'芭樂':<6}{'日期':<12}{'c30':>6}{'誤差%':>7}{'筆數':>5}{'指數':>6}  分類   {'桌面比':>6}")
    for r in rows:
        ratio = f"{r['ratio']:.2f}" if r["ratio"] else "-"
        print(f"{r['fruit_id']:<6}{r['date']:<12}{r['c30']:>6.0f}{r['se']*100:>7.1f}"
              f"{r['n_good']:>5}{r['index']:>6.1f}  {label(r['index'])}   {ratio:>6}")
    print(f"\n門檻 c30 = {m['threshold']:.0f} Hz；指數 ≈ {m['slope']:.4f} × c30 {m['intercept']:+.2f}"
          f" (誤差約 ±{m['rmse']:.1f})")
    if mr:
        print(f"門檻 c30 / 桌面 = {mr['threshold']:.2f} (只有 {len(rr)} 顆有基準)")

    # ---- 留一驗證：每次拿掉一顆，用其他顆建模再猜它 ----
    print("\n留一驗證 (拿掉一顆建模，再判斷那顆)：")
    hit, errs = 0, []
    for i, r in enumerate(rows):
        others = [j for j in range(len(rows)) if j != i]
        mi = fit([xs[j] for j in others], [ys[j] for j in others], [labs[j] for j in others])
        verdict, conf, margin = classify(r["c30"], mi["threshold"])
        pred = mi["slope"] * r["c30"] + mi["intercept"]
        errs.append(pred - r["index"])
        ok = verdict.startswith(labs[i])
        hit += ok
        print(f"  {r['fruit_id']}: 實際 {labs[i]} ({r['index']:.1f}) -> 判 {verdict} 信心{conf}"
              f" 指數 {pred:.1f} {'✔' if ok else '✘'}")
    print(f"  分類對 {hit}/{len(rows)}；指數誤差 RMSE {math.sqrt(np.mean(np.square(errs))):.2f}")

    # ---- 同時段兩兩比較 ----
    print("\n同一天兩兩比較 (聲音順序 vs 口感順序)：")
    agree = total = 0
    by_day = defaultdict(list)
    for r in rows:
        by_day[r["date"]].append(r)
    for day, rs in sorted(by_day.items()):
        for a in range(len(rs)):
            for b in range(a + 1, len(rs)):
                A, B = rs[a], rs[b]
                if A["index"] == B["index"]:
                    continue
                t = stats.ttest_ind(A["values"], B["values"], equal_var=False)
                same = (A["c30"] > B["c30"]) == (A["index"] > B["index"])
                total += 1
                agree += same
                print(f"  {day} {A['fruit_id']} vs {B['fruit_id']}: c30 差 "
                      f"{(A['c30']/B['c30']-1)*100:+.0f}% (p {t.pvalue:.1g})，口感 "
                      f"{A['index']:.1f} vs {B['index']:.1f} {'✔' if same else '✘'}")
    print(f"  一致 {agree}/{total}")

    model = {"made": rows[-1]["date"] if rows else "", "n_fruits": len(rows),
             "c30": m, "ratio": mr, "day_drift": DAY_DRIFT,
             "c30_range": [min(xs), max(xs)],
             "note": "只判斷質地軸 (硬脆 <-> 偏軟)；跨天絕對值誤差大，同時段比較最可靠"}
    with open(args.model, "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False, indent=2)
    print(f"\n模型存到 {args.model}")


def load_model(path):
    if not os.path.exists(path):
        sys.exit(f"找不到 {path}，請先執行: py texture_judge.py calibrate")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def describe(s, model, base=None):
    m = model["c30"]
    lines = [f"{s['fruit_id']}  ({s['date']}，合格 {s['n_good']}/{s['n_total']} 筆，{s['n_taps']} 下)",
             f"  c30 = {s['c30']:.0f} Hz  (平均誤差 ±{s['se']*100:.1f}%)"]
    # 沒有當天桌面基準 -> 要把跨天漂移算進不確定性
    if base and model.get("ratio"):
        ratio = s["c30"] / base
        verdict, conf, margin = classify(ratio, model["ratio"]["threshold"])
        lines.append(f"  桌面基準 {base:.0f} Hz -> 比值 {ratio:.2f} (門檻 {model['ratio']['threshold']:.2f})")
    else:
        verdict, conf, margin = classify(s["c30"], m["threshold"], extra_unc=model["day_drift"])
        lines.append(f"  門檻 {m['threshold']:.0f} Hz (沒有桌面基準，已把跨天漂移算進去)")
    # 12/15 修正：有桌面基準時，質地指數也用比值模型算，和硬脆判斷同一套 (原本一律用 c30 絕對值，基準飄掉時兩者會矛盾)
    if base and model.get("ratio"):
        mi = model["ratio"]
        idx = min(10, max(0, mi["slope"] * (s["c30"] / base) + mi["intercept"]))
    else:
        mi = m
        idx = min(10, max(0, m["slope"] * s["c30"] + m["intercept"]))
    lines.append(f"  質地 -> {verdict}  信心{conf}  (離門檻 {margin*100:+.0f}%)")
    lines.append(f"  質地指數 ≈ {idx:.1f} / 10 (±{mi['rmse']:.1f}；0 很軟，10 很硬脆)")
    if base and not (430 <= base <= 600):
        lines.append(f"  ⚠ 桌面基準 {base:.0f} Hz 跟平常 (約 440-580) 差很多，敲桌面的位置或力道可能不一樣，"
                     "單顆判斷僅供參考；兩顆直接比較不受影響")
    lo, hi = model.get("c30_range", [0, 1e9])
    if not base and (s["c30"] > hi * 1.1 or s["c30"] < lo * 0.9):
        lines.append(f"  ⚠ c30 超出建模範圍 ({lo:.0f}-{hi:.0f} Hz) 很多，可能是換人、換距離或換敲法，"
                     "這個判斷不可信；請用桌面基準或兩顆直接比")
        if conf == "高":
            lines[-3] = lines[-3].replace("信心高", "信心低 (超出範圍)")
    if s["drift"]:
        lines.append(f"  ⚠ 這顆越錄數值越{'高' if s['drift'] > 0 else '低'} ({s['drift']*100:+.0f}%)，"
                     "手勢或距離可能在變")
    if s["se"] * 100 > 4:
        lines.append("  ⚠ 誤差偏大，建議多錄幾筆")
    if s["tap_method"] not in ("knuckle_back", ""):
        lines.append(f"  ⚠ 敲法是 {s['tap_method']}，模型是用指背敲建的")
    if s["support"] != "hand":
        lines.append(f"  ⚠ 擺放是 {s['support']}，模型是用手持建的")
    return "\n".join(lines), verdict


def cmd_judge(args):
    model = load_model(args.model)
    recs = load_all(args.data)
    base = baseline_c30(recs, args.baseline) if args.baseline else None
    if args.baseline and not base:
        print(f"找不到基準 {args.baseline} 的合格錄音，改用沒有基準的判斷")
    for fid in args.fruit:
        s = fruit_stats(recs, fid)
        if not s:
            have = sorted({r["fruit_id"] for r in recs if not r["was_rejected"]})
            print(f"{fid}: 找不到合格錄音。現有編號：{'、'.join(have)}")
            continue
        print(describe(s, model, base)[0])
    print("\n只判斷質地 (硬脆 <-> 偏軟)；甜度、澀度、濃郁度無法從敲擊聲判斷。")


def cmd_compare(args):
    recs = load_all(args.data)
    a, b = fruit_stats(recs, args.a), fruit_stats(recs, args.b)
    missing = [f for f, x in ((args.a, a), (args.b, b)) if not x]
    if missing:
        have = sorted({r["fruit_id"] for r in recs if not r["was_rejected"]})
        sys.exit(f"找不到 {'、'.join(missing)} 的合格錄音。現有編號：{'、'.join(have)}")
    print(compare_text(a, b))


def compare_text(a, b):
    """兩顆的 fruit_stats -> 比較結果文字 (主程式也會用)"""
    out = []
    n = min(len(a["values"]), len(b["values"]))
    va, vb = np.array(a["values"]), np.array(b["values"])
    t = stats.ttest_ind(va, vb, equal_var=False)
    diff = a["c30"] / b["c30"] - 1
    A, B = a["fruit_id"], b["fruit_id"]
    out.append(f"{A}: c30 {a['c30']:.0f} Hz ({a['n_good']} 筆)   {B}: c30 {b['c30']:.0f} Hz ({b['n_good']} 筆)")
    out.append(f"差 {diff*100:+.1f}%，p = {t.pvalue:.2g}")
    harder, softer = (A, B) if diff > 0 else (B, A)
    if t.pvalue < 0.01 and abs(diff) >= 0.08:
        out.append(f"-> {harder} 明顯比較硬脆，{softer} 比較軟")
    elif t.pvalue < 0.05:
        out.append(f"-> {harder} 略硬一點 (差距小，再多錄幾筆比較保險)")
    else:
        out.append("-> 差不多，分不出來")
    if a["date"] != b["date"]:
        out.append(f"⚠ 兩顆不是同一天錄的 ({a['date']} / {b['date']})，跨天漂移約 ±{DAY_DRIFT*100:.0f}%，結論不可靠")
    if abs(len(va) - len(vb)) > max(3, 0.3 * n) or a["drift"] or b["drift"]:
        out.append("⚠ 兩顆筆數差很多或有越錄越偏的現象，建議每顆錄一樣的筆數再比")
    return "\n".join(out)


def cmd_check_rejected(args):
    roots = args.data if any("rejected" in d for d in args.data) else args.data + ["measurements_rejected"]
    recs = load_all(roots)
    rej = [r for r in recs if r["was_rejected"]]
    good = [r for r in recs if not r["was_rejected"]]
    if not rej:
        sys.exit("找不到 measurements_rejected 裡的錄音")
    caught = [r for r in rej if r["reasons"] or not r["c30"]]
    passed = [r for r in good if not r["reasons"] and r["c30"]]
    print(f"被 reject 的 {len(rej)} 筆：這支程式也擋下 {len(caught)} 筆 ({len(caught)/len(rej)*100:.0f}%)")
    print(f"合格的 {len(good)} 筆：這支程式收下 {len(passed)} 筆 ({len(passed)/len(good)*100:.0f}%)")
    cnt = defaultdict(int)
    for r in caught:
        for x in r["reasons"] or ["沒有乾淨的敲擊"]:
            cnt[x.split(" ")[0]] += 1
    print("擋下原因：" + "，".join(f"{k} {v}" for k, v in sorted(cnt.items(), key=lambda x: -x[1])))

    # 如果硬把爛資料算進去，每顆會偏多少
    print("\n把 reject 的錄音也算進去，每顆 c30 會變多少：")
    for fid in sorted({r["fruit_id"] for r in rej}):
        clean = fruit_stats(recs, fid)
        vals = [r["c30"] for r in recs if r["fruit_id"] == fid and r["c30"]]
        if not clean or not vals:
            continue
        raw = float(np.mean(vals))
        nrej = sum(1 for r in rej if r["fruit_id"] == fid)
        print(f"  {fid}: 只用合格 {clean['c30']:.0f} Hz -> 全部 {raw:.0f} Hz "
              f"({(raw/clean['c30']-1)*100:+.1f}%，reject {nrej} 筆)")


def cmd_test_other(args):
    model = load_model(args.model)
    recs = load_all(args.data)
    ratings = [r for r in load_ratings(args.ratings) if r["use"] == "test"]
    print("換敲法 / 換人的測試 (這些資料沒有拿來建模)：")
    stats_by = {}
    for r in ratings:
        s = fruit_stats(recs, r["fruit_id"])
        if not s:
            print(f"  {r['fruit_id']}: 沒有合格錄音")
            continue
        stats_by[r["fruit_id"]] = (s, r)
        text, verdict = describe(s, model)
        print(text)
        print(f"  評分者 {r['rater']}：指數 {r['index']:.1f} -> {label(r['index'])} "
              f"{'✔' if verdict.startswith(label(r['index'])) else '✘'}  {r['note']}")
    cm = [v for v in stats_by.values() if v[1]["rater"] == "classmate"]
    if len(cm) >= 3:
        cm.sort(key=lambda v: v[0]["date"] + v[0]["fruit_id"])
        print("\n同學那批的 c30 依錄音順序：" + "、".join(f"{v[0]['fruit_id']} {v[0]['c30']:.0f}" for v in cm))
        print("同學評的質地指數：" + "、".join(f"{v[1]['fruit_id']} {v[1]['index']:.1f}" for v in cm))
        print("-> 評分幾乎一樣但 c30 差很多：換人、換設定後絕對值不能直接用，要每次敲桌面基準或兩顆直接比。")


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", nargs="+", default=["measurements", "sample"],
                        help="要掃的資料夾 (預設 measurements 和 sample)")
    common.add_argument("--model", default=os.path.join(HERE, "texture_model.json"))
    common.add_argument("--ratings", default=os.path.join(HERE, "ratings.csv"))
    ap = argparse.ArgumentParser(description="芭樂質地判斷 (硬脆 <-> 偏軟)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("calibrate", parents=[common])
    j = sub.add_parser("judge", parents=[common])
    j.add_argument("fruit", nargs="+")
    j.add_argument("--baseline", help="當天桌面基準編號，多個用 + 連起來，例如 CTRL05+CTRL06")
    c = sub.add_parser("compare", parents=[common])
    c.add_argument("a")
    c.add_argument("b")
    sub.add_parser("check-rejected", parents=[common])
    sub.add_parser("test-other", parents=[common])
    args = ap.parse_args()
    {"calibrate": cmd_calibrate, "judge": cmd_judge, "compare": cmd_compare,
     "check-rejected": cmd_check_rejected, "test-other": cmd_test_other}[args.cmd](args)


if __name__ == "__main__":
    main()
