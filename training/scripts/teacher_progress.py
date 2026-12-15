#!/usr/bin/env python3
"""教师模型(b10c384h6nbttflrs)分析各轮 selfplay npz：衡量我们搜索与教师的相似度。

每轮指标（教师前向 + npz 目标，仅需教师模型）:
  agreement%: 教师策略 argmax == 我们搜索目标 argmax 的一致率（严格刻度, 与历史可比）
  top3_agree%: top-3 期望重合 = 平均 |top3(教师) ∩ top3(我们)| / 3（连续 0-100%,
               第二/三位对了也有分数, 平滑无阶梯感; 2026-08-17 新增）
  cover3%    : 教师 top1 ∈ 我们 top3 的比率（单向: 我们搜索是否找到教师认为最好的点）
  p0loss    : 教师策略 vs 我们搜索目标的交叉熵（越低 = 搜索越接近教师）
  vloss     : 教师价值头在我们对局结果上的损失
  ptentr    : 我们搜索目标熵（数据侧）

缓存：每轮只算一次（key = 轮次目录 + npz 签名 + 参数），增量跑只算新轮次。
一条命令出表格 + 图（training/teacher_progress.png）。

用法:
  /home/xfang/KataGo/python/.venv/bin/python teacher_progress.py --all --device cuda
  python3 teacher_progress.py --all --device cpu      # 无 GPU 时（慢）
  ... --official                                       # 附带官方数据参考线（教师自评一致率）
"""
import argparse, glob, json, os, re, sys, time

import numpy as np
import torch

sys.path.insert(0, "/home/xfang/KataGo-xf/python")
from katago.train.modelconfigs import get_num_bin_input_features, get_num_global_input_features
from katago.train.metrics_pytorch import Metrics
from katago.train.load_model import load_model_state_dict, load_checkpoint
from katago.train.model_pytorch import Model
from katago.train import data_processing_pytorch

SELFPLAY_DIR = "/home/xfang/KataGo-xf/training/selfplay"
TEACHER_CKPT = "/mnt/d/weiqi/weight/b10c384h6nbttflrs.ckpt"
TEACHER_VERSION = 17          # 官方导出 ckpt 内嵌 version 字段过时(15)，强制 17
OFFICIAL_DIR = "/tmp/opencode/official_data/2026-08-04npzs/kata1-zhizi-b40c768nbt-s11472M-d5982M"
CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".teacher_progress_cache.json")
OUT_PNG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/teacher_progress.png"
POS_LEN = 19
MAX_POS = 0                 # 0 = 全量计算过滤后的所有有效行（batch 256 分块, 显存安全）
BATCH_SIZE = 256
CACHE_VERSION = 14            # 采样逻辑变更时递增（剔除已决出局面）（v14: 新增 top3_agree/cover3 指标）


def load_batch(npz_path, row_indices, pos_len, model_config, device):
    num_bin = get_num_bin_input_features(model_config)
    num_glob = get_num_global_input_features(model_config)
    include_qvalues = model_config["version"] == 16 or (
        model_config["version"] >= 17 and bool(model_config.get("predict_q_values")))
    idx = np.asarray(row_indices)
    with np.load(npz_path) as npz:
        b = npz["binaryInputNCHWPacked"][idx]
        g = npz["globalInputNC"][idx]
        pt = npz["policyTargetsNCMove"][idx].astype(np.float32)
        gt = npz["globalTargetsNC"][idx]
        sd = npz["scoreDistrN"][idx].astype(np.float32)
        vt = npz["valueTargetsNCHW"][idx].astype(np.float32)
        qv = npz["qValueTargetsNCMove"][idx].astype(np.float32) if (include_qvalues and "qValueTargetsNCMove" in npz) else None
    bin_nchw = np.unpackbits(b, axis=2)
    bin_nchw = bin_nchw[:, :, :pos_len * pos_len]
    bin_nchw = np.reshape(bin_nchw, (bin_nchw.shape[0], bin_nchw.shape[1], pos_len, pos_len)).astype(np.float32)
    assert bin_nchw.shape[1] == num_bin and g.shape[1] == num_glob
    (h_base, h_builder) = data_processing_pytorch.build_history_matrices(model_config, device)
    tb = torch.from_numpy(bin_nchw).to(device)
    tg = torch.from_numpy(g).to(device)
    tgt = torch.from_numpy(gt).to(device)
    (tb, tg) = data_processing_pytorch.apply_history_matrices(model_config, tb, tg, tgt, h_base, h_builder)
    batch = dict(
        binaryInputNCHW=tb.contiguous(), globalInputNC=tg,
        policyTargetsNCMove=torch.from_numpy(pt).to(device),
        globalTargetsNC=tgt, scoreDistrN=torch.from_numpy(sd).to(device),
        valueTargetsNCHW=torch.from_numpy(vt).to(device),
    )
    if qv is not None:
        batch["qValueTargetsNCMove"] = torch.from_numpy(qv).to(device)
    return batch


def valid_rows(npz_path, min_winrate=0.05, max_winrate=0.95):
    """只取 normal 19 路且胜负未决的对局行:
      - 盘面 mask==361 (19路), komi∈[3.5,11.5] (排除 handicap/极端 komi)
      - 搜索胜率代理 ∈ (min_winrate, max_winrate) (排除已决出局面: 搜索胜率接近 0/100% 时
        一致率/p0loss/胜率差都失去区分度, 且这些位置在训练中权重本就低)
    胜率代理 = Σ 搜索访问分布 × qvalue(winloss), qvalue 编码为 (胜率-0.5)*64000。"""
    with np.load(npz_path) as npz:
        packed = npz["binaryInputNCHWPacked"]
        mask = np.unpackbits(packed[:, 0:1, :], axis=2)[:, 0, :361]
        area = mask.reshape(mask.shape[0], 19, 19).sum(axis=(1, 2))
        komi = npz["globalInputNC"][:, 5] * 20.0
        qv = npz["qValueTargetsNCMove"][:, 0, :].astype(np.float64)
        pt = npz["policyTargetsNCMove"][:, 0, :].astype(np.float64)
        pt_s = pt.sum(axis=1, keepdims=True)
        pt_s[pt_s <= 0] = 1.0
        pwin = (pt / pt_s * qv).sum(axis=1) / 64000.0 + 0.5
    return np.nonzero((area == 361) & (komi >= 3.5) & (komi <= 11.5)
                      & (pwin > min_winrate) & (pwin < max_winrate))[0]


def sample_indices(valid, want):
    """从有效行中均匀采样。"""
    n = len(valid)
    idx = np.arange(0, n, max(1, n // max(1, want)))[:want]
    if len(idx) < want:
        idx = np.concatenate([idx, np.arange(len(idx), want)])
    return valid[idx]


def round_signature(rdir):
    """全部 npz 文件的 (size, mtime_ns) 签名（不能只取前 N 个: 轮次目录会随多轮 selfplay 增长）"""
    sig = {}
    for f in sorted(glob.glob(rdir + "/tdata/*.npz")):
        st = os.stat(f)
        sig[os.path.basename(f)] = [st.st_size, st.st_mtime_ns]
    return sig


def load_cache():
    try:
        return json.load(open(CACHE_FILE))
    except Exception:
        return {}


def save_cache(cache):
    tmp = CACHE_FILE + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(cache, fh)
    os.replace(tmp, CACHE_FILE)


def eval_batch(model, metrics_obj, batch):
    """一次 batch 的前向 + 指标。返回 (agree, t3a, cover, bs, p0, vloss, h)。"""
    with torch.no_grad():
        out = model(batch["binaryInputNCHW"], batch["globalInputNC"])
        post = model.postprocess_output(out)
        mets = metrics_obj.metrics_dict_batchwise(
            model, post, None, batch, is_training=False,
            soft_policy_weight_scale=8.0, disable_optimistic_policy=False,
            meta_kata_only_soft_policy=False, value_loss_scale=0.5,
            td_value_loss_scales=(0.3, 0.15, 0.075), seki_loss_scale=1.0,
            variance_time_loss_scale=0.5, main_loss_scale=None,
            intermediate_loss_scale=None, include_model_norms=False)
        policy = torch.softmax(post[0][0][:, 0, :], dim=1)
        t_pol = batch["policyTargetsNCMove"][:, 0, :]
        agree = int((policy.argmax(dim=1) == t_pol.argmax(dim=1)).sum().item())
        t3 = torch.topk(policy, 3, dim=1).indices
        o3 = torch.topk(t_pol, 3, dim=1).indices
        inter = (t3.unsqueeze(2) == o3.unsqueeze(1)).any(dim=2).sum(dim=1)
        t3a = int(inter.sum().item())
        cover = int((t3[:, :1] == o3).any(dim=1).sum().item())
        bs = policy.shape[0]
        p0 = mets["p0loss_sum"].item()
        vloss = mets["vloss_sum"].item()
        p = t_pol.float() / t_pol.sum(dim=1, keepdim=True).clamp(min=1e-9)
        lp = torch.zeros_like(p)
        msk = p > 0
        lp[msk] = torch.log(p[msk])
        h = float(-(p * lp).sum(dim=1).sum().item())
    return agree, t3a, cover, bs, p0, vloss, h


def eval_round(rdir, npz_dir_glob, model, metrics_obj, cfg, device, max_pos, batch_size):
    """对一批 npz 文件评估，返回 dict（与缓存格式一致）。"""
    total = agree = t3a = cover = 0
    ce_sum = vloss_sum = h_sum = 0.0
    remaining = max_pos
    do_cleanup = device.type == "cuda"  # 每 batch 归还显存块，防止与训练并发时峰值叠加
    for f in sorted(glob.glob(npz_dir_glob)):
        if max_pos and remaining <= 0:
            break
        valid = valid_rows(f)
        if len(valid) < 16:
            print("  跳过（normal 19路行过少）: %s" % os.path.basename(f), flush=True)
            continue
        if max_pos:
            idx = sample_indices(valid, min(remaining, len(valid)))
        else:
            idx = valid
        for bi in range(0, len(idx), batch_size):
            sub = idx[bi:bi + batch_size]
            batch = load_batch(f, sub, POS_LEN, cfg, device)
            a, t3, cv, bs, p0, v, h = eval_batch(model, metrics_obj, batch)
            agree += a
            t3a += t3
            cover += cv
            total += bs
            ce_sum += p0
            vloss_sum += v
            h_sum += h
            if max_pos:
                remaining -= bs
            del batch
            if do_cleanup:
                torch.cuda.empty_cache()
    if total == 0:
        return None
    return {"agreement": 100.0 * agree / total,
            "top3_agreement": 100.0 * t3a / (3 * total),
            "cover3": 100.0 * cover / total,
            "p0loss": ce_sum / total,
            "vloss": vloss_sum / total, "ptentr": h_sum / total, "positions": total}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="全部未缓存轮次（默认只算最近的 --rounds 轮）")
    ap.add_argument("--rounds", type=int, default=0, help="只算最近 N 轮")
    ap.add_argument("--selfplay-dir", default=SELFPLAY_DIR, help="selfplay 根目录（可指向参照库）")
    ap.add_argument("--run-prefix", default=None,
                    help="只处理 run 名前缀匹配的轮次目录（如 b5c192h3nbttflrs_run，切回三头后过滤掉四头轮次）")
    ap.add_argument("--min-step", type=float, default=0, help="只处理 step >= 此值的轮次（默认 0 = 全部）")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-pos", type=int, default=MAX_POS, help="每轮最多计算局面数（0 = 全量过滤后有效行）")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--official", action="store_true", default=True, help=argparse.SUPPRESS)
    ap.add_argument("--show-vloss", action="store_true", help="显示 vloss 面板和表格列（默认隐藏）")
    args = ap.parse_args()

    rounds = []
    for d in sorted(glob.glob(args.selfplay_dir + "/*_run-*/")):
        if args.run_prefix and not os.path.basename(d.rstrip('/')).startswith(args.run_prefix):
            continue
        if not glob.glob(d + "/tdata/*.npz"):
            continue
        m = re.search(r"-s(\d+)-", os.path.basename(d.rstrip('/')))
        if m and int(m.group(1)) >= args.min_step:
            rounds.append((int(m.group(1)), d))
    if not rounds:
        print("没有满足 min-step 条件的轮次"); sys.exit(1)
    rounds.sort()  # 按 step 升序（目录名字典序≠step 序: 前缀不同如 b8c192nbt_run 与 b8c192nbt-fson 时字典序会乱）
    if not args.all:
        rounds = rounds[-args.rounds:] if args.rounds else rounds[-1:]

    cache = load_cache()
    teacher_key = os.path.basename(TEACHER_CKPT) + "v%d" % TEACHER_VERSION

    print("启动中 (模型加载+GPU预热约 15-30s) ...", flush=True)
    t0 = time.time()
    device = torch.device(args.device)
    sd = load_checkpoint(TEACHER_CKPT)
    sd["config"]["version"] = TEACHER_VERSION
    cfg = sd["config"]
    model = Model(cfg, POS_LEN)
    model.initialize()
    model.load_state_dict(load_model_state_dict(sd))
    model.to(device)
    model.eval()
    metrics_obj = Metrics(1, model)
    with torch.no_grad():
        model(torch.zeros(8, 22, 19, 19, device=device), torch.zeros(8, 19, device=device))
    print("教师加载+预热完成 %.0fs" % (time.time() - t0), flush=True)

    official_ref = None
    if args.official and os.path.isdir(OFFICIAL_DIR):
        entry = cache.get("official:" + teacher_key)
        if entry and entry.get("v") == CACHE_VERSION:
            official_ref = entry
            print("官方参考(缓存): 一致率=%.1f%%" % entry["agreement"])
        else:
            print("计算官方参考点 ...", flush=True)
            res = eval_round("official", OFFICIAL_DIR + "/*.npz", model, metrics_obj, cfg, device,
                             0, args.batch_size)
            if res:
                official_ref = {**res, "v": CACHE_VERSION, "tk": teacher_key}
                cache["official:" + teacher_key] = official_ref
                save_cache(cache)
                print("官方参考: 一致率=%.1f%%" % res["agreement"])

    results = []
    for step, rdir in rounds:
        sig = round_signature(rdir)
        entry = cache.get(rdir)
        if entry and entry.get("sig") == sig and entry.get("tk") == teacher_key \
                and entry.get("max_pos") == args.max_pos and entry.get("v") == CACHE_VERSION:
            print("缓存命中: step=%d" % step)
            results.append(entry)
            continue
        print("计算 step=%d (%s) ..." % (step, "全量" if args.max_pos <= 0 else "%d 局面" % args.max_pos), flush=True)
        t1 = time.time()
        res = eval_round(rdir, rdir + "/tdata/*.npz", model, metrics_obj, cfg, device,
                         args.max_pos, args.batch_size)
        if res is None:
            print("  跳过（无有效数据）"); continue
        entry = {"step": step, "sig": sig, "tk": teacher_key, "max_pos": args.max_pos,
                 "v": CACHE_VERSION, **res}
        cache[rdir] = entry
        save_cache(cache)
        print("  完成 %d 局面, 用时 %.0fs" % (res["positions"], time.time() - t1), flush=True)
        results.append(entry)

    results.sort(key=lambda r: r["step"])
    print("\n=== 教师(b10) 一致性趋势 (step>=%.0fM) ===" % (args.min_step / 1e6))
    if args.show_vloss:
        hdr = "%10s %8s %9s %8s %8s %8s %8s" % ("step", "一致率%", "top3%", "cover3%", "p0loss", "vloss", "ptentr", "局面数")
        print(hdr)
    else:
        hdr = "%10s %8s %9s %8s %8s %8s %8s" % ("step", "一致率%", "top3%", "cover3%", "p0loss", "ptentr", "局面数")
        print(hdr)
    for r in results:
        if args.show_vloss:
            print("%10d %8.2f %8.2f %8.2f %8.4f %8.4f %8.4f %8d" % (
                r["step"], r["agreement"], r.get("top3_agreement", 0), r.get("cover3", 0),
                r["p0loss"], r["vloss"], r["ptentr"], r["positions"]))
        else:
            print("%10d %8.2f %8.2f %8.2f %8.4f %8.4f %8d" % (
                r["step"], r["agreement"], r.get("top3_agreement", 0), r.get("cover3", 0),
                r["p0loss"], r["ptentr"], r["positions"]))

    if len(results) >= 2:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            xs = [r["step"] / 1e6 for r in results]
            fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
            ax = axes[0]
            ax.plot(xs, [r["agreement"] for r in results], color="tab:blue", marker='o', ms=4, lw=1.5,
                    label="argmax agreement")
            ax.plot(xs, [r.get("top3_agreement", 0) for r in results], color="tab:green",
                    marker='o', ms=4, lw=1.5, label="top3 agreement")
            if official_ref:
                ax.axhline(official_ref["agreement"], color="tab:orange", ls="--", lw=1.2,
                           label="teacher self (official data: %.1f%%)" % official_ref["agreement"])
                ax.legend(fontsize=8)
            ax.set_ylabel("agreement (%)")
            ax.set_title("Teacher(b10) agreement with our search targets")
            ax.grid(alpha=0.3)
            ax = axes[1]
            ax.plot(xs, [r["p0loss"] for r in results], color="tab:red", marker='o', ms=4, lw=1.5)
            if official_ref:
                ax.axhline(official_ref["p0loss"], color="tab:orange", ls="--", lw=1.2,
                           label="teacher self p0loss (official: %.2f)" % official_ref["p0loss"])
                ax.legend(fontsize=8)
            ax.set_ylabel("teacher p0loss (CE vs our targets)")
            ax.grid(alpha=0.3)
            axes[1].set_xlabel("global step (M)")
            axes[0].set_xlabel("global step (M)")
            fig.tight_layout()
            fig.savefig(OUT_PNG, dpi=120)
            plt.close(fig)
            print("\n图已保存: %s" % OUT_PNG)
        except ImportError:
            print("\n! matplotlib 不可用, 跳过画图")


if __name__ == "__main__":
    main()
