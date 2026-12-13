"""Assemble a report payload from independently checked comparison and submission evidence."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from f4.data import dump, sha256_file
from scripts.run_v3_replacement import FOLD_NAMES, SCHEMES, read_json


def build(replacement, migration, submission):
    evaluation = replacement / "evaluation"
    verification = evaluation / "independent_verification.json"
    audit = read_json(verification)
    decision = read_json(evaluation / "decision.json")
    scores = read_json(evaluation / "metrics.json")
    if (audit["status"] != "passed" or audit["selection"] != decision["selected"]
            or audit["metrics_sha256"] != sha256_file(evaluation / "metrics.json")
            or audit["decision_sha256"] != sha256_file(evaluation / "decision.json")):
        raise ValueError("Track S decisions must be independently verified")
    selected = decision["selected"]
    summary = read_json(submission / "manifest.json")
    csv_receipt = summary["receipt"]
    csv_audit = read_json(submission / "csv_independent_verification.json")
    if summary["status"] not in ("ready_for_user_review", "predictions_ready_for_audit") or summary["strategy"] != selected:
        raise ValueError("No matching frozen prediction")
    if csv_receipt["n"] != 911415 or csv_receipt["csv_sha256"] != sha256_file(submission / "submission.csv"):
        raise ValueError("Final CSV differs from verified receipt")
    if csv_audit["status"] != "passed" or csv_audit["receipt"] != csv_receipt:
        raise ValueError("Independent CSV verification required")
    if summary["selection_sha256"] != sha256_file(verification):
        raise ValueError("Submission was generated for a different decision")
    transfer_dir = migration if selected == SCHEMES[0] else migration / "evaluation"
    migration_metrics = read_json(transfer_dir / "metrics.json")
    transfer_audit_path = transfer_dir / "independent_verification.json"
    migration_audit = read_json(transfer_audit_path)
    transfer = read_json(transfer_dir / "decision.json")
    if (migration_audit["status"] != "passed" or transfer["selected"] != summary["training_variant"]
            or summary["migration_audit_sha256"] != sha256_file(transfer_audit_path)
            or migration_audit["decision_sha256"] != sha256_file(transfer_dir / "decision.json")):
        raise ValueError("Final model did not use the verified migration regime")
    reasons = []
    for candidate in SCHEMES[1:]:
        evidence = decision["comparison"][candidate]
        if candidate == selected:
            continue
        for fold, details in evidence["folds"].items():
            gates = decision["gates"]
            epsilon = gates["comparison_epsilon"]
            over = [(group.rsplit("_", 1)[1], max(stats["severe_increase"], stats["ontime_decrease"]))
                    for group, stats in details["providers"].items()
                    if stats["severe_increase"] > gates["max_provider_severe_increase"] + epsilon
                    or stats["ontime_decrease"] > gates["max_provider_ontime_decrease"] + epsilon]
            if over:
                group, delta = max(over, key=lambda pair: pair[1])
                reasons.append(f"{candidate} 在 {fold} 的 {group} 最大退化 {delta*100:.2f} 个百分点")
            if details["delta_a"] > gates["max_fold_a_increase"] + epsilon:
                reasons.append(f"{candidate} 在 {fold} 的 A 增加 {details['delta_a']:.2f}")
        baseline = decision["comparison"][SCHEMES[0]]
        if evidence["mean_a"] >= baseline["mean_a"] - decision["gates"]["comparison_epsilon"]:
            reasons.append(f"{candidate} 两折均分未改善")
        if evidence["worst_a"] >= baseline["worst_a"] - decision["gates"]["comparison_epsilon"]:
            reasons.append(f"{candidate} 最差折未改善")
    if selected == SCHEMES[0]:
        decision_notes = "预登记门槛下保留 C_old_tail。" + "。".join(reasons) + "。"
    else:
        baseline, chosen = (decision["comparison"][name] for name in (SCHEMES[0], selected))
        deltas = [chosen["folds"][fold]["delta_a"] for fold in FOLD_NAMES]
        decision_notes = (
            f"选择 {selected}。F1/F2 相对基线变化 {deltas[0]:+.2f}/{deltas[1]:+.2f}，"
            f"两折均分 {baseline['mean_a']:.2f} → {chosen['mean_a']:.2f}，"
            f"最差折 {baseline['worst_a']:.2f} → {chosen['worst_a']:.2f}，八商稳定性门槛全部通过。"
        )
    mode = transfer["selected"]
    selected_scores = [migration_metrics[fold][mode]["A"] for fold in FOLD_NAMES]
    proxy = read_json(transfer_dir / "route_proxy_metrics.json")
    new = summary["route"]
    new_channel_n = new["n"] if selected == SCHEMES[0] else new["new_channels_n"]
    matched_n = new["physical_match"] if selected == SCHEMES[0] else new["physically_matched"]
    route_notes = (
        f"测试新渠道共 {new_channel_n:,} 件，匹配物理路线 {matched_n:,} 件。"
        f"同路线跨商留出代理覆盖 {proxy['F1'][mode]['n']:,}/{proxy['F2'][mode]['n']:,} 件，"
        f"应用下限前后严重率由 {proxy['F1'][mode]['before_severe']*100:.2f}%/{proxy['F2'][mode]['before_severe']*100:.2f}% "
        f"变为 {proxy['F1'][mode]['after_severe']*100:.2f}%/{proxy['F2'][mode]['after_severe']*100:.2f}%。"
        + ("正式采用通过验证的路线保护。" if new["adopted"] else "新规则未通过增益门槛，正式预测保留已登记回退。")
    )
    if selected == SCHEMES[0]:
        replay = ("按目录中的冻结指纹核验。用 run_v3_replacement.py 复现严格折，"
                  "用 check_b0_migration.py 及 freeze_b0_submission.py 复现离线训练。")
    else:
        replay = ("按目录中的冻结指纹核验。用 run_v3_replacement.py 复现严格折；"
                  "运行 run_v3_migration.py 的 predict / score，再运行 freeze_v3_submission.py 和 verify_v3_submission.py。")
    return dict(
        verification=str(verification), summary="在入库时给出总时效承诺，用逐服务商覆盖率约束整体均值偏差。",
        method="比较服务商分位数基线与分业务线的 V3 逐单分位数模型。用历史样本外预测估计校准偏移和严重超时风险。"
               "在完整 F1/F2 上按冻结门槛选择方案，再用支付队列检查全标签重训的迁移。",
        replay=replay,
        cover_metrics=[
            (f"{fold} 完整 A", f"{scores[fold][SCHEMES[0]]['A']:.2f}（基线）",
             f"{scores[fold][selected]['A']:.2f}", f"冻结完整 {fold}，见第 4 页")
            for fold in FOLD_NAMES
        ] + [
            ("支付队列迁移 A", "可知标签", f"{selected_scores[0]:.2f} / {selected_scores[1]:.2f}", "完整 P1/P2 独立复算"),
            ("输出 ID", "911,415", f"{csv_receipt['n']:,}", "两列 CSV，写盘后严格按 ID 核验"),
        ],
        decision=decision, scores=scores, decision_notes=decision_notes,
        migration_table=[("迁移方案", "P1 A", "P2 A")] + [
            (name, *[f"{migration_metrics[fold][name]['A']:.2f}" for fold in FOLD_NAMES])
            for name in ("known", "full_old", "full_refit")],
        migration_notes=(f"选择 {mode}。正式使用截止前可知标签与历史 KM 校准。"
                         if mode == "known" else
                         f"选择 {mode}。全标签重训仅用于离线提交，时间回放禁止使用截点后签收数据。"),
        route_notes=route_notes,
        artifact_notes=f"正式输出 {csv_receipt['n']:,} 个唯一 ID。两列为 pkg_no 与 pred_hours。"
                       f"真实 elapsed 最小余量 {csv_receipt['min_margin_hours']:.8g} 小时。"
                       f"CSV SHA256 {csv_receipt['csv_sha256']}。"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("replacement", "migration", "submission", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    dump(args.out, build(args.replacement.resolve(), args.migration.resolve(), args.submission.resolve()))


if __name__ == "__main__":
    main()
