"""Render the official two-page form and a short evidence report for review."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape

from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
FONT = "Arial Unicode MS"
FONT_FILE = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"


def read(path):
    return json.loads(path.read_text())


def fill_form(template, output, evidence, team):
    source = template.read_text()
    fields = [line[3:] for line in source.splitlines() if line.startswith("## ")]
    if len(fields) != 9 or fields[0] != "01 队伍与赛题" or fields[-1] != "09 AI 工具与来源声明":
        raise ValueError("Unexpected official Markdown form sections")
    ink = colors.HexColor("#19202C")
    accent = colors.HexColor("#9C386F")
    text = ParagraphStyle("form", fontName=FONT, fontSize=10.3, leading=16, textColor=ink,
                          spaceAfter=10, wordWrap="CJK")
    head = ParagraphStyle("form_heading", parent=text, textColor=accent, fontSize=12.5, leading=18,
                          spaceBefore=13, spaceAfter=6, keepWithNext=True)
    title = ParagraphStyle("form_title", parent=text, fontSize=23, leading=32, textColor=accent, spaceAfter=12)
    table_text = ParagraphStyle("form_cell", parent=text, fontSize=9.4, leading=14, spaceAfter=0)
    story = [Paragraph("SHEIN AI 创新挑战赛", text), Paragraph("作品说明单", title)]

    def para(value):
        story.append(Paragraph(escape(value), text))

    def field(index):
        story.append(Paragraph(escape(fields[index - 1]), head))

    def table(rows, widths, has_header=False):
        grid = Table([[Paragraph(escape(str(value)), table_text) for value in row] for row in rows], widths)
        grid.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0) if has_header else (0, -1), colors.HexColor("#FAEAF5")),
            ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#DACDDA")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        story.append(grid)

    missing = "待队伍确认"
    field(1)
    table([("队伍名称", team["name"] if team else missing), ("所选赛题", "F4 包裹何时到"),
           ("成员人数", str(len(team["roles"])) if team else missing),
           ("成员分工", "。".join(team["roles"]) if team else missing)], [87, 399])
    field(2)
    para(evidence["summary"])
    field(3)
    para("订单入库时承诺支付至签收时效。按总量控制均值偏差，按服务商控制晚到和严重超时。")
    field(4)
    para(evidence["method"])
    field(5)
    table([("指标", "基线或对照", "本方案", "怎么得到（数据范围、命令或表格位置）"), *evidence["cover_metrics"]],
          [125, 85, 90, 186], has_header=True)
    story.append(PageBreak())
    field(6)
    table([("运行环境", "macOS · Python 3.9 · DuckDB 1.4.5 · LightGBM 4.6.0"),
           ("运行命令", evidence["replay"]), ("成果位置", "见第 4 页核验收据及随附冻结产物。"),
           ("需要说明的限制", "需要赛事原始数据。测试集未提供真实签收时效。")], [100, 386])
    field(7)
    para(evidence["decision_notes"])
    field(8)
    para("两折开发结果无法排除跨期漂移。代理线路成绩不能代表新渠道真实覆盖。P3/F3 均已接触，不作新的独立验收。")
    field(9)
    table([("AI 工具 / 开源代码 / 外部数据", "用在哪里", "来源或许可证"),
           ("OpenAI Codex", "辅助实现、验证及文档", "OpenAI"),
           ("DuckDB / LightGBM", "数据查询与分位数模型", "MIT"),
           ("赛事 F4 数据", "训练、回放和测试预测", "SHEIN 赛题资料包")], [162, 162, 162], has_header=True)
    SimpleDocTemplate(str(output), pagesize=A4, rightMargin=53, leftMargin=53,
                      topMargin=46, bottomMargin=43, title="SHEIN F4 作品说明单").build(story)


def render_body(path, evidence):
    ink = colors.HexColor("#19202C")
    accent = colors.HexColor("#9C386F")
    text = ParagraphStyle("copy", fontName=FONT, fontSize=10.5, leading=17, textColor=ink,
                          spaceAfter=8, wordWrap="CJK", alignment=TA_LEFT)
    heading = ParagraphStyle("head", parent=text, fontSize=21, leading=31, textColor=accent, spaceAfter=15)
    label = ParagraphStyle("label", parent=text, fontSize=13, leading=21, textColor=ink, spaceBefore=14)
    small = ParagraphStyle("small", parent=text, fontSize=9, leading=13, spaceAfter=0)
    story = []

    def para(value, style=text):
        story.append(Paragraph(escape(value), style))

    def table(rows, widths):
        item = Table([[Paragraph(escape(str(value)), small) for value in row] for row in rows], widths, repeatRows=1)
        item.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FAEAF5")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F8FA")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LINEBELOW", (0, 0), (-1, 0), .6, accent),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        story.extend([item, Spacer(1, 13)])

    para("决策目标与验证设计", heading)
    para("入库时给出从支付到签收的总时效承诺。订单已有 elapsed；涉及后续履约的字段只进入历史聚合。"
         "官方 A 由全局均值偏差、逐服务商准时率不足和严重超时率超线三部分构成。相同的百分点偏差按服务商累加。")
    para("基线与逐单模型", label)
    para("C_old_tail 以服务商经验分位数出基础预测，保留 Q14 样本外校准，并按 0004 的成熟订单重估尾部偏移。"
         "V3 E2 将商家发货与平台仓线分开，联合静态信息和因果历史特征，训练线性及 log1p 两套六点分位数模型。"
         "EXACT 及 LAGRANG_V3 共享同一基模型。后者按逐单分布分配时间余量，并用漂移情景衡量服务商风险。")
    para("严格时间回放", label)
    para("F1/F2 使用固定入库窗口。两个历史模型在校准块起点冻结，仅使用当时可知签收；到 C 时未签收样本保留右删失下界。"
         "两折所有预测先落盘并记录哈希，之后按包裹 ID 关联完整真值复算。正式测试无签收标签。")
    para("替换门槛提前登记", label)
    para("每折 A 相对冻结基线至多增加 10 分。任一服务商严重超时率增量和准时率下降均至多 1 个百分点。"
         "两折均分及最差折必须同时改善。P1/P2 支付队列仅作离线诊断。P3/F3 已有结果，不能提供新独立验收。")
    story.append(PageBreak())
    para("完整折结果与选型", heading)
    rows = [("Track S", "F1 A", "F2 A", "均分 A", "最差折 A")]
    for strategy, summary in evidence["decision"]["comparison"].items():
        results = evidence["scores"]
        rows.append((strategy, f"{results['F1'][strategy]['A']:.2f}", f"{results['F2'][strategy]['A']:.2f}",
                     f"{summary['mean_a']:.2f}", f"{summary['worst_a']:.2f}"))
    table(rows, [122, 91, 91, 91, 91])
    para(evidence["decision_notes"])
    para("支付队列的全标签迁移", label)
    table(evidence["migration_table"], [226, 130, 130])
    para(evidence["migration_notes"])
    para("新渠道回退", label)
    para(evidence["route_notes"])
    para("复现及结果收据", label)
    para(evidence["artifact_notes"])
    para("数据与代码来自赛事题包和本项目；历史结果为开发证据。所有准时率、严重超时率及评分来自对应回放，"
         "正式测试只提交预测。AI 协作记录应另按赛事要求随队伍材料提交。")
    SimpleDocTemplate(str(path), pagesize=A4, rightMargin=53, leftMargin=53,
                      topMargin=52, bottomMargin=45, title="SHEIN F4 送达时效承诺").build(story)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--team", type=Path)
    args = parser.parse_args()
    evidence = read(args.evidence)
    team = read(args.team) if args.team else None
    if team and (not team["name"].strip() or not 1 <= len(team["roles"]) <= 4
                 or any(not role.strip() for role in team["roles"])):
        raise ValueError("Provide the registered team name and one role per member")
    verification = read(Path(evidence["verification"]))
    if verification["status"] != "passed":
        raise ValueError("Independent scores must be verified before rendering the result")
    if args.output.exists():
        raise FileExistsError(args.output)
    pdfmetrics.registerFont(TTFont(FONT, FONT_FILE))
    with TemporaryDirectory() as temporary:
        tmp_dir = Path(temporary)
        cover_pdf = tmp_dir / "cover.pdf"
        fill_form(args.template, cover_pdf, evidence, team)
        first = PdfReader(cover_pdf)
        if len(first.pages) != 2 or "队伍与赛题" not in first.pages[0].extract_text() or "局限与风险" not in first.pages[1].extract_text():
            raise ValueError("The official form must occupy exactly two readable pages")
        body = tmp_dir / "body.pdf"
        render_body(body, evidence)
        combined = PdfWriter()
        for path in (cover_pdf, body):
            combined.append(path)
        if len(combined.pages) > 10:
            raise ValueError("Report exceeds official page cap")
        combined.add_metadata({"/Title": "SHEIN F4 包裹何时到 方案报告",
                               "/Subject": "队伍资料待确认" if team is None else "作品方案"})
        with args.output.open("xb") as file:
            combined.write(file)
    print(f"Rendered {len(combined.pages)} pages, including two official form pages")


if __name__ == "__main__":
    main()
