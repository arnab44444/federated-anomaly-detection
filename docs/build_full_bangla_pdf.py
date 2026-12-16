import base64
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DOCS_DIR = os.path.join(ROOT, "docs")
HTML_PATH = os.path.join(DOCS_DIR, "report_bangla_complete.html")
PDF_OUT_ROOT = os.path.join(ROOT, "FedPG_Research_Documentation_Bangla.pdf")
PDF_OUT_DOCS = os.path.join(DOCS_DIR, "FedPG_Research_Documentation_Bangla.pdf")

CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def img_to_data_uri(rel_path: str) -> str:
    full_path = os.path.join(ROOT, rel_path)
    if not os.path.exists(full_path):
        raise FileNotFoundError(f"Missing image asset: {full_path}")
    with open(full_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    ext = os.path.splitext(full_path)[1].lower().lstrip(".")
    mime = "image/png" if ext == "png" else f"image/{ext}"
    return f"data:{mime};base64,{b64}"


def build_html() -> str:
    fig1 = img_to_data_uri("paper_journal/figures/fig1_workflow.png")
    fig2 = img_to_data_uri("paper_journal/figures/fig2_tradeoff.png")
    fig3 = img_to_data_uri("paper_journal/figures/fig3_leak_blocks.png")
    fig7 = img_to_data_uri("paper_journal/figures/fig7_sensitivity.png")
    fig8 = img_to_data_uri("paper_journal/figures/fig8_site_fpr.png")
    fig_dp = img_to_data_uri("docs/assets/fig_dp_tradeoff.png")
    fig_res = img_to_data_uri("docs/assets/fig_residual_effect.png")
    fig_tl = img_to_data_uri("results/figures/score_timeline_test2.png")

    html = f"""<!doctype html>
<html lang="bn">
<head>
<meta charset="utf-8">
<title>সম্পূর্ণ গবেষণা প্রকল্প প্রতিবেদন — FedPG: Federated ICS Anomaly Detection</title>
<style>
  @page {{
    size: A4;
    margin: 19mm 15mm 19mm 15mm;
    @top-left {{
      content: "FedPG: Federated ICS Anomaly Detection — প্রজেক্ট ডকুমেন্টেশন";
      font-family: "Nirmala UI", "Segoe UI", sans-serif;
      font-size: 8pt;
      color: #64748B;
      border-bottom: 0.5pt solid #CBD5E1;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }}
    @top-right {{
      content: "গবেষণা প্রতিবেদন (বাংলা)";
      font-family: "Nirmala UI", "Segoe UI", sans-serif;
      font-size: 8pt;
      color: #64748B;
      border-bottom: 0.5pt solid #CBD5E1;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }}
    @bottom-left {{
      content: "আপডেট: ১৩ ডিসেম্বর ২০২৬ | সর্বশেষ যাচাইকৃত ফলাফল";
      font-family: "Nirmala UI", "Segoe UI", sans-serif;
      font-size: 8pt;
      color: #64748B;
    }}
    @bottom-right {{
      content: "পৃষ্ঠা " counter(page) " / " counter(pages);
      font-family: "Nirmala UI", "Segoe UI", sans-serif;
      font-size: 8pt;
      font-weight: bold;
      color: #0F3460;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; border: none; }}
    @top-right {{ content: none; border: none; }}
    @bottom-left {{ content: none; }}
    @bottom-right {{ content: none; }}
  }}

  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Nirmala UI", "Segoe UI", Arial, sans-serif;
    font-size: 10.3pt;
    line-height: 1.62;
    color: #1E293B;
    margin: 0;
    padding: 0;
  }}

  /* Cover Page */
  .cover {{
    page-break-after: always;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 252mm;
    padding: 8mm 4mm;
    border: 1.5pt solid #CBD5E1;
    border-top: 8pt solid #0F3460;
    background: linear-gradient(180deg, #F8FAFC 0%, #FFFFFF 35%, #F8FAFC 100%);
  }}
  .cover-badge {{
    display: inline-block;
    background: #0F3460;
    color: #FFFFFF;
    padding: 4pt 12pt;
    border-radius: 4pt;
    font-size: 9pt;
    font-weight: bold;
    letter-spacing: 0.4pt;
  }}
  .cover-title-en {{
    font-size: 18pt;
    font-weight: 700;
    color: #0F3460;
    line-height: 1.32;
    margin-top: 14pt;
    margin-bottom: 8pt;
  }}
  .cover-title-bn {{
    font-size: 15.5pt;
    font-weight: 700;
    color: #1E3A8A;
    line-height: 1.45;
    margin-bottom: 10pt;
  }}
  .cover-sub {{
    font-size: 10.8pt;
    color: #475569;
    line-height: 1.55;
    margin-bottom: 16pt;
    border-left: 3.5pt solid #0284C7;
    padding-left: 10pt;
  }}
  .cover-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10pt;
    margin: 12pt 0;
  }}
  .cover-card {{
    background: #FFFFFF;
    border: 1pt solid #CBD5E1;
    border-left: 3.5pt solid #0F3460;
    border-radius: 4pt;
    padding: 8pt 10pt;
  }}
  .cover-card h4 {{
    margin: 0 0 3pt 0;
    font-size: 9.5pt;
    color: #0F3460;
  }}
  .cover-card p {{
    margin: 0;
    font-size: 9pt;
    color: #334155;
    text-align: left;
  }}
  .cover-meta {{
    background: #EFF6FF;
    border: 1pt solid #BFDBFE;
    border-radius: 4pt;
    padding: 10pt 12pt;
    font-size: 9.2pt;
    color: #1E3A8A;
  }}

  /* Table of Contents */
  .toc-page {{
    page-break-after: always;
  }}
  .toc-title {{
    font-size: 17pt;
    color: #0F3460;
    border-bottom: 2pt solid #0F3460;
    padding-bottom: 4pt;
    margin-bottom: 12pt;
  }}
  .toc-grid {{
    display: grid;
    grid-template-columns: 1fr;
    gap: 4pt;
  }}
  .toc-item {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding: 4.5pt 8pt;
    border-bottom: 0.6pt dashed #CBD5E1;
    background: #FFFFFF;
  }}
  .toc-item.major {{
    background: #F1F5F9;
    font-weight: bold;
    color: #0F3460;
    border-left: 3pt solid #0F3460;
    margin-top: 3pt;
  }}
  .toc-item .tag {{
    font-size: 8.5pt;
    color: #475569;
    font-weight: normal;
  }}

  /* Headings & Prose */
  h1.chapter {{
    font-size: 15pt;
    color: #FFFFFF;
    background: #0F3460;
    padding: 6pt 10pt;
    border-radius: 4pt;
    margin: 18pt 0 8pt 0;
    page-break-after: avoid;
    break-after: avoid;
  }}
  h2 {{
    font-size: 12.2pt;
    color: #0F3460;
    border-bottom: 1.2pt solid #94A3B8;
    padding-bottom: 2pt;
    margin: 13pt 0 6pt 0;
    page-break-after: avoid;
    break-after: avoid;
  }}
  h3 {{
    font-size: 10.8pt;
    color: #1D4ED8;
    margin: 9pt 0 4pt 0;
    page-break-after: avoid;
    break-after: avoid;
  }}
  p {{
    margin: 4pt 0 7pt 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 3pt 0 7pt 0;
    padding-left: 18pt;
  }}
  li {{
    margin: 2.5pt 0;
  }}
  code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 9pt;
    background: #F1F5F9;
    color: #0F172A;
    padding: 0.5pt 3pt;
    border-radius: 2pt;
    border: 0.4pt solid #E2E8F0;
  }}
  .math-box {{
    background: #F8FAFC;
    border: 0.8pt solid #CBD5E1;
    border-left: 3pt solid #0284C7;
    padding: 6pt 10pt;
    margin: 6pt 0;
    font-family: "Cambria Math", "Segoe UI", "Nirmala UI", serif;
    font-size: 10pt;
    text-align: center;
    page-break-inside: avoid;
    break-inside: avoid;
  }}

  /* Callout Boxes */
  .box {{
    border: 1pt solid #CBD5E1;
    border-left: 4pt solid #0F3460;
    background: #F8FAFC;
    padding: 7pt 10pt;
    margin: 8pt 0;
    border-radius: 3pt;
    page-break-inside: avoid;
    break-inside: avoid;
  }}
  .box-concept {{
    border-color: #BAE6FD;
    border-left: 4pt solid #0284C7;
    background: #F0F9FF;
  }}
  .box-good {{
    border-color: #BBF7D0;
    border-left: 4pt solid #16A34A;
    background: #F0FDF4;
  }}
  .box-warn {{
    border-color: #FDE68A;
    border-left: 4pt solid #D97706;
    background: #FFFBEB;
  }}
  .box-bad {{
    border-color: #FECACA;
    border-left: 4pt solid #DC2626;
    background: #FEF2F2;
  }}
  .box-title {{
    font-weight: bold;
    color: #0F172A;
    display: block;
    margin-bottom: 3pt;
  }}

  /* Tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 7pt 0 10pt 0;
    font-size: 8.7pt;
    page-break-inside: auto;
  }}
  thead {{ display: table-header-group; }}
  tr {{
    page-break-inside: avoid;
    break-inside: avoid;
  }}
  th, td {{
    border: 0.7pt solid #CBD5E1;
    padding: 4pt 5.5pt;
    text-align: left;
    vertical-align: top;
  }}
  th {{
    background: #0F3460;
    color: #FFFFFF;
    font-weight: bold;
  }}
  tr:nth-child(even) td {{
    background: #F8FAFC;
  }}
  tr.highlight td {{
    background: #EFF6FF !important;
    font-weight: bold;
  }}
  tr.alert td {{
    background: #FEF2F2 !important;
  }}
  td.n, th.n {{
    text-align: right;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }}
  .bad-val {{ color: #B91C1C; font-weight: bold; }}
  .good-val {{ color: #15803D; font-weight: bold; }}
  .table-cap {{
    font-size: 8.5pt;
    color: #475569;
    margin: -5pt 0 8pt 0;
    font-style: italic;
  }}

  /* Figures */
  .fig-wrap {{
    text-align: center;
    margin: 9pt 0 11pt 0;
    padding: 6pt;
    border: 0.8pt solid #E2E8F0;
    border-radius: 4pt;
    background: #FFFFFF;
    page-break-inside: avoid;
    break-inside: avoid;
  }}
  .fig-wrap img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  .fig-cap {{
    font-size: 8.8pt;
    color: #334155;
    margin-top: 5pt;
    text-align: justify;
    line-height: 1.45;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10pt;
    margin: 6pt 0;
  }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<!-- ==================== TITLE PAGE ==================== -->
<div class="cover">
  <div>
    <span class="cover-badge">RESEARCH PROJECT TECHNICAL DOCUMENTATION (BANGLA)</span>
    <div class="cover-title-en">
      What Does Federated ICS Anomaly Detection Leak About the Plant?<br>
      Measuring Topology Leakage and the Cost of Keeping Sensor-Indexed Parameters Private
    </div>
    <div class="cover-title-bn">
      ফেডারেটেড ইন্ডাস্ট্রিয়াল কন্ট্রোল সিস্টেম (ICS) অ্যানোমালি ডিটেকশনে কারখানার টপোলজি ফাঁস,<br>
      গোপনীয়তা রক্ষার মূল্য এবং পূর্ণাঙ্গ গবেষণা প্রকল্প দলিল
    </div>
    <div class="cover-sub">
      এই নথিটি আমাদের সম্পূর্ণ গবেষণা প্রকল্পটির একদম প্রাথমিক ধারণা (Basics) থেকে শুরু করে ব্যবহৃত ডেটাসেট, ডেটা অডিট ও প্রি-প্রসেসিং, মডেল আর্কিটেকচার, পরীক্ষামূলক ফলাফল, পূর্ববর্তী গবেষণার সাথে তুলনা, বর্তমান সীমাবদ্ধতা (Laggings) এবং ভবিষ্যৎ করণীয় সহজ ও স্পষ্ট বাংলায় উপস্থাপন করে—যাতে গবেষণা দলের প্রতিটি সদস্য পুরো প্রকল্পটি নিখুঁতভাবে বুঝতে ও ব্যাখ্যা করতে পারেন।
    </div>
  </div>

  <div class="cover-grid">
    <div class="cover-card">
      <h4>১. মূল গবেষণার প্রশ্ন (Core Focus)</h4>
      <p>কাঁচা ডেটা না পাঠিয়ে Federated Learning-এ মডেল শেয়ার করলে, সার্ভার কি মডেলের ওজন (weights) দেখে কারখানার ভেতরের <b>Control-Loop Topology</b> ধরে ফেলতে পারে? আর সেটি লুকালে Anomaly Detection-এর কর্মক্ষমতা কতটা কমে?</p>
    </div>
    <div class="cover-card">
      <h4>২. পরীক্ষিত ডেটাসেটসমূহ (Datasets)</h4>
      <p><b>মূল ICS পরীক্ষা:</b> HAI 21.03 (৭৯→৫৭ সেন্সর), HAI 23.05 (৮৬→৬৬ সেন্সর) ও BATADAL পানি নেটওয়ার্ক (৪৩→৩৬ সেন্সর)।<br><b>ডেটা অডিট:</b> Edge-IIoTset (serialisation ত্রুটি সংশোধন) এবং ToN-IoT (উপযুক্ততা নিরীক্ষা ও বর্জন)।</p>
    </div>
    <div class="cover-card">
      <h4>৩. পরীক্ষিত মডেল ও পদ্ধতি (Models & Regimes)</h4>
      <p>৭টি মূল ডিটেক্টর (<code>MLP</code>, <code>GRU</code>, <code>GRU-PG</code>, <code>USAD</code>, <code>GDN</code>, আমাদের <code>ST-GNN</code> ও <code>Hybrid ST-GNN-GRU</code>) + ৩টি বেসলাইন, তিনটি পদ্ধতিতে (<code>FedAvg</code>, <code>FedPG</code>, <code>Local-only</code>)।</p>
    </div>
    <div class="cover-card">
      <h4>৪. সর্বশেষ আপডেটের পরিসর (১৩ ডিসেম্বর ২০২৬)</h4>
      <p>Gradient Inversion, Jacobian Model-Query, Multi-round Joint Attack, Client-Level Differential Privacy, Confirmatory Replication (Seeds 3–7), Holm Correction এবং Calibration Failure-এর Residual সমাধানসহ সম্পূর্ণ হালনাগাদ।</p>
    </div>
  </div>

  <div class="cover-meta">
    <b>প্রকল্প অবস্থান (Workspace):</b> <code>d:\\Reasearch\\Federated Anomaly Detection</code><br>
    <b>মূল ফলাফল ও রিপোর্ট উৎস:</b> <code>results/tables/*.md</code>, <code>paper_journal/data.json</code>, <code>paper_journal/audit_and_missing_evidence.md</code><br>
    <b>হার্ডওয়্যার পরিবেশ:</b> NVIDIA GeForce RTX 3060 (12 GB, BF16 autocast) এবং CPU (FP32) | <b>তৈরির তারিখ:</b> ১৩ ডিসেম্বর ২০২৬<br>
    <b>দ্রষ্টব্য:</b> এই প্রতিবেদনের প্রতিটি সংখ্যা, p-value এবং কনফিডেন্স ইন্টারভাল (CI) সরাসরি স্ক্রিপ্ট-উৎপাদিত প্রমাণ-ফাইল থেকে যাচাইকৃত; কোনো সংখ্যা অনুমান বা হাতে বসানো নয়।
  </div>
</div>

<!-- ==================== TABLE OF CONTENTS ==================== -->
<div class="toc-page">
  <h1 class="toc-title">সূচিপত্র (Table of Contents)</h1>
  <div class="toc-grid">
    <div class="toc-item major"><span>এক নজরে পুরো প্রকল্প (Executive Summary)</span><span class="tag">সারাংশ</span></div>
    <div class="toc-item major"><span>অধ্যায় ১: একদম গোড়া থেকে মূল ধারণা (Basic Concepts)</span><span class="tag">ICS, FL, GNN ও Metrics</span></div>
    <div class="toc-item"><span>১.১ ইন্ডাস্ট্রিয়াল কন্ট্রোল সিস্টেম (ICS), Sensor, Actuator ও Control Loop কী?</span><span class="tag">ভিত্তি</span></div>
    <div class="toc-item"><span>১.২ Anomaly Detection ও Forecasting-ভিত্তিক শনাক্তকরণ কীভাবে কাজ করে?</span><span class="tag">বেসিক</span></div>
    <div class="toc-item"><span>১.৩ Federated Learning (FL) এবং FedAvg কী ও কেন দরকার?</span><span class="tag">বেসিক</span></div>
    <div class="toc-item"><span>১.৪ Graph Neural Network (GNN) এবং Sensor Graph কী?</span><span class="tag">বেসিক</span></div>
    <div class="toc-item"><span>১.৫ মূল্যায়ন মেট্রিক (AUC-ROC, AUC-PR, F1@τ, FPR, AC@k, Loop-AUC) সহজ ব্যাখ্যা</span><span class="tag">Metrics</span></div>

    <div class="toc-item major"><span>অধ্যায় ২: আমরা কোন সমস্যা সমাধান করছি? (Problem Statement & Research Gap)</span><span class="tag">RQ1–RQ3, G1–G4</span></div>
    <div class="toc-item"><span>২.১ গোপন ঝুঁকি: কাঁচা ডেটা না পাঠালেও কেন কারখানার নকশা ফাঁস হয়?</span><span class="tag">Threat Model</span></div>
    <div class="toc-item"><span>২.২ সাহিত্যের ৪টি শূন্যস্থান (G1–G4) ও ৩টি মূল গবেষণা প্রশ্ন (RQ1–RQ3)</span><span class="tag">Research Questions</span></div>

    <div class="toc-item major"><span>অধ্যায় ৩: আমাদের সমাধান, পদ্ধতি ও মডেলসমূহ (Methodology & Models)</span><span class="tag">FedPG, ST-GNN, Hybrid</span></div>
    <div class="toc-item"><span>৩.১ ৯-ধাপের পরিমাপ কাঠামো (Measurement Framework) এবং FedPG</span><span class="tag">Fig. 1 + SVG</span></div>
    <div class="toc-item"><span>৩.২ সকল ডিটেক্টর মডেলের সহজ পরিচয় (MLP, GRU, GRU-PG, USAD, GDN, ST-GNN, Hybrid)</span><span class="tag">Architectures</span></div>
    <div class="toc-item"><span>৩.৩ সাইট-ভিত্তিক Calibration, Threshold (τ) ও Root-Cause Localisation</span><span class="tag">Zero-Leakage</span></div>

    <div class="toc-item major"><span>অধ্যায় ৪: ব্যবহৃত ডেটাসেট, ডেটা অডিট ও প্রি-প্রসেসিং (Datasets & Audits)</span><span class="tag">HAI, BATADAL, Edge, ToN</span></div>
    <div class="toc-item"><span>৪.১ মূল ৩টি ICS ডেটাসেট: HAI 21.03, HAI 23.05 ও BATADAL</span><span class="tag">তুলনামূলক টেবিল</span></div>
    <div class="toc-item"><span>৪.২ ডেটা অডিট: Edge-IIoTset-এ Serialisation ফাঁস ও ToN-IoT বর্জনের প্রমাণ</span><span class="tag">Audit Findings</span></div>

    <div class="toc-item major"><span>অধ্যায় ৫: টপোলজি ফাঁসের ফলাফল (RQ1 — Topology Leakage)</span><span class="tag">Cosine, Jacobian, Inversion</span></div>
    <div class="toc-item"><span>৫.১ সাধারণ Cosine, Secure Aggregation ও নাম-ভিত্তিক Baseline-এর চেয়ে বেশি ফাঁস</span><span class="tag">Fig. 2, Fig. 3</span></div>
    <div class="toc-item"><span>৫.২ শক্তিশালী আক্রমণ: Gradient Inversion, Jacobian Query ও Multi-Round FedPG Attack</span><span class="tag">নভেম্বর ২৪–২৬ আপডেট</span></div>

    <div class="toc-item major"><span>অধ্যায় ৬: ডিটেকশন ফলাফল ও গোপনীয়তার মূল্য (RQ2 — Detection vs Privacy)</span><span class="tag">3 Datasets, Confirmatory</span></div>
    <div class="toc-item"><span>৬.১ ৩টি ডেটাসেটে সকল মডেলের ডিটেকশন তুলনা ও Privacy Cost</span><span class="tag">AUC-PR & AUC-ROC</span></div>
    <div class="toc-item"><span>৬.২ কেন Validation Loss দেখে Privacy-র খরচ বোঝা যায় না + Confirmatory ও Holm পরীক্ষা</span><span class="tag">Seeds 3–7 & Statistics</span></div>

    <div class="toc-item major"><span>অধ্যায় ৭: Calibration ব্যর্থতা, Residual সমাধান ও Root-Cause Localisation (RQ3)</span><span class="tag">১৩ ডিসেম্বর ব্রেকথ্রু</span></div>
    <div class="toc-item"><span>৭.১ কেন Private/Local GRU ও GDN ব্যর্থ হয়, আর ST-GNN/Hybrid স্থির থাকে?</span><span class="tag">Fig. 8 + Diagnosis</span></div>
    <div class="toc-item"><span>৭.২ Residual Forecasting পরীক্ষা ও Process-স্তরের Root-Cause Localisation (AC@1)</span><span class="tag">Residual Trade-off</span></div>

    <div class="toc-item major"><span>অধ্যায় ৮: Differential Privacy, Robustness, Compression ও Edge Efficiency</span><span class="tag">DP-FL, Byzantine, Latency</span></div>
    <div class="toc-item"><span>৮.১ Client-level Differential Privacy (DP) কি সমাধান দেয়?</span><span class="tag">DP Trade-off Chart</span></div>
    <div class="toc-item"><span>৮.২ Byzantine Robustness, Uplink Compression, Data Scarcity ও Computational Cost</span><span class="tag">Fig. 7 + Efficiency Table</span></div>

    <div class="toc-item major"><span>অধ্যায় ৯: পূর্ববর্তী কাজের সাথে তুলনা, আমাদের নতুনত্ব এবং যা দাবি করছি না</span><span class="tag">Novelty & Honest Refinement</span></div>
    <div class="toc-item major"><span>অধ্যায় ১০: বর্তমান দুর্বলতা ও সীমাবদ্ধতা (Current Laggings & Limitations)</span><span class="tag">Gap Audit</span></div>
    <div class="toc-item major"><span>অধ্যায় ১১: আমাদের পরবর্তী করণীয় ও উন্নতির রোডম্যাপ (What to Improve Next)</span><span class="tag">Action Plan</span></div>
    <div class="toc-item major"><span>অধ্যায় ১২: প্রজেক্ট কোডবেস ম্যাপ (Team Quick-Start Guide)</span><span class="tag">src/, experiments/, results/</span></div>
  </div>

  <div class="box box-good" style="margin-top: 14pt;">
    <span class="box-title">এক নজরে পুরো গবেষণা প্রকল্প (Executive Summary)</span>
    আমরা দুইটি ভিন্ন শিল্প-কারখানার ৩টি Industrial Control System (ICS) ডেটাসেটে (<code>HAI 21.03</code>, <code>HAI 23.05</code> এবং <code>BATADAL</code> পানি সরবরাহ নেটওয়ার্ক) পরীক্ষা করে দেখেছি যে <b>Federated Learning (FL)</b> ব্যবহার করে কাঁচা ডেটা কারখানার বাইরে না পাঠালেও, যে মডেলগুলো প্রতিটি সেন্সরের জন্য আলাদা ওজন শেয়ার করে (যেমন <code>GRU + FedAvg</code>, <code>MLP + FedAvg</code>), তাদের আপলোড বা সম্মিলিত মডেল (এমনকি Secure Aggregation-এও) দেখে সার্ভার কারখানার ভেতরের <b>Control-Loop Topology</b> (কোন সেন্সর কোন ভালভ/পাম্পের সাথে যুক্ত) কাঁচা ডেটার কাছাকাছি বা কখনো বেশি মাত্রায় (GRU output layer-এ Loop-AUC <b>০.৭৪৮ / ০.৭৬২ / ০.৭৪৬</b>) পড়ে ফেলতে পারে।
    <br><br>
    সেন্সর-ভিত্তিক এই ওজনগুলো সাইটে ব্যক্তিগত রাখলে (<b>FedPG</b>) এই ফাঁস বন্ধ হয় এবং শক্তিশালী multi-round joint gradient-inversion আক্রমণও সেই গোপন ওজন উদ্ধার করতে পারে না (recovery cosine ০.০২–০.০৯)। তবে এই গোপনীয়তার মূল্য স্থির নয়: HAI ডেটাসেটে <code>GRU</code>-এর AUC-PR <b>০.০৯৬ থেকে ০.১৪০</b> পর্যন্ত কমে যায়, অথচ BATADAL-এ <b>কিছুই কমে না (০.০০৪, p = ০.৫৯৮)</b>—এবং সাইটের validation MSE দেখে এই খরচ আগে থেকে বোঝা যায় না। এছাড়া HAI-এ <code>Private GRU</code> ও <code>GDN FedPG</code> সাইট-ভিত্তিক থ্রেশহোল্ড ক্যালিব্রেশনে ৩৩–৭৯% সাইটে ব্যর্থ হয় (যা আমাদের ১৩ ডিসেম্বরের <b>Residual Forecasting</b> পরীক্ষা দ্বারা ১০০% সমাধান করা প্রমাণিত), যেখানে <code>ST-GNN</code> ও <code>Hybrid</code> একটিও সাইটে ব্যর্থ হয় না (সর্বোচ্চ FPR ০.০০৪ / ০.০০২) এবং রুট-কজ নির্ণয়ে (<code>AC@1 = ০.৯৭৩</code>) সেরা।
  </div>
</div>

<!-- ==================== CHAPTER 1 ==================== -->
<h1 class="chapter">অধ্যায় ১: একদম গোড়া থেকে মূল ধারণা (Basic Concepts)</h1>
<p>এই গবেষণাটি সঠিকভাবে বোঝার জন্য মেশিন লার্নিং বা ইন্ডাস্ট্রিয়াল সিকিউরিটিতে আগে থেকে বিশেষজ্ঞ হওয়ার প্রয়োজন নেই। নিচে প্রজেক্টের প্রতিটি মূল শব্দ এবং ধারণা সহজ ভাষায় ও উদাহরণের মাধ্যমে ব্যাখ্যা করা হলো।</p>

<h2>১.১ ইন্ডাস্ট্রিয়াল কন্ট্রোল সিস্টেম (ICS), Sensor, Actuator ও Control Loop কী?</h2>
<p>বিদ্যুৎকেন্দ্র, পানি শোধনাগার, তেল শোধনাগার বা বড় স্মার্ট কারখানার যন্ত্রপাতি স্বয়ংক্রিয়ভাবে চালানোর ব্যবস্থাকে <b>Industrial Control System (ICS)</b> বলে। একটি ICS-এর মূলত তিনটি অংশ থাকে:</p>
<ul>
  <li><b>Sensor (সেন্সর — পরিমাপক যন্ত্র):</b> এগুলো কারখানার ভেতরের অবস্থা মাপে। যেমন: বয়লারের চাপ (Pressure), পানির উচ্চতা (Level), পাইপের প্রবাহ (Flow), তাপমাত্রা (Temperature)। প্রতিটি সেন্সর প্রতি সেকেন্ডে (বা ঘণ্টায়) একটি সংখ্যা পাঠায়।</li>
  <li><b>Actuator (অ্যাকচুয়েটর — কার্যনির্বাহী যন্ত্র):</b> এগুলো বাস্তব কাজ করে। যেমন: পানির পাম্প (Pump) চালু বা বন্ধ করা, ভালভ (Valve) খোলা বা কমানো।</li>
  <li><b>PLC / Controller (প্রোগ্রামেবল লজিক কন্ট্রোলার):</b> এটি সেন্সরের ডেটা পড়ে সিদ্ধান্ত নেয় এবং অ্যাকচুয়েটরকে নির্দেশ দেয়।</li>
</ul>

<div class="box box-concept">
  <span class="box-title">সহজ উদাহরণে Control Loop ও Plant Topology:</span>
  ধরুন একটি পানির ট্যাঙ্কে <code>LIT01</code> (Level Indicator Transmitter) পানির উচ্চতা মাপে, আর <code>LCV01</code> (Level Control Valve) পানি ঢোকার পথ নিয়ন্ত্রণ করে। ট্যাঙ্কের পানি কমে গেলে কন্ট্রোলার ভালভ <code>LCV01</code> খুলে দেয়। এই যে <b>একটি সেন্সর ও একটি ভালভ বা পাম্পের মধ্যে সরাসরি কর্ম-কারণ সম্পর্ক</b>, একে <b>Control Loop (কন্ট্রোল-লুপ)</b> বলে। আর একটি কারখানার সবগুলো কন্ট্রোল-লুপের এই সম্মিলিত মানচিত্র বা আন্তঃসংযোগকে বলে কারখানার <b>Plant Topology (প্ল্যান্ট টপোলজি)</b>।
  <br><b>কেন এটি গোপন রাখা জরুরি?</b> একজন হ্যাকার যদি জেনে যায় কোন ভালভ কোন সেন্সর দ্বারা নিয়ন্ত্রিত হয়, তাহলে সে সুনির্দিষ্টভাবে সেই সেন্সরের মান জাল (spoof) করে বয়লারে বিস্ফোরণ বা পানি শোধনাগারে বিপর্যয় ঘটাতে পারে।
</div>

<h2>১.২ Anomaly Detection ও Forecasting-ভিত্তিক শনাক্তকরণ কীভাবে কাজ করে?</h2>
<p>কারখানায় স্বাভাবিক অবস্থায় প্রতি মুহূর্তে অসংখ্য সেন্সরের মান পাওয়া যায়। যখন কোনো সাইবার আক্রমণ (যেমন হ্যাকার পাম্প জোর করে বন্ধ করে দিয়ে সেন্সরে ভুয়া স্বাভাবিক মান দেখাল) বা বড় যান্ত্রিক ত্রুটি হয়, তখন সেন্সরের আচরণ স্বাভাবিক নিয়ম থেকে সরে যায়—একেই <b>Anomaly (অ্যানোমালি বা অস্বাভাবিকতা)</b> বলে।</p>
<ul>
  <li><b>কেন Unsupervised / Forecasting পদ্ধতি?</b> বাস্তব কারখানায় আক্রমণের নমুনা খুব কম থাকে বা একদমই থাকে না। তাই আমরা মডেলকে শুধুমাত্র <b>স্বাভাবিক অবস্থার (Attack-free / Normal)</b> ডেটা দিয়ে শেখাই।</li>
  <li><b>Forecasting-ভিত্তিক ডিটেকশন (যেমন GRU, MLP, ST-GNN):</b> মডেলকে গত <i>W</i> সেকেন্ডের (যেমন ৬০ সেকেন্ড) সেন্সর মান দেওয়া হয় এবং সে পরবর্তী ১ সেকেন্ডের মান অনুমান (Forecast) করে: <code>x̂<sub>t</sub></code>। এরপর আসল মান <code>x<sub>t</sub></code> এলে দুটির পার্থক্য <code>|x̂<sub>t</sub> − x<sub>t</sub>|</code> মাপা হয়। স্বাভাবিক অবস্থায় মডেল ঠিকমতো অনুমান করতে পারে বলে পার্থক্য কম থাকে; কিন্তু আক্রমণ হলে সম্পর্ক ভেঙে যায় এবং অনুমানের ভুল (Prediction Error) হঠাৎ অনেক বেড়ে যায়—এভাবেই আক্রমণ ধরা পড়ে!</li>
</ul>

<h2>১.৩ Federated Learning (FL) এবং FedAvg কী ও কেন দরকার?</h2>
<p>একটি একা কারখানার বা সাইটের কাছে প্রায়ই ভালো ডিপ লার্নিং মডেল শেখানোর মতো পর্যাপ্ত বৈচিত্র্যময় স্বাভাবিক ডেটা থাকে না। আবার বাণিজ্যিক গোপনীয়তা ও জাতীয় নিরাপত্তার কারণে কারখানাগুলো তাদের কাঁচা সেন্সর ডেটা (Raw Data) কেন্দ্রীয় সার্ভারে (Cloud) পাঠাতে রাজি নয়।</p>
<p><b>Federated Learning (FL)</b> এই সমস্যার সমাধান দেয়: "ডেটাকে সার্ভারে না এনে, মডেলকে ডেটার কাছে পাঠাও।" এর সবচেয়ে প্রচলিত অ্যালগরিদম হলো <b>FedAvg (Federated Averaging)</b>:</p>
<ol>
  <li>সার্ভার সব সাইটকে (Client) একই শুরুর মডেল পাঠায়।</li>
  <li>প্রতিটি সাইট নিজের কারখানায় থাকা কাঁচা ডেটা দিয়ে কয়েক ধাপ মডেলটি ট্রেইন করে।</li>
  <li>সাইটগুলো কাঁচা ডেটা না পাঠিয়ে শুধু মডেলের <b>Parameter বা Weights-এর আপডেট</b> সার্ভারে পাঠায়।</li>
  <li>সার্ভার সব সাইটের ওজনগুলোর গড় (Sample-weighted Average) বের করে একটি উন্নত <b>Global Model</b> তৈরি করে এবং আবার সবাইকে পাঠায়। এভাবে ২০ রাউন্ড চলে।</li>
</ol>

<h2>১.৪ Graph Neural Network (GNN) এবং Sensor Graph কী?</h2>
<p>সাধারণ মডেল (যেমন MLP বা সাধারণ Autoencoder) প্রতিটি সেন্সরকে আলাদা কলাম হিসেবে দেখে, তাদের ভেতরের ভৌত সংযোগ বোঝে না। অন্যদিকে <b>Graph Neural Network (GNN)</b> সেন্সরগুলোকে একটি নেটওয়ার্ক বা <b>Graph</b> হিসেবে কল্পনা করে—যেখানে প্রতিটি সেন্সর হলো একটি <b>Node (বিন্দু)</b> এবং দুটি সম্পর্কযুক্ত সেন্সরের সংযোগ হলো একটি <b>Edge (রেখা)</b>।</p>
<p>আগে থেকে কারখানার নকশা (Blueprint) না জানলেও আমাদের ব্যবহৃত <code>GDN</code> ও <code>ST-GNN</code> মডেল প্রতিটি সেন্সরের জন্য একটি করে সংখ্যার তালিকা বা <b>Node Embedding (<code>v<sub>i</sub></code>)</b> শেখে। যে দুটি সেন্সরের আচরণ একসাথে চলে (যেমন একই কন্ট্রোল-লুপের অংশ), মডেল তাদের Node Embedding কাছাকাছি করে ফেলে। এরপর Graph Attention ব্যবহার করে মডেল প্রতিবেশী সেন্সরগুলোর তথ্য মিলিয়ে ভবিষ্যদ্বাণী করে।</p>

<h2>১.৫ মূল্যায়ন মেট্রিক (Evaluation Metrics) সহজ ভাষায় ব্যাখ্যা</h2>
<p>এই প্রজেক্টের ফলাফল টেবিলগুলো বুঝতে নিচের ইংরেজি মেট্রিকগুলোর অর্থ জানা জরুরি:</p>
<table>
  <tr><th style="width:19%;">মেট্রিক (ইংরেজি নাম)</th><th style="width:45%;">সহজ বাংলায় অর্থ</th><th style="width:36%;">আমাদের গবেষণায় গুরুত্ব</th></tr>
  <tr><td><b>AUC-ROC</b></td><td>মডেলটি একটি র‍্যান্ডম আক্রমণ-মুহূর্তকে একটি র‍্যান্ডম স্বাভাবিক-মুহূর্তের চেয়ে বেশি স্কোর দিতে পারার সম্ভাবনা (০.৫ মানে লটারি/অনুমান, ১.০ মানে নিখুঁত)।</td><td>থ্রেশহোল্ড-মুক্ত (Threshold-free) সামগ্রিক র‍্যাংকিং মাপে। তবে আক্রমণ খুব কম (২–৪%) হলে এটি অনেক সময় বেশি ভালো দেখায়।</td></tr>
  <tr class="highlight"><td><b>AUC-PR</b></td><td>Precision-Recall বক্ররেখার নিচের ক্ষেত্রফল। আক্রমণের সংখ্যা খুব কম হলেও মডেলটি ভুয়া অ্যালার্ম না দিয়ে আসল আক্রমণ কতটা নিখুঁতভাবে আলাদা করতে পারে তা মাপে।</td><td><b>আমাদের প্রধান ডিটেকশন মেট্রিক!</b> কারণ HAI-এ আক্রমণ মাত্র ২.২%–৪.০%, আর BATADAL-এ ১৪.৩%।</td></tr>
  <tr><td><b>F1@τ, Prec@τ, Rec@τ</b></td><td>একটি নির্দিষ্ট অ্যালার্ম সীমা বা Threshold (<code>τ</code>) ঠিক করার পর কত শতাংশ অ্যালার্ম আসল (Precision) ও কত শতাংশ আক্রমণ ধরা পড়েছে (Recall), তার সমন্বয় (F1)।</td><td>বাস্তব কারখানায় মডেল বসানোর পর অপারেশনাল কর্মক্ষমতা মাপে (<code>τ</code> কেবল validation ডেটা থেকে স্থির করা)।</td></tr>
  <tr><td><b>Event Recall</b></td><td>ধরুন টেস্ট ডেটায় ৫০টি আলাদা আক্রমণ ঘটনা (Attack Events) আছে। তার কয়টি ঘটনায় অন্তত একবার অ্যালার্ম বেজেছে তার অনুপাত।</td><td>প্রতিটি সাইবার আক্রমণ আদৌ শনাক্ত হলো কি না তা বোঝায়।</td></tr>
  <tr><td><b>Point-wise FPR</b></td><td>কারখানায় যখন কোনো আক্রমণ নেই (সব স্বাভাবিক), তখন প্রতি ১০০টি সময়ের মধ্যে কতবার মডেল ভুল অ্যালার্ম বাজাচ্ছে (False Positive Rate)।</td><td>খুব গুরুত্বপূর্ণ! কোনো সাইটে FPR &gt; ০.২০ হলে অপারেটর অ্যালার্মে বিরক্ত হয়ে সিস্টেম বন্ধ করে দেয়।</td></tr>
  <tr><td><b>AC@1 ও AC@2</b></td><td>আক্রমণ ধরা পড়ার পর মডেল যখন বলে কোন প্রক্রিয়া (যেমন P1 বয়লার, P2 টার্বাইন, P3 পানি) আক্রান্ত, তখন তার ১ম বা শীর্ষ ২টি অনুমানের মধ্যে আসল প্রক্রিয়াটি থাকার হার।</td><td><b>Root-Cause Localisation</b> বা সমস্যা কোথায় হয়েছে তা খুঁজে বের করার নির্ভুলতা মাপে (HAI 21.03-এ)।</td></tr>
  <tr class="highlight"><td><b>Loop-AUC</b></td><td>আমাদের তৈরি নতুন মেট্রিক! সার্ভার বা আক্রমণকারী প্রতিটি সেন্সর-জোড়াকে একটি স্কোর দেয়। সত্যিকারের Control-Loop জোড়াগুলো অ-লুপ জোড়ার চেয়ে কতটা ওপরে আসে তার AUC। (০.৫ মানে কিছুই ফাঁস হয়নি)।</td><td><b>আমাদের প্রধান Topology Leakage মেট্রিক (RQ1)।</b> এর মাধ্যমেই প্রমাণ করা হয়েছে মডেল কতটা কারখানার নকশা ফাঁস করে।</td></tr>
</table>

<div class="box box-warn">
  <span class="box-title">কেন আমরা Point-Adjusted F1 বা Oracle Best-F1 ব্যবহার করিনি?</span>
  অনেক পুরনো পেপার <b>Point Adjustment</b> (একটি লম্বা আক্রমণের যেকোনো ১ সেকেন্ড ধরতে পারলে পুরো আক্রমণের সব সেকেন্ডকে সঠিক ধরে নেওয়া) বা টেস্ট লেবেল দেখে সেরা থ্রেশহোল্ড (Oracle) বেছে F1 দেখায়। Kim et al. (AAAI 2022) প্রমাণ করেছেন যে এগুলো র‍্যান্ডম স্কোরকেও ৯০%+ দেখাতে পারে। বৈজ্ঞানিক সততার জন্য আমরা <b>কখনোই Point Adjustment বা টেস্ট-ভিত্তিক থ্রেশহোল্ড ব্যবহার করিনি।</b>
</div>

<!-- ==================== CHAPTER 2 ==================== -->
<h1 class="chapter">অধ্যায় ২: আমরা কোন সমস্যা সমাধান করছি? (Problem Statement & Research Gap)</h1>

<h2>২.১ গোপন ঝুঁকি: কাঁচা ডেটা না পাঠালেও কেন কারখানার নকশা ফাঁস হয়?</h2>
<p>এতদিন ইন্ডাস্ট্রিয়াল সিকিউরিটিতে মনে করা হতো: <i>"যেহেতু Federated Learning-এ কাঁচা সেন্সর ডেটা কারখানা ছাড়ে না, তাই কারখানা নিরাপদ।"</i> এমনকি অনেক পেপার পায়লিয়ার এনক্রিপশন (Paillier Encryption) বা <b>Secure Aggregation</b> ব্যবহার করে দাবি করে যে সার্ভার কারো ব্যক্তিগত তথ্য দেখছে না।</p>
<p>কিন্তু আমাদের গবেষণায় দেখা গেছে, এই ধারণায় একটি মারাত্মক ফাঁক রয়েছে। বহুমাত্রিক টাইম-সিরিজ (Multivariate Time-Series) ডিটেক্টরগুলোতে এমন কিছু প্যারামিটার থাকে যার একটি দিক সরাসরি প্রতিটি সেন্সরের সাথে বাঁধা—আমরা এদের নাম দিয়েছি <b>Sensor-Indexed Parameters</b>। যেমন:</p>
<ul>
  <li><b>GRU বা MLP-র Input Layer:</b> এর প্রথম স্তরের ওয়েট ম্যাট্রিক্সের প্রতিটি কলাম একটি নির্দিষ্ট সেন্সরের জন্য আলাদা।</li>
  <li><b>GRU বা MLP-র Output Layer (Head):</b> এর শেষ স্তরের প্রতিটি সারি একটি নির্দিষ্ট সেন্সরের পরের মান ভবিষ্যদ্বাণী করে।</li>
  <li><b>GDN বা ST-GNN-এর Node Embedding:</b> প্রতিটি সেন্সরের জন্য একটি আলাদা ভেক্টর <code>v<sub>i</sub></code>।</li>
</ul>
<p>সাধারণ <code>FedAvg</code> প্রশিক্ষণে এই প্রতিটি প্যারামিটার প্রতি রাউন্ডে সার্ভারে পাঠানো হয়। একজন <b>Honest-but-Curious (সৎ কিন্তু কৌতূহলী) সার্ভার</b> প্রোটোকল ভাঙবে না, কিন্তু সে কেবল মডেলের এই ওজনগুলোর মধ্যে <b>Cosine Similarity</b> বা ইনপুট-আউটপুট জ্যাকোবিয়ান (<b>Jacobian</b>) পরীক্ষা করে সহজেই বের করে ফেলতে পারে কোন দুটি সেন্সর একসাথে কাজ করে—অর্থাৎ কারখানার গোপন <b>Control-Loop Topology</b>! এমনকি <b>Secure Aggregation</b> ব্যবহার করে সার্ভারকে শুধু সব সাইটের গড় (Aggregate) মডেল দেখালেও এই ফাঁস ঠেকানো যায় না, কারণ গড় গ্লোবাল মডেলেও ওই সেন্সর-ভিত্তিক ওজনগুলো থেকেই যায় (এবং তা আবার সব কৌতূহলী ক্লায়েন্টের কাছেও ফিরে আসে)।</p>

<!-- SVG Diagram 1: FedAvg vs FedPG Leakage -->
<div class="fig-wrap">
  <svg viewBox="0 0 760 270" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: 'Nirmala UI', 'Segoe UI', sans-serif;">
    <!-- Left Box: FedAvg -->
    <rect x="8" y="8" width="364" height="254" rx="8" fill="#FEF2F2" stroke="#DC2626" stroke-width="1.5"/>
    <text x="190" y="30" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#991B1B">ক. প্রচলিত FedAvg (সব ওজন শেয়ার — টপোলজি ফাঁস!)</text>
    <!-- Client Left -->
    <rect x="24" y="48" width="145" height="105" rx="5" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.2"/>
    <text x="96" y="66" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#0F172A">কারখানা / সাইট k</text>
    <rect x="34" y="75" width="125" height="30" rx="3" fill="#DBEAFE" stroke="#3B82F6"/>
    <text x="96" y="94" text-anchor="middle" font-size="9" fill="#1E3A8A">সাধারণ অংশ (θˢ): Core</text>
    <rect x="34" y="112" width="125" height="32" rx="3" fill="#FEE2E2" stroke="#EF4444"/>
    <text x="96" y="126" text-anchor="middle" font-size="8.8" font-weight="bold" fill="#991B1B">Sensor-Indexed (θᵏᵖ)</text>
    <text x="96" y="138" text-anchor="middle" font-size="8" fill="#7F1D1D">(Input / Output / Emb.)</text>
    <!-- Arrow to Server Left -->
    <line x1="169" y1="90" x2="212" y2="90" stroke="#3B82F6" stroke-width="2" marker-end="url(#arrowB)"/>
    <line x1="169" y1="128" x2="212" y2="128" stroke="#DC2626" stroke-width="2" marker-end="url(#arrowR)"/>
    <text x="190" y="120" text-anchor="middle" font-size="8" font-weight="bold" fill="#DC2626">আপলোড</text>
    <!-- Server Left -->
    <rect x="215" y="48" width="142" height="105" rx="5" fill="#FFFFFF" stroke="#DC2626" stroke-width="1.2"/>
    <text x="286" y="66" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#991B1B">কৌতূহলী সার্ভার</text>
    <text x="286" y="84" text-anchor="middle" font-size="8.8" fill="#334155">সকল ওজন ও গ্লোবাল</text>
    <text x="286" y="97" text-anchor="middle" font-size="8.8" fill="#334155">মডেল দেখতে পায়</text>
    <rect x="223" y="108" width="126" height="36" rx="3" fill="#FECACA" stroke="#B91C1C"/>
    <text x="286" y="123" text-anchor="middle" font-size="8.8" font-weight="bold" fill="#7F1D1D">Cosine / Jacobian আক্রমণ</text>
    <text x="286" y="136" text-anchor="middle" font-size="8.5" fill="#7F1D1D">Loop-AUC: ০.৭৪৮–০.৭৬২!</text>
    <!-- Bottom explanation left -->
    <rect x="24" y="166" width="333" height="82" rx="5" fill="#FFFFFF" stroke="#FCA5A5"/>
    <text x="190" y="185" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#991B1B">ফলাফল (Leakage):</text>
    <text x="190" y="202" text-anchor="middle" font-size="8.8" fill="#334155">১. সার্ভার বা কৌতূহলী ক্লায়েন্ট (Secure Agg.-এও)</text>
    <text x="190" y="216" text-anchor="middle" font-size="8.8" fill="#334155">কাঁচা ডেটার মতোই কারখানার Control-Loop পড়ে ফেলে।</text>
    <text x="190" y="232" text-anchor="middle" font-size="8.8" fill="#B91C1C">২. সর্বাধিক ডিটেকশন (AUC-PR ০.৫৪৭) কিন্তু সর্বোচ্চ ফাঁস!</text>

    <!-- Right Box: FedPG -->
    <rect x="388" y="8" width="364" height="254" rx="8" fill="#F0FDF4" stroke="#16A34A" stroke-width="1.5"/>
    <text x="570" y="30" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#166534">খ. আমাদের পরীক্ষিত FedPG (Sensor-ওজন সাইটে গোপন)</text>
    <!-- Client Right -->
    <rect x="404" y="48" width="145" height="105" rx="5" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.2"/>
    <text x="476" y="66" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#0F172A">কারখানা / সাইট k</text>
    <rect x="414" y="75" width="125" height="30" rx="3" fill="#DBEAFE" stroke="#3B82F6"/>
    <text x="476" y="94" text-anchor="middle" font-size="9" fill="#1E3A8A">সাধারণ অংশ (θˢ): Shared</text>
    <rect x="414" y="112" width="125" height="32" rx="3" fill="#DCFCE7" stroke="#16A34A" stroke-dasharray="3,2"/>
    <text x="476" y="126" text-anchor="middle" font-size="8.8" font-weight="bold" fill="#166534">Private (θᵏᵖ) — লকড!</text>
    <text x="476" y="138" text-anchor="middle" font-size="8" fill="#14532D">সাইট ছেড়ে বাইরে যায় না</text>
    <!-- Arrow to Server Right -->
    <line x1="549" y1="90" x2="592" y2="90" stroke="#3B82F6" stroke-width="2" marker-end="url(#arrowB)"/>
    <text x="570" y="82" text-anchor="middle" font-size="8" font-weight="bold" fill="#1D4ED8">শুধু θˢ</text>
    <line x1="549" y1="128" x2="585" y2="128" stroke="#16A34A" stroke-width="1.5" stroke-dasharray="2,2"/>
    <text x="570" y="132" text-anchor="middle" font-size="12" font-weight="bold" fill="#DC2626">✖</text>
    <!-- Server Right -->
    <rect x="595" y="48" width="142" height="105" rx="5" fill="#FFFFFF" stroke="#16A34A" stroke-width="1.2"/>
    <text x="666" y="66" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#166534">সার্ভার (Aggregator)</text>
    <text x="666" y="84" text-anchor="middle" font-size="8.8" fill="#334155">কোনো Sensor-indexed</text>
    <text x="666" y="97" text-anchor="middle" font-size="8.8" fill="#334155">তথ্য পায় না</text>
    <rect x="603" y="108" width="126" height="36" rx="3" fill="#DCFCE7" stroke="#15803D"/>
    <text x="666" y="123" text-anchor="middle" font-size="8.8" font-weight="bold" fill="#166534">Topology ফাঁস শূন্য</text>
    <text x="666" y="136" text-anchor="middle" font-size="8.3" fill="#14532D">(Joint inversion-ও ব্যর্থ)</text>
    <!-- Bottom explanation right -->
    <rect x="404" y="166" width="333" height="82" rx="5" fill="#FFFFFF" stroke="#86EFAC"/>
    <text x="570" y="185" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#166534">ফলাফল (Privacy vs Cost):</text>
    <text x="570" y="202" text-anchor="middle" font-size="8.8" fill="#334155">১. কাঠামোগতভাবে সরাসরি টপোলজি আপলোড বন্ধ।</text>
    <text x="570" y="216" text-anchor="middle" font-size="8.8" fill="#334155">২. তবে গোপনীয়তার মূল্য সাইট-নির্ভর: HAI-এ GRU-র</text>
    <text x="570" y="232" text-anchor="middle" font-size="8.8" fill="#166534">AUC-PR ~০.১৪ কমে, কিন্তু BATADAL-এ খরচ শূন্য!</text>

    <defs>
      <marker id="arrowB" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="#3B82F6"/></marker>
      <marker id="arrowR" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="#DC2626"/></marker>
    </defs>
  </svg>
  <div class="fig-cap"><b>চিত্র ১.০ (ধারণাচিত্র):</b> সাধারণ <code>FedAvg</code> (বামে) বনাম আমাদের আংশিক-শেয়ারিং পদ্ধতি <code>FedPG</code> (ডানে)। প্রচলিত FL কাঁচা ডেটা না পাঠালেও <i>sensor-indexed</i> ওজন পাঠানোর কারণে কারখানার Control-Loop নকশা ফাঁস করে দেয়।</div>
</div>

<h2>২.২ সাহিত্যের ৪টি শূন্যস্থান (Research Gaps) ও ৩টি মূল প্রশ্ন (RQ1–RQ3)</h2>
<p>বিদ্যমান গবেষণাগুলো (যেমন DeepFed, FL-STAM, GDN, AutoFed, Fu et al.) পর্যালোচনা করে আমরা ৪টি স্পষ্ট শূন্যস্থান (Gap) চিহ্নিত করেছি:</p>
<ul>
  <li><b>Gap 1 (পরিমাপের অভাব):</b> Horizontal Federated ICS Anomaly Detection-এর শেয়ার করা প্যারামিটার থেকে কারখানার কতটুকু টপোলজি ফাঁস হয়—তা কাঁচা ডেটা এবং সেন্সরের নাম থেকে পাওয়া তথ্যের সাথে তুলনা করে আগে কখনোই মাপা হয়নি।</li>
  <li><b>Gap 2 (Secure Aggregation ও শক্তিশালী আক্রমণ):</b> প্রচলিত প্রতিরক্ষা হিসেবে পরিচিত Secure Aggregation বা Differential Privacy আসলেই এই টপোলজি ফাঁস ঠেকায় কি না, তা পরীক্ষা করা হয়নি।</li>
  <li><b>Gap 3 (গোপনীয়তার মূল্য অনুমান):</b> Sensor-indexed প্যারামিটার গোপন রাখলে (FedPG) ডিটেকশনের কতটুকু ক্ষতি হয় এবং কোনো কারখানা আক্রমণ-লেবেল ছাড়াই শুধু নিজস্ব validation loss দেখে সেই ক্ষতি অনুমান করতে পারে কি না—তা জানা ছিল না।</li>
  <li><b>Gap 4 (ত্রুটিপূর্ণ মূল্যায়ন ও পুনরুৎপাদন):</b> ICS গবেষণায় প্রায়ই test-statistic normalisation, test-label থ্রেশহোল্ড, point-adjustment কিংবা ডেটা-লিকেজ (যেমন Edge-IIoTset) থাকে, এবং একটিমাত্র ডেটাসেটে পরীক্ষা করা হয় (Lamberts et al. অনুযায়ী গড়ে ১.৩টি ডেটাসেট)।</li>
</ul>

<div class="box box-concept">
  <span class="box-title">আমাদের ৩টি মূল গবেষণা প্রশ্ন (Research Questions):</span>
  <ul>
    <li><b>RQ1 (Leakage — ফাঁস):</b> একজন সৎ-কিন্তু-কৌতূহলী সার্ভার ফ্ল্যাটেড বা ফেডারেটেড আপলোড থেকে কারখানার প্রকৃত Control-Loop জোড়াগুলোকে কতটা নির্ভুলভাবে (Loop-AUC) আলাদা করতে পারে? Secure Aggregation, Gradient Inversion বা Jacobian Model-Query আক্রমণ কি ফলাফল বদলায়?</li>
    <li><b>RQ2 (Cost — মূল্য):</b> সমস্ত sensor-indexed প্যারামিটার সাইটে ব্যক্তিগত রাখলে (FedPG) থ্রেশহোল্ড-মুক্ত ডিটেকশন গুণমানে (AUC-PR) কতটা খরচ হয়, এবং সাইটের validation loss কি সেই খরচ আগে থেকে জানাতে পারে?</li>
    <li><b>RQ3 (Choice & Calibration — সঠিক মডেল ও থ্রেশহোল্ড):</b> যখন টপোলজি গোপন রাখা বাধ্যতামূলক, তখন কোন মডেল পরিবারটি বেছে নেওয়া উচিত—বিশেষ করে প্রতি সাইটের validation ডেটায় নির্ধারিত নির্দিষ্ট থ্রেশহোল্ডে (FPR ও Localisation সহ)?</li>
  </ul>
</div>

<!-- ==================== CHAPTER 3 ==================== -->
<h1 class="chapter">অধ্যায় ৩: আমাদের সমাধান, পদ্ধতি ও মডেলসমূহ (Methodology & Models)</h1>

<h2>৩.১ ৯-ধাপের পরিমাপ কাঠামো (Measurement Framework) এবং FedPG</h2>
<p>আমরা শুধু একটি "নতুন ডিটেক্টর" দাবি না করে, সম্পূর্ণ নিরপেক্ষ ও পুনরুৎপাদনযোগ্য একটি <b>৯-ধাপের পরিমাপ কাঠামো (Measurement Framework)</b> তৈরি করেছি যা একই কোডপাইপলাইনে ৩টি ভিন্ন ডেটাসেটে চালানো হয়েছে:</p>

<div class="fig-wrap">
  <img src="{fig1}" alt="9-stage Measurement Framework">
  <div class="fig-cap"><b>চিত্র ৩.১ (পাইপলাইন):</b> সম্পূর্ণ ৯-ধাপের পরীক্ষামূলক কাঠামো। (১–৩) ডেটাসেট অডিট, সময়ের ধারাবাহিকতা অনুযায়ী ফেডারেটেড ক্লায়েন্ট ভাগ এবং কাঁচা ডেটা না পাঠিয়ে <b>Pooled Moments</b>-এর মাধ্যমে নরম্যালাইজেশন; (৪–৫) ২০ রাউন্ডের <code>FedAvg</code>, <code>FedPG</code> ও <code>Local-only</code> প্রশিক্ষণ; (৬–৭) ড্যাশবোর্ড বক্সে সার্ভারের দৃষ্টিভঙ্গি থেকে টপোলজি ফাঁস পরিমাপ; (৮–৯) প্রতি সাইটে নিজের validation ডেটা থেকে থ্রেশহোল্ড ক্যালিব্রেশন ও টেস্ট মূল্যায়ন।</div>
</div>

<h3>কীভাবে FedPG ও Federated Pooled Normalisation কাজ করে?</h3>
<p>প্রতিটি সাইটের (ক্লায়েন্ট <i>k</i>) মডেলের প্যারামিটার <code>θ<sub>k</sub></code>-কে দুই ভাগে ভাগ করা হয়: সাধারণ বা sensor-agnostic অংশ <code>θ<sup>s</sup></code> এবং সেন্সর-নির্দিষ্ট অংশ <code>θ<sub>k</sub><sup>p</sup></code>।</p>
<div class="math-box">
  <b>FedAvg:</b> w<sup>r+1</sup> = Σ<sub>k=1..K</sub> (n<sub>k</sub> / n) · w<sub>k</sub><sup>r</sup> &nbsp;&nbsp;|&nbsp;&nbsp;
  <b>FedPG:</b> θ<sub>k</sub> = (θ<sup>s</sup>, θ<sub>k</sub><sup>p</sup>), যেখানে কেবল θ<sub>s,r+1</sub> = Σ<sub>k=1..K</sub> (n<sub>k</sub> / n) · θ<sub>k</sub><sup>s,r</sup> আপলোড হয়।<br>
  <b>Federated Normalisation:</b> প্রতিটি সাইট কেবল (n<sub>k</sub>, Σx, Σx²) পাঠায় &nbsp;⇒&nbsp; μ = (Σ S<sub>1,k</sub>)/(Σ n<sub>k</sub>), &nbsp; σ² = (Σ S<sub>2,k</sub>)/(Σ n<sub>k</sub>) − μ²।
</div>
<p><b>গুরুত্বপূর্ণ সততা:</b> সেন্সর-নির্দিষ্ট অংশ সাইটে রেখে দেওয়ার কৌশলটি নিজে একদম নতুন নয় (ট্রাফিক প্রেডিকশনে <code>AutoFed (2025)</code> বা <code>FedRep (2021)</code>-এ ছিল); আমাদের মৌলিক অবদান হলো ICS অ্যানোমালি ডিটেকশনে এর দ্বারা <b>কতটা ফাঁস বন্ধ হয় এবং ডিটেকশনের কত মূল্য দিতে হয়</b> তার প্রথম পূর্ণাঙ্গ পরিমাণগত পরিমাপ ও বিশ্লেষণ।</p>

<h2>৩.২ আমাদের ব্যবহৃত সকল ডিটেক্টর ও বেসলাইন মডেল</h2>
<table>
  <tr><th style="width:19%;">মডেল / বেসলাইন</th><th style="width:18%;">ধরন ও প্যারামিটার</th><th style="width:35%;">সহজ বাংলায় কাজের ধরন</th><th style="width:28%;">FedPG-তে কোন অংশ ব্যক্তিগত থাকে?</th></tr>
  <tr><td><b>Z-score & Persistence</b></td><td>মডেল-বিহীন (০ প্যারাম)</td><td><b>Z-score:</b> বর্তমান মান গড় থেকে কত বিচ্যুত; <b>Persistence:</b> "পরের মুহূর্তের মান = এখনকার মান"।</td><td>প্রযোজ্য নয় (কোনো প্রশিক্ষণ নেই)</td></tr>
  <tr><td><b>Isolation Forest</b></td><td>ক্লাসিক্যাল ML (কেন্দ্রীয়)</td><td>বর্তমান সময়ের সেন্সর ভেক্টরগুলোকে র‍্যান্ডম ট্রি দিয়ে বিচ্ছিন্ন করে অ্যানোমালি খোঁজে।</td><td>কেন্দ্রীয় রেফারেন্স (প্রাইভেসি ছাড়া)</td></tr>
  <tr><td><b>MLP Forecaster</b></td><td>Feed-Forward (৯৫৬K)</td><td>পুরো W-সেকেন্ডের উইন্ডো চ্যাপ্টা করে ২টি লুকানো স্তর (২৫৬ ইউনিট, GELU) দিয়ে পরের ধাপ অনুমান করে।</td><td>FedAvg-এ সব শেয়ার হয় (FedPG নেই)</td></tr>
  <tr><td><b>GRU Forecaster</b></td><td>Recurrent (১৭৮K)</td><td>২-স্তরের GRU (Hidden=128) দিয়ে সময়ের ধারাবাহিকতা শেখে এবং শেষে Linear Head দিয়ে সব সেন্সর অনুমান করে।</td><td><b>FedPG:</b> ১ম স্তরের ইনপুট ওয়েট (<code>weight_ih_l0</code>) এবং আউটপুট স্তর (<code>head</code>) ব্যক্তিগত।</td></tr>
  <tr><td><b>GRU-PG</b></td><td>Factored GRU (২১৩K)</td><td>GRU-এর ইনপুট (<code>N→H</code>) ও আউটপুট (<code>H→N</code>) প্রোজেকশন আলাদা করে ফেলা, যাতে কোর রিকারেন্ট অংশ শেয়ার থাকে।</td><td>ইনপুট ও আউটপুট সেন্সর ম্যাপ (<code>node_in</code>, <code>node_out</code>)।</td></tr>
  <tr><td><b>USAD</b> (KDD 2020)</td><td>Adversarial AE (২২.০M)</td><td>দুইটি অটোএনকোডার প্রতিদ্বন্দ্বিতামূলকভাবে উইন্ডো পুনর্গঠন করে (২.২ কোটি প্যারামিটার, ~৮৪ MB/রাউন্ড)।</td><td>FedAvg (বিশাল সাইজের কারণে FL-এ ভেঙে পড়ে)।</td></tr>
  <tr><td><b>GDN</b> (AAAI 2021)</td><td>Graph Attention (১৬K)</td><td>প্রকাশিত বেসলাইন: প্রতিটি সেন্সরের embedding শিখে top-k প্রতিবেশী বেছে Graph Attention চালায়।</td><td><code>node_emb</code> (সেন্সর এমবেডিং ভেক্টর)।</td></tr>
  <tr class="highlight"><td><b>ST-GNN (আমাদের)</b></td><td>TCN + Top-k Graph + Residual (৪৬.৮K)</td><td>প্রতিটি সেন্সরের জন্য Strided TCN এনকোডার → শেখা top-k সেন্সর গ্রাফে Attention → <b>Residual Forecast</b> (<code>x<sub>t-1</sub> + Δ</code>)।</td><td><code>node_emb</code> (~৩,৬৪৮ প্যারাম); প্রতি রাউন্ডে আপলোড মাত্র <b>০.১৬৫ MB</b>!</td></tr>
  <tr class="highlight"><td><b>Hybrid ST-GNN-GRU</b></td><td>ST-GNN + Global GRU (২৫৮.৭K)</td><td>ST-GNN-এর গ্রাফ শাখার পাশাপাশি সব সেন্সরের ওপর একটি Global GRU প্রসঙ্গ যোগ করা নতুন মডেল।</td><td><code>node_emb</code> এবং সেন্সর ইনপুট ম্যাপ (<code>node_*</code>)।</td></tr>
</table>

<div class="math-box">
  <b>ST-GNN-এর মূল গাণিতিক ধাপ:</b><br>
  প্রতিবেশী নির্বাচন: 𝒩<sub>i</sub> = TopK<sub>j≠i</sub> cos(v<sub>i</sub>, v<sub>j</sub>) &nbsp;|&nbsp;
  Attention ওজন: α<sub>ij</sub> = softmax<sub>j∈𝒩i∪{{i}}</sub>(LeakyReLU(aᵀ[g<sub>i</sub> ‖ g<sub>j</sub>])) &nbsp;|&nbsp;
  <b>Residual Forecast:</b> x̂<sub>t,i</sub> = x<sub>t−1,i</sub> + φ(LayerNorm(z<sub>i</sub> ⊙ v<sub>i</sub> ‖ h<sub>i</sub>))
</div>

<!-- SVG Diagram 2: ST-GNN Architecture -->
<div class="fig-wrap">
  <svg viewBox="0 0 760 155" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: 'Nirmala UI', 'Segoe UI', sans-serif;">
    <rect x="6" y="6" width="748" height="143" rx="7" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.2"/>
    <text x="380" y="24" text-anchor="middle" font-size="11" font-weight="bold" fill="#0F3460">ST-GNN + Per-Site Calibration কীভাবে কাজ করে (ধাপে ধাপে প্রবাহচিত্র)</text>
    <!-- Box 1 -->
    <rect x="18" y="40" width="112" height="72" rx="5" fill="#EFF6FF" stroke="#3B82F6"/>
    <text x="74" y="60" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#1E3A8A">১. ইনপুট উইন্ডো</text>
    <text x="74" y="75" text-anchor="middle" font-size="8.2" fill="#334155">গত W সেকেন্ডের</text>
    <text x="74" y="88" text-anchor="middle" font-size="8.2" fill="#334155">সব সেন্সরের মান</text>
    <text x="74" y="102" text-anchor="middle" font-size="8" fill="#475569">(Pooled Norm)</text>
    <line x1="130" y1="76" x2="148" y2="76" stroke="#0F3460" stroke-width="1.8" marker-end="url(#arr2)"/>
    <!-- Box 2 -->
    <rect x="150" y="40" width="122" height="72" rx="5" fill="#EFF6FF" stroke="#3B82F6"/>
    <text x="211" y="60" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#1E3A8A">২. TCN এনকোডার</text>
    <text x="211" y="75" text-anchor="middle" font-size="8.2" fill="#334155">প্রতি সেন্সরের</text>
    <text x="211" y="88" text-anchor="middle" font-size="8.2" fill="#334155">সময়ভিত্তিক বৈশিষ্ট্য</text>
    <text x="211" y="102" text-anchor="middle" font-size="8" fill="#1D4ED8">hᵢ (Shared)</text>
    <line x1="272" y1="76" x2="290" y2="76" stroke="#0F3460" stroke-width="1.8" marker-end="url(#arr2)"/>
    <!-- Box 3 -->
    <rect x="292" y="40" width="136" height="72" rx="5" fill="#DCFCE7" stroke="#16A34A" stroke-width="1.4"/>
    <text x="360" y="59" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#166534">৩. Top-k Graph Attn</text>
    <text x="360" y="74" text-anchor="middle" font-size="8.2" fill="#14532D">শেখা vᵢ দিয়ে প্রতিবেশী</text>
    <text x="360" y="87" text-anchor="middle" font-size="8.2" fill="#14532D">সেন্সরের তথ্য মেশায়</text>
    <text x="360" y="102" text-anchor="middle" font-size="8" font-weight="bold" fill="#166534">(vᵢ সাইটে গোপন!)</text>
    <line x1="428" y1="76" x2="446" y2="76" stroke="#0F3460" stroke-width="1.8" marker-end="url(#arr2)"/>
    <!-- Box 4 -->
    <rect x="448" y="40" width="128" height="72" rx="5" fill="#FEF3C7" stroke="#D97706"/>
    <text x="512" y="59" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#92400E">৪. Residual Skip</text>
    <text x="512" y="74" text-anchor="middle" font-size="8.2" fill="#78350F">x̂ₜ = xₜ₋₁ + Δ</text>
    <text x="512" y="88" text-anchor="middle" font-size="8.2" fill="#78350F">ধীর লেভেল-শিফট</text>
    <text x="512" y="102" text-anchor="middle" font-size="8" fill="#92400E">ব্যর্থতা ঠেকায় (0% FPR!)</text>
    <line x1="576" y1="76" x2="594" y2="76" stroke="#0F3460" stroke-width="1.8" marker-end="url(#arr2)"/>
    <!-- Box 5 -->
    <rect x="596" y="40" width="144" height="72" rx="5" fill="#FEE2E2" stroke="#DC2626"/>
    <text x="668" y="59" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#991B1B">৫. স্কোর ও রুট-কজ</text>
    <text x="668" y="74" text-anchor="middle" font-size="8.2" fill="#7F1D1D">Val Median/IQR দিয়ে</text>
    <text x="668" y="87" text-anchor="middle" font-size="8.2" fill="#7F1D1D">নরম্যালাইজ → τ অ্যালার্ম</text>
    <text x="668" y="102" text-anchor="middle" font-size="8" font-weight="bold" fill="#991B1B">+ AC@1 (কোন প্রসেস?)</text>
    <text x="380" y="135" text-anchor="middle" font-size="8.4" fill="#475569">(Hybrid ST-GNN-GRU-তে ধাপ ৩-এর সমান্তরালে সব সেন্সরের ওপর একটি Global GRU শাখা যোগ করা হয়)</text>
    <defs>
      <marker id="arr2" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="#0F3460"/></marker>
    </defs>
  </svg>
</div>

<h2>৩.৩ সাইট-ভিত্তিক Calibration, Threshold (τ) ও Root-Cause Localisation</h2>
<p>প্রতিটি কারখানা নিজস্ব ডেটায় মডেলটি ক্যালিব্রেট করে, যাতে টেস্ট ডেটার কোনো তথ্য (Zero Leakage) ব্যবহার না হয়:</p>
<ol>
  <li><b>Median ও IQR দিয়ে Robust Normalisation:</b> প্রতিটি সেন্সরের আলাদা ভুল <code>|x̂<sub>t,i</sub> − x<sub>t,i</sub>|</code>-কে ওই সাইটের নিজস্ব <b>Validation ডেটার</b> (শেষ ১০% স্বাভাবিক সময়) Median (<code>m<sub>i</sub></code>) ও Interquartile Range (<code>IQR<sub>i</sub></code>) দিয়ে ভাগ করা হয়: <code>ẽ<sub>t,i</sub> = (|x̂<sub>t,i</sub> − x<sub>t,i</sub>| − m<sub>i</sub>) / (IQR<sub>i</sub> + 0.01)</code>।</li>
  <li><b>সর্বোচ্চ স্কোর ও Smoothing:</b> প্রতিটি মুহূর্তে সব সেন্সরের মধ্যে সর্বোচ্চ নরমালাইজড ত্রুটি নিয়ে তার ৫-ধাপের Causal Moving Average নেওয়া হয় (<code>s<sub>t</sub></code>)।</li>
  <li><b>স্থির Threshold (<code>τ</code>):</b> সাইটের সম্পূর্ণ validation ডেটায় পাওয়া সর্বোচ্চ স্কোরই <code>τ = max<sub>t∈val</sub> s<sub>t</sub></code>। টেস্ট শুরু হওয়ার আগেই এটি লক করে দেওয়া হয়।</li>
  <li><b>Root-Cause Localisation (<code>AC@k</code>):</b> কোনো আক্রমণ ঘটনা <i>E</i>-এর সময় প্রতিটি প্রসেসের (যেমন HAI 21.03-এ P1 Boiler, P2 Turbine, P3 Water, P4 Power) ভেতরের সেন্সরগুলোর গড় নরমালাইজড এরর দেখে প্রসেসগুলোকে র‍্যাংক করা হয় (<code>S<sub>p</sub> = max<sub>i∈𝒫p</sub> mean<sub>t∈E</sub> ẽ<sub>t,i</sub></code>)। ১ নম্বরে আসল আক্রান্ত প্রসেস থাকলে তাকে <b>AC@1</b> বলে।</li>
</ol>

<!-- ==================== CHAPTER 4 ==================== -->
<h1 class="chapter">অধ্যায় ৪: ব্যবহৃত ডেটাসেট, ডেটা অডিট ও প্রি-প্রসেসিং (Datasets & Audits)</h1>

<h2>৪.১ মূল ৩টি ICS ডেটাসেট: HAI 21.03, HAI 23.05 ও BATADAL</h2>
<p>আমাদের গবেষণায় দুটি সম্পূর্ণ ভিন্ন প্রকৃতির ব্যবস্থার (একটি বাস্তব হার্ডওয়্যার টেস্টবেড এবং একটি হাইড্রোলিক পানি সরবরাহ নেটওয়ার্ক) তিনটি ডেটাসেট ব্যবহার করা হয়েছে। প্রতিটি ক্লায়েন্ট তৈরি করা হয়েছে সময়ের ধারাবাহিকতা ভেঙে নয়, বরং <b>Contiguous Operating Periods</b> (ধারাবাহিক পরিচালন সময়কাল) ভাগ করে—যাতে সময়ের ধারাবাহিকতা ও বাস্তব Non-IID (সময়ভেদে ভিন্ন অপারেটিং রেজিম) বৈশিষ্ট্য বজায় থাকে।</p>

<table>
  <tr><th>বৈশিষ্ট্য (Property)</th><th>HAI 21.03 (মূল বেঞ্চমার্ক)</th><th>HAI 23.05 (দ্বিতীয় সংস্করণ)</th><th>BATADAL (C-Town পানি নেটওয়ার্ক)</th></tr>
  <tr><td><b>সিস্টেম ও ডোমেইন</b></td><td>HIL ICS Testbed (Boiler, Turbine, Water Treatment, Power) — দক্ষিণ কোরিয়া</td><td>একই HIL ICS Testbed-এর নতুন ভার্সন (২০২২-এ রেকর্ডকৃত, নতুন কুলিং লুপসহ)</td><td>সিমুলেটেড C-Town মিউনিসিপ্যাল পানি সরবরাহ নেটওয়ার্ক (৭টি ট্যাঙ্ক, ১১টি পাম্প, ভালভ)</td></tr>
  <tr><td><b>Sampling Interval</b></td><td>প্রতি ১ সেকেন্ডে ১ সারি</td><td>প্রতি ১ সেকেন্ডে ১ সারি</td><td>প্রতি ১ ঘণ্টায় ১ সারি</td></tr>
  <tr><td><b>সেন্সর (Raw / Kept)</b></td><td><b>৭৯ / ৫৭</b> (২২টি ধ্রুবক বাদ)</td><td><b>৮৬ / ৬৬</b> (২০টি ধ্রুবক বাদ)</td><td><b>৪৩ / ৩৬</b> (৭টি ধ্রুবক বাদ)</td></tr>
  <tr><td><b>Federated Clients</b></td><td><b>৬টি ক্লায়েন্ট</b> (<code>train1..3</code> প্রতিটিকে ২ ভাগে ভাগ করে)</td><td><b>৮টি ক্লায়েন্ট</b> (<code>hai-train1..4</code> প্রতিটিকে ২ ভাগে ভাগ করে)</td><td><b>৪টি ক্লায়েন্ট</b> (১ স্বাভাবিক বছরের ৪টি ঋতু)</td></tr>
  <tr><td><b>Train / Validation সারি</b></td><td>৮২৯,৪৪৩ / ৯২,১৬০ (শেষ ১০%)</td><td>৮০৬,৭৬০ / ৮৯,৬৪০ (শেষ ১০%)</td><td>৭,৮৮৫ / ৮৭৬ (শেষ ১০%)</td></tr>
  <tr><td><b>Test ফাইল ও আক্রমণ</b></td><td><code>test1..5</code>: ৪০২,০০৫ সারি (২.২% আক্রমণ), <b>৫০টি Attack Events</b></td><td><code>test1..2</code>: ২৮৪,৪০০ সারি (৪.০% আক্রমণ), <b>৫২টি Attack Events</b></td><td><code>train2</code> (dataset04) + <code>test</code>: ৬,২৬৬ সারি (১৪.৩% আক্রমণ), <b>১৪টি Events (৭+৭)</b></td></tr>
  <tr><td><b>Process-Level Labels?</b></td><td><b>হ্যাঁ</b> (<code>attack_P1/P2/P3</code> আছে ⇒ Localisation মাপা যায়)</td><td><b>না</b> (শুধু স্বাভাবিক/আক্রমণ লেবেল; Localisation সম্ভব নয়)</td><td><b>না</b> (শুধু প্রকাশিত সময়সূচি থেকে আক্রমণ সময়সীমা নেওয়া)</td></tr>
  <tr><td><b>Topology Ground Truth</b></td><td><b>৪৫টি</b> নথিভুক্ত লুপ জোড়া (৪৮২ প্রার্থী জোড়ার মধ্যে)</td><td><b>৩৮টি</b> লুপ জোড়া (৪৯৬ প্রার্থীর মধ্যে; ৬টি অজ্ঞাত DCS পয়েন্ট বাদ)</td><td><b>৫১টি</b> লুপ জোড়া (৬০০ প্রার্থীর মধ্যে; <code>CTOWN.INP</code> <code>[CONTROLS]</code> থেকে)</td></tr>
</table>

<div class="box box-warn">
  <span class="box-title">ডেটা সংগ্রহে বিশেষ যাচাইকরণ (Data Integrity Checks):</span>
  <ul>
    <li><b>HAI 23.05:</b> GitHub আর্কাইভে শুধু Git-LFS pointer ছিল। আমরা মূল ফাইল নামিয়ে প্রতিটির <b>SHA-256 হ্যাশ</b> মিলিয়ে যাচাই করেছি। <code>label-test2.csv</code>-তে টাইমস্ট্যাম্প মিনিট পর্যন্ত ছাঁটা ছিল—প্রতি সারির মিনিট মিলিয়ে (mismatch হলে loader থেমে যায়) সারি-ক্রমে মেলানোয় ৫২টি আক্রমণ official summary-র সাথে সেকেন্ড পর্যন্ত মিলে গেছে।</li>
    <li><b>BATADAL:</b> ফাইলগুলোতে আংশিক লেবেল (<code>-999</code>) থাকায় Taormina et al. (2018) / EPyT-Flow প্রকাশিত timeline থেকে ১৪টি আক্রমণ তৈরি করা হয়েছে। একটি ইউনিট টেস্ট সরাসরি <code>CTOWN.INP</code> ফাইল থেকে ৫১টি কন্ট্রোল-লুপ পুনরায় বের করে যাচাই করে।</li>
    <li><b>Physical Blueprint (<code>phy_boiler.json</code>) কেন ব্যবহার করা যায়নি?</b> HAI আর্কাইভের <code>phy_boiler.json</code>-এ যন্ত্রের নাম <code>TK01, PCV01</code> আকারে আছে যা HAI 21.03 ট্যাগের সাথে ১-থেকে-১ মেলে না। তাই আমরা কোনো পূর্বনির্ধারিত গ্রাফ ব্যবহার না করে মডেলকে নিজে থেকেই সেন্সর-গ্রাফ শিখতে (Learned Graph) দিয়েছি।</li>
  </ul>
</div>

<h2>৪.২ ডেটা অডিট: কেন Edge-IIoTset ও ToN-IoT মূল টপোলজি গবেষণায় রাখা হয়নি?</h2>
<p>মূল গবেষণা প্রস্তাবে (<code>idea.pdf</code>) এবং প্রাথমিক খসড়ায় <b>Edge-IIoTset</b> ও <b>ToN-IoT</b> ডেটাসেট ছিল। কিন্তু কঠোর বৈজ্ঞানিক অডিট চালিয়ে আমরা গুরুত্বপূর্ণ ত্রুটি আবিষ্কার করি (যা <code>results/tables/edge_serialisation_audit.md</code> ও <code>toniot_audit.md</code>-এ নথিভুক্ত):</p>

<div class="two-col">
  <div class="box box-bad" style="margin:0;">
    <span class="box-title">১. Edge-IIoTset Serialisation ত্রুটি (১০০% ভুয়া অ্যাকুরেসি!)</span>
    <code>ML-EdgeIIoT-dataset.csv</code>-এ <code>dns.qry.name.len</code>, <code>mqtt.conack.flags</code>, <code>mqtt.protoname</code>, <code>mqtt.topic</code> এবং আমাদের নতুন চিহ্নিত <code>mqtt.msg</code> কলামে স্বাভাবিক ডেটায় মান লেখা হয়েছে <code>"0"</code> (integer) আর আক্রমণে লেখা হয়েছে <code>"0.0"</code> (float)! ফলে One-hot encoding করলে একটিমাত্র কলাম (<code>mqtt.topic_0.0</code>) একাই <b>১.০০০ AUC</b> দিয়ে দেয়!
    <br><b>সংশোধনের পর:</b> string-কে canonical সংখ্যায় রূপান্তর করলে Supervised MLP F1 <code>১.০০০ → ০.৯৪৮</code> এবং Unsupervised AE AUC-ROC <code>০.৯৯৮ → ০.৭২৮</code>-এ নেমে আসে। সংশোধিত ডেটায় ৫-ক্লায়েন্ট FL-এ IID <code>FedAvg</code> পায় <b>০.৭১৩</b> (Local ০.৭০৯) এবং Dirichlet Non-IID <code>FedAvg</code> পায় <b>০.৬৮৫</b> (Local ০.৬৬২)। এটি ট্যাবুলার নেটওয়ার্ক ট্রাফিক বলে এখানে কোনো ফিজিক্যাল সেন্সর গ্রাফ নেই।
  </div>
  <div class="box box-bad" style="margin:0;">
    <span class="box-title">২. ToN-IoT উপযুক্ততা নিরীক্ষা (Audit → বর্জন)</span>
    <code>audit_toniot.py</code> দিয়ে ৭টি ডিভাইসের ফাইল পরীক্ষা করে ৪টি বড় সমস্যা পাওয়া গেছে:
    <ul style="margin-bottom:0;">
      <li><b>কোনো Sensor-Matrix নেই:</b> প্রতিটি ডিভাইসে মাত্র ২–৪টি আলাদা ফিচার; ৪০,০৫,৪৪টি টাইমস্ট্যাম্পের মধ্যে মাত্র <b>৭.৪%</b> (২৯,৭১৭টি) সব ডিভাইসে আছে। তাই কোনো গ্রাফ গঠন করা সম্ভব নয়।</li>
      <li><b>মানের মধ্যে আক্রমণ সংকেত নেই:</b> <code>Fridge</code> (AUC <b>০.৪৯৮</b>), <code>Motion_Light</code> (<b>০.৪৯৯</b>) ও <code>Thermostat</code> (<b>০.৫০৫</b>)-এ শুধু সেন্সরের মান দেখে আক্রমণ চেনার ক্ষমতা লটারির সমান!</li>
      <li><b>Timestamp ফাঁস:</b> শুধু timestamp দিলেই AUC <b>০.৯৯৮–০.৯৯৯</b> হয়ে যায় কারণ আক্রমণ নির্দিষ্ট সময়ে জড়ো করা।</li>
      <li><b>Duplicate ও ফাঁকা সারি:</b> <code>Garage_Door</code>-এ ৬৫.৪% ও <code>Motion_Light</code>-এ ৫০.৮% হুবহু ডুপ্লিকেট সারি এবং ২১,৩৩৫টি ফাঁকা সারি আছে।</li>
    </ul>
  </div>
</div>
<p class="table-cap" style="margin-top:4pt;">এছাড়া Tennessee Eastman (TEP) ডেটাসেটে প্রকৃত কন্ট্রোল কাঠামো ডেটার সাথে নথিভুক্ত নয় এবং এর অ্যানোমালিগুলো সাইবার আক্রমণ নয় বরং প্রসেস ফল্ট—তাই সেটিও বাদ দেওয়া হয়েছে।</p>

<!-- ==================== CHAPTER 5 ==================== -->
<h1 class="chapter">অধ্যায় ৫: টপোলজি ফাঁসের ফলাফল (RQ1 — Topology Leakage)</h1>

<h2>৫.১ সাধারণ Cosine, Secure Aggregation ও নাম-ভিত্তিক Baseline-এর চেয়ে বেশি ফাঁস</h2>
<p>প্রতিটি মডেলে (<code>FedAvg</code>-এর অধীনে) সার্ভার যে <i>sensor-indexed</i> প্যারামিটারগুলো পায়, তা থেকে প্রতিটি সেন্সর-জোড়ার cosine similarity (<code>|v<sub>i</sub>ᵀ v<sub>j</sub>| / (‖v<sub>i</sub>‖‖v<sub>j</sub>‖)</code>) বের করে মাপা হয়েছে প্রকৃত Control-Loop জোড়াগুলো কতটা ওপরে আসে (<code>Loop-AUC</code>, যেখানে ০.৫ মানে কোনো তথ্য নেই):</p>

<table>
  <tr><th>আপলোডকৃত মডেল ও অংশ (Cosine Attacker)</th><th class="n">HAI 21.03</th><th class="n">HAI 23.05</th><th class="n">BATADAL</th><th class="n">ডিটেকশন (AUC-PR, 21.03)</th></tr>
  <tr class="alert"><td><b>GRU + FedAvg (পুরো সেন্সর ব্লক: input + head)</b></td><td class="n bad-val">0.674 ± 0.027</td><td class="n bad-val">0.696 ± 0.010</td><td class="n bad-val">0.647 ± 0.014</td><td class="n"><b>0.547</b> (সেরা)</td></tr>
  <tr class="alert"><td>&nbsp;&nbsp;↳ শুধু <b>GRU Output Layer (Head)</b> (লেবেল-নির্বাচিত upper value)</td><td class="n bad-val">0.748 ± 0.009</td><td class="n bad-val">0.762 ± 0.013</td><td class="n bad-val">0.746 ± 0.028</td><td class="n">–</td></tr>
  <tr><td>&nbsp;&nbsp;↳ শুধু GRU Input Weights</td><td class="n">0.557 ± 0.055</td><td class="n">0.585 ± 0.030</td><td class="n">0.621 ± 0.035</td><td class="n">–</td></tr>
  <tr class="alert"><td><b>MLP + FedAvg (পুরো সেন্সর ব্লক)</b></td><td class="n bad-val">0.672 ± 0.017</td><td class="n bad-val">0.720 ± 0.002</td><td class="n bad-val">0.651 ± 0.022</td><td class="n">0.414 (23.05-এ সেরা 0.354)</td></tr>
  <tr><td>&nbsp;&nbsp;↳ শুধু MLP Output Layer</td><td class="n">0.704 ± 0.032</td><td class="n">0.664 ± 0.021</td><td class="n">0.669 ± 0.024</td><td class="n">–</td></tr>
  <tr><td><b>ST-GNN + FedAvg (Node Embeddings)</b></td><td class="n">0.573 ± 0.007</td><td class="n">0.614 ± 0.063</td><td class="n">0.544 ± 0.013</td><td class="n">0.421</td></tr>
  <tr><td><b>GRU-PG + FedAvg (Input + Output Maps)</b></td><td class="n">0.542 ± 0.038</td><td class="n">0.580 ± 0.017</td><td class="n">0.657 ± 0.009</td><td class="n">0.304</td></tr>
  <tr><td>GRU + FedPG (শুধু Head Private; Input আপলোড)</td><td class="n">0.540 ± 0.038</td><td class="n">0.593 ± 0.013</td><td class="n">0.627 ± 0.036</td><td class="n">0.331</td></tr>
  <tr class="highlight"><td><b>যেকোনো FedPG (সব Sensor-Indexed অংশ Private)</b></td><td class="n good-val">আপলোড হয় না</td><td class="n good-val">আপলোড হয় না</td><td class="n good-val">আপলোড হয় না</td><td class="n">ST-GNN: 0.407 / GRU: 0.407</td></tr>
  <tr><td><i>রেফারেন্স: সাইটের কাঁচা ডেটা |corr| (95% CI)</i></td><td class="n">0.671 [0.52, 0.84]</td><td class="n">0.701 [0.59, 0.84]</td><td class="n">0.582 [0.41, 0.77]</td><td class="n">–</td></tr>
  <tr><td><i>রেফারেন্স: শুধুমাত্র নাম-Heuristic (Name-only)</i></td><td class="n">0.580 [0.51, 0.69]</td><td class="n">0.657 [0.55, 0.79]</td><td class="n">0.686 [0.63, 0.75]</td><td class="n">–</td></tr>
</table>

<div class="two-col">
  <div class="fig-wrap" style="margin:0;">
    <img src="{fig3}" alt="Leakage by block">
    <div class="fig-cap"><b>চিত্র ৫.১ (<code>fig3_leak_blocks.png</code>):</b> FedAvg-এ কোন স্তরের ওজন কতটা টপোলজি ফাঁস করে। তিনটি ডেটাসেটেই <code>GRU output layer</code> (০.৭৪৮ / ০.৭৬২ / ০.৭৪৬) কাঁচা ডেটার অনুভূমিক রেখাকেও ছাড়িয়ে যায়।</div>
  </div>
  <div class="fig-wrap" style="margin:0;">
    <img src="{fig2}" alt="Detection vs Leakage Tradeoff">
    <div class="fig-cap"><b>চিত্র ৫.২ (<code>fig2_tradeoff.png</code>):</b> Detection বনাম Leakage। ডানদিকের ওপরে থাকা সেরা ডিটেক্টরগুলোই (GRU/MLP FedAvg) সবচেয়ে বেশি ফাঁস করে; সবুজ বর্গগুলো (FedPG) কোনো sensor ওজন আপলোড করে না।</div>
  </div>
</div>

<div class="box box-good" style="margin-top:8pt;">
  <span class="box-title">টপোলজি ফাঁস নিয়ে ৪টি নির্ণায়ক বৈজ্ঞানিক প্রমাণ:</span>
  <ol style="margin-bottom:0;">
    <li><b>Secure Aggregation কোনো সমাধান নয়:</b> শুধু মিলিত (Aggregate) গ্লোবাল মডেল আক্রমণ করেও <code>GRU</code>-তে পাওয়া গেছে <b>০.৬৬৯ / ০.৬৯৮ / ০.৬৪৬</b> এবং <code>MLP</code>-তে <b>০.৬৯০ / ০.৭২৩ / ০.৬৫০</b>—অর্থাৎ একক আপলোডের প্রায় হুবহু সমান!</li>
    <li><b>ট্যাগ নামের বাইরে অতিরিক্ত তথ্য ফাঁস (Name-Conditional Leakage):</b> একই লুপের ট্যাগে নম্বর মিলে যায় বলে (যেমন <code>LIT01–LCV01</code>, BATADAL-এ <code>T1–PU1</code>), নাম-heuristic একাই ০.৫৮০ / ০.৬৫৭ / ০.৬৮৬ পায়। কিন্তু যেসব জোড়ার নাম দেখে আলাদা করা অসম্ভব (নাম-heuristic যেখানে ঠিক <b>০.৫০০</b> পায়), সেখানেও আমাদের মডেলের প্যারামিটার <b>০.৬১৩ থেকে ০.৭৭৯</b> Loop-AUC পেয়েছে (১২টি সংকেতের ১১টির 95% CI ০.৫-এর ওপরে; <code>name_conditional_leakage.md</code>)! BATADAL-এ কাঁচা ডেটা নামের বাইরে কিছু যোগ করতে পারে না ([০.৪৮৩, ০.৮০৫]), কিন্তু মডেলের ওজন পারে।</li>
    <li><b>Paired Bootstrap সংশোধনী:</b> লুপ-সংখ্যা কম (৬–৮টি লুপ) হওয়ায় bootstrap CI ±০.১০ চওড়া। তাই আমরা সততার সাথে বলি মডেলের ফাঁস কাঁচা ডেটার <i>"কাছাকাছি"</i> (সমতুল্যতা বা equivalence প্রমাণিত নয়, তবে BATADAL aggregate Jacobian কাঁচা ডেটাকে ছাড়িয়ে যায় +০.১০৫/+০.১৪৫)।</li>
    <li><b>Learned / Ensemble আক্রমণকারী:</b> কাঁচা ডেটায় আংশিক-জ্ঞানের learned আক্রমণকারী ০.৭৯৮/০.৭৭০ পায়, কিন্তু মডেলের প্যারামিটারে সাধারণ cosine-এর সমান বা সামান্য বেশি হয়।</li>
  </ol>
</div>

<h2>৫.২ শক্তিশালী আক্রমণ: Gradient Inversion, Jacobian Query ও Multi-Round FedPG Attack (নভেম্বর ২৪–২৬)</h2>
<p>প্রথম রিভিউয়ের পর আমরা পরীক্ষা করেছি: শুধু ওজনের cosine similarity না দেখে, একজন শক্তিশালী আক্রমণকারী যদি <b>Gradient Inversion</b> (ভুয়া ডেটা অপটিমাইজ করে গ্রেডিয়েন্ট মেলানো, Geiping et al.) কিংবা <b>Jacobian Model-Query</b> (মডেলকে র‍্যান্ডম নয়েজ ইনপুট দিয়ে সেন্সর-আউটপুটের সংবেদনশীলতা বা ∂ŷ/∂x মাপা) চালায়, তবে FedPG টিকে থাকে কি না?</p>

<table>
  <tr><th>আক্রমণ পদ্ধতি (সর্বশেষ রাউন্ডে)</th><th class="n">HAI 21.03</th><th class="n">HAI 23.05</th><th class="n">BATADAL</th><th>ব্যাখ্যা (সরল বাংলায়)</th></tr>
  <tr><td>GRU + FedAvg: Gradient Inversion (ক্লায়েন্ট আপলোড)</td><td class="n">0.577 ± 0.013</td><td class="n">0.584 ± 0.013</td><td class="n">0.681 ± 0.010</td><td>শেষ রাউন্ডের গ্রেডিয়েন্ট ইনভার্সন দুর্বল।</td></tr>
  <tr class="alert"><td><b>MLP + FedAvg: Jacobian Query (Aggregate মডেল)</b></td><td class="n bad-val">0.717 ± 0.019</td><td class="n bad-val">0.726 ± 0.004</td><td class="n bad-val">0.728 ± 0.034</td><td>ডেটা ছাড়াই মডেল কোয়েরি করে মারাত্মক ফাঁস!</td></tr>
  <tr class="alert"><td><b>GRU + FedAvg: Jacobian Query (Aggregate মডেল)</b></td><td class="n bad-val">0.685 ± 0.012</td><td class="n bad-val">0.643 ± 0.060</td><td class="n bad-val">0.708 ± 0.010</td><td>কাঁচা ডেটার সমান বা তার চেয়ে বেশি ফাঁস।</td></tr>
  <tr><td>ST-GNN + FedPG (প্রাথমিক মান ধরে Jacobian Query)</td><td class="n good-val">0.512 ± 0.019</td><td class="n good-val">0.508 ± 0.008</td><td class="n good-val">0.533 ± 0.024</td><td>কার্যত চান্স-লেভেলের (0.50) কাছাকাছি!</td></tr>
  <tr><td>GRU + FedPG (প্রাথমিক মান ধরে Jacobian Agg.)</td><td class="n">0.598 ± 0.042</td><td class="n">0.525 ± 0.054</td><td class="n">0.559 ± 0.028</td><td>সম্পূর্ণ শূন্য নয়; কিছুটা অবশিষ্ট ফাঁস।</td></tr>
  <tr class="highlight"><td><b>GRU + FedPG (৫-রাউন্ড Joint Inversion + Est. Private Jacobian Agg.)</b></td><td class="n">0.600 ± 0.071</td><td class="n">0.514 ± 0.065</td><td class="n">0.618 ± 0.027</td><td>৫ রাউন্ডের সম্মিলিত আক্রমণও ব্যক্তিগত ওজন উদ্ধার করতে পারে না (recovery cos: <b>০.০৩–০.০৯</b>)!</td></tr>
  <tr><td><i>ORACLE (থ্রেট মডেলের বাইরে: প্রকৃত ব্যক্তিগত ওজন জানা থাকলে)</i></td><td class="n">0.688 ± 0.017</td><td class="n">0.616 ± 0.038</td><td class="n">0.687 ± 0.008</td><td>আসল ওজন পেলে প্রায় FedAvg-এর সমান ফাঁস হতো।</td></tr>
</table>
<p><b>সৎ উপসংহার:</b> এমনকি ৫ রাউন্ড জুড়ে ডামি ডেটা ও প্রাইভেট ওজন একসাথে অপটিমাইজ (Joint Inversion) করেও আক্রমণকারী FedPG-এর গোপন ওজন উদ্ধার করতে পারেনি (সত্যিকারের ব্যাচের স্যানিটি-চেকে গ্রেডিয়েন্ট কসাইন ০.৯৯৫ হলেও ইনপুট/আউটপুট ওজন পুনরুদ্ধার কসাইন মাত্র ০.০৩–০.০৯)। শুধুমাত্র BATADAL Aggregate-এ সামান্য বেড়েছে (০.৫৬০ → ০.৬২১, যা নাম-আক্রমণকারী ০.৬৮৬-এর নিচে)। অর্থাৎ <b>FedPG-এর সুরক্ষা বাস্তবসম্মত ও কার্যকর (Empirical Non-identifiability), তবে গাণিতিকভাবে অপরিহার্য গ্যারান্টি নয়।</b></p>

<!-- ==================== CHAPTER 6 ==================== -->
<h1 class="chapter">অধ্যায় ৬: ডিটেকশন ফলাফল ও গোপনীয়তার মূল্য (RQ2 — Detection vs Privacy)</h1>

<h2>৬.১ ৩টি ডেটাসেটে সকল মডেলের ডিটেকশন তুলনা ও Privacy Cost</h2>
<p>নিচের সারণীতে ডিফল্ট কনফিগারেশনে ৩টি ডেটাসেটে সবগুলো ডিটেক্টরের ৩টি সিডের গড় ফলাফল (<code>results/tables/hai_main.md</code>, <code>hai2305_main.md</code>, <code>batadal_main.md</code>) দেওয়া হলো:</p>

<table>
  <tr><th>মডেল ও প্রশিক্ষণ পদ্ধতি</th><th class="n">HAI 21.03 AUC-PR (ROC)</th><th class="n">HAI 23.05 AUC-PR (ROC)</th><th class="n">BATADAL AUC-PR (ROC)</th><th class="n">টপোলজি ফাঁস?</th></tr>
  <tr><td>Z-score / Persistence (মডেল-বিহীন)</td><td class="n">0.112 / 0.145 (0.58 / 0.73)</td><td class="n">0.136 / 0.145 (0.58 / 0.65)</td><td class="n">0.345 / 0.312 (0.60 / 0.58)</td><td class="n">নেই</td></tr>
  <tr><td>Isolation Forest (কেন্দ্রীয়, প্রাইভেসি নেই)</td><td class="n">0.108 (0.759)</td><td class="n">0.067 (0.622)</td><td class="n">0.205 (0.597)</td><td class="n">–</td></tr>
  <tr><td>USAD + FedAvg (২২M প্যারাম)</td><td class="n">0.127 (0.583)</td><td class="n">0.133 (0.561)</td><td class="n">0.353 (0.612)</td><td class="n">পরীক্ষিত নয়</td></tr>
  <tr><td><b>MLP + FedAvg (সব শেয়ার)</b></td><td class="n">0.414 (0.849)</td><td class="n good-val">0.354 (0.731)</td><td class="n">0.640 (0.864)</td><td class="n bad-val">ব্যাপক (0.67–0.72)</td></tr>
  <tr class="highlight"><td><b>GRU + FedAvg (সব শেয়ার — সেরা সার্বিক)</b></td><td class="n good-val">0.547 (0.877)</td><td class="n">0.318 (0.734)</td><td class="n good-val">0.704 (0.885)</td><td class="n bad-val">ব্যাপক (head: 0.75–0.76)</td></tr>
  <tr><td>GRU + FedPG (input & output private)</td><td class="n">0.375 (0.759) [tuned: 0.407]</td><td class="n">0.211 (0.640) [tuned: 0.222]</td><td class="n good-val">0.698 (0.883) [tuned: 0.700]</td><td class="n good-val">আপলোড হয় না</td></tr>
  <tr><td>GRU local-only (ফেডারেশন নেই)</td><td class="n">0.345 (0.746) [tuned: 0.348]</td><td class="n">0.207 (0.641) [tuned: 0.215]</td><td class="n">0.654 (0.868) [tuned: 0.649]</td><td class="n good-val">নেই</td></tr>
  <tr><td>GDN + FedAvg / GDN + FedPG</td><td class="n">0.427 / 0.255</td><td class="n">0.239 / 0.173</td><td class="n">0.521 / 0.524</td><td class="n">FedPG-তে নেই</td></tr>
  <tr class="highlight"><td><b>ST-GNN + FedAvg / ST-GNN + FedPG</b></td><td class="n">0.421 / 0.407 (0.848 / 0.847)</td><td class="n">0.214 / 0.222 (0.673 / 0.679)</td><td class="n">0.487 / 0.500 (0.755 / 0.763)</td><td class="n good-val">FedPG-তে নেই</td></tr>
  <tr class="highlight"><td><b>Hybrid + FedAvg / Hybrid + FedPG / local</b></td><td class="n">0.470 / 0.439 / 0.448</td><td class="n">0.227 / 0.228 / 0.255</td><td class="n">0.661 / 0.649 / 0.560</td><td class="n good-val">FedPG-তে নেই</td></tr>
</table>

<p><b>গুরুত্বপূর্ণ ব্যাখ্যা:</b> প্রাইভেসি বা গোপনীয়তার মূল্য (<b>Cost of Privacy = Shared FedAvg − Private FedPG</b>) প্রতিটি ডেটাসেট ও মডেলে একরকম নয়! HAI 21.03-এ validation-tuned <code>GRU</code> ব্যক্তিগত করলে AUC-PR <b>০.১৪০ কমে</b> (০.৫৪৭ → ০.৪০৭, <i>p</i>=০.০০৬) এবং HAI 23.05-এ <b>০.০৯৬ কমে</b> (০.৩১৮ → ০.২২২, <i>p</i>=০.০০২)—যা ফেডারেশন থেকে পাওয়া মোট লাভের প্রায় সবটাই খেয়ে ফেলে। কিন্তু বিস্ময়করভাবে <b>BATADAL-এ GRU ব্যক্তিগত করার খরচ শূন্য</b> (০.৭০৪ বনাম ০.৭০০, <i>p</i>=০.৫৯৮)—কারণ BATADAL-এ ফেডারেশনের লাভ আসে শেয়ার করা রিকারেন্ট কোর থেকে, সেন্সর-নির্দিষ্ট ওজন থেকে নয়! অন্যদিকে <code>ST-GNN</code> ও <code>Hybrid</code>-এ প্রাইভেসি রাখার খরচ সবসময়ই অতি সামান্য (০.০০২–০.০৩১), কারণ এরা এমনিতেও ফেডারেশন থেকে কম লাভ পায়।</p>

<h2>৬.২ কেন Validation Loss দেখে খরচ বোঝা যায় না + Confirmatory & Holm পরীক্ষা</h2>
<p>একটি বাস্তব কারখানার কাছে তো আর আক্রমণের লেবেল (attack labels) থাকে না! তারা শুধু স্বাভাবিক validation ডেটার ভুল (<b>Validation MSE</b>) দেখতে পারে। আমাদের পরীক্ষা প্রমাণ করেছে যে <b>Validation MSE দেখে FedPG-র ডিটেকশন-খরচ আন্দাজ করা সম্পূর্ণ অসম্ভব:</b></p>
<ul>
  <li><b>BATADAL (GRU):</b> FedPG ব্যবহারে validation MSE বাড়ে <b>+৬০.৫%</b> (০.১০৯৪ → ০.১৭৫৫), দেখে মনে হবে মডেল নষ্ট হয়ে গেছে—অথচ আসল টেস্ট AUC-PR কমে মাত্র <b>−০.০০৬</b> (প্রায় শূন্য)!</li>
  <li><b>HAI 23.05 (GRU):</b> FedPG ব্যবহারে validation MSE বাড়ে মাত্র <b>+২.৮%</b> (০.০৭৭৭ → ০.০৭৯৯), দেখে মনে হবে কোনো ক্ষতিই হয়নি—অথচ আসল টেস্ট AUC-PR ধসে পড়ে <b>−০.১০৭</b>!</li>
</ul>
<p>তাই কোনো সাইটে FedPG বসানোর আগে অবশ্যই ডিজিটাল টুইন বা টেস্টবেডের <b>লেবেলযুক্ত আক্রমণ ডেটায়</b> খরচ মেপে দেখতে হবে।</p>

<div class="box box-concept">
  <span class="box-title">পরিসংখ্যানিক কঠোরতা: Confirmatory Replication (Seeds 3–7), Event Bootstrap ও Holm Correction</span>
  <ul>
    <li><b>Confirmatory Replication (৫টি নতুন সিড ৩–৭, ১৫টি প্রি-স্পেসিফায়েড টেস্ট):</b> ১৫টির মধ্যে <b>১২টি</b> পরীক্ষা Holm সংশোধনের পরও তাৎপর্যপূর্ণ (<i>p</i>&lt;০.০৫) থেকেছে: HAI-এ GRU-র প্রাইভেসি খরচ (+০.১৫৮ ও +০.১১১) ও BATADAL-এ খরচ শূন্য (+০.০০৪, <i>p</i>=০.৬৬) শতভাগ পুনরুৎপাদিত হয়েছে।</li>
    <li><b>Event-Level Bootstrap (B = 2,000):</b> আক্রমণ ঘটনাগুলোকে পুনঃস্যাম্পলিং করলে HAI 21.03-এ GRU প্রাইভেসি খরচ [+০.০৯৯, +০.১৯০], HAI 23.05-এ [+০.০৩০, +০.১৪৩], কিন্তু HAI 23.05-এ Shared GRU বনাম Private ST-GNN পার্থক্যের 95% CI [−০.০০৯, +০.২১৩] শূন্যকে অন্তর্ভুক্ত করে।</li>
    <li><b>Holm Multiple-Comparison Correction:</b> পুরো পেপারের ৫৫টি পরীক্ষার ওপর একসাথে কড়া Holm সংশোধন চালালে সাধারণভাবে <i>p</i>&lt;০.০৫ পাওয়া ৩৬টি পরীক্ষার মধ্যে <b>৬টি টিকে থাকে</b>—যা আমরা আমাদের অডিট রিপোর্টে কোনো লুকোছাপা ছাড়া স্পষ্টভাবে প্রকাশ করেছি।</li>
  </ul>
</div>

<!-- ==================== CHAPTER 7 ==================== -->
<h1 class="chapter">অধ্যায় ৭: Calibration ব্যর্থতা, Residual সমাধান ও Root-Cause Localisation (RQ3)</h1>

<h2>৭.১ কেন Private/Local GRU ও GDN সাইটে ব্যর্থ হয়, আর ST-GNN/Hybrid স্থির থাকে?</h2>
<p>কোনো সাইটে শুধুমাত্র গড় AUC-PR দেখলে একটি বড় অপারেশনাল বিপদ লুকানো থাকে। যখন প্রতিটি সাইট নিজের validation ডেটা থেকে থ্রেশহোল্ড <code>τ</code> ঠিক করে, তখন আমরা দেখেছি কিছু নির্দিষ্ট সাইটে স্বাভাবিক (আক্রমণহীন) সময়েও প্রায় সারাক্ষণ অ্যালার্ম বাজতে থাকে (Point-wise <b>FPR &gt; ০.২০</b>)!</p>

<div class="fig-wrap">
  <img src="{fig8}" alt="Per-site FPR">
  <div class="fig-cap"><b>চিত্র ৭.১ (<code>fig8_site_fpr.png</code>):</b> প্রতিটি সাইটের (seed × client) validation threshold-এ point-wise FPR (লগ স্কেল; লাল দাগ = মিডিয়ান, ড্যাশ লাইন = ০.২০)। HAI 21.03 ও 23.05-এ <code>GRU FedPG</code> (৬/১৮ ও ৮/২৪ সাইট), <code>GRU local</code> (৯/১৮ ও ১১/২৪) ও <code>GDN FedPG</code> (৯/১৮ ও ১৯/২৪) প্রচুর সাইটে ব্যর্থ হয়—অথচ <code>ST-GNN FedPG</code> ও <code>Hybrid FedPG</code> <b>০/১৮ ও ০/২৪</b> সাইটে ব্যর্থ হয়!</div>
</div>

<p>আমাদের <b>Calibration Diagnosis</b> (<code>calibration_diagnosis.md</code>) প্রকাশ করেছে:</p>
<ul>
  <li>আগের ধারণা ছিল যে টেস্ট ডেটা ট্রেনিং রেঞ্জের বাইরে (Extrapolation) চলে যাওয়ায় এটি হয়; কিন্তু পরীক্ষায় তা ভুল প্রমাণিত হয়েছে (Spearman ρ = ০.৩৫৮, <i>p</i>=০.২০৮)।</li>
  <li>বরং দেখা গেছে ব্যর্থতাগুলো <b>নির্দিষ্ট কিছু ক্লায়েন্টে আটকে থাকে</b> (যেমন HAI 21.03-এ client ৩ ও ৪ সব ৮টি সিডেই ব্যর্থ হয়!) এবং সেখানে স্বাভাবিক সময়ের পুরো স্কোরই থ্রেশহোল্ডের ওপরে উঠে যায় (<b>Level-shift signature:</b> median score/threshold = <b>১.৩৪</b> private GRU-তে, <b>১.২৯</b> local GRU-তে)।</li>
  <li>খেয়াল করে দেখা গেল: <b>শুধুমাত্র যেসব Non-Residual মডেলের সাইট-ফিট করা Output Layer আছে</b> (GRU FedPG ১৪/৪২, GRU local ২০/৪২, GDN FedPG ২৮/৪২) তারাই ব্যর্থ হয়; আর <b>Residual মডেলগুলোর (ST-GNN, Hybrid) ৪২টির মধ্যে ০টি সাইট ব্যর্থ হয়!</b></li>
</ul>

<h2>৭.২ ১৩ ডিসেম্বরের ব্রেকথ্রু: Residual Forecasting পরীক্ষা ও Root-Cause Localisation</h2>
<p>এই হাইপোথিসিস যাচাই করতে আমরা ১৩ ডিসেম্বর ২০২৬-এ সরাসরি পরীক্ষা (<code>revision_residual.md</code>) চালাই—একই <code>GRU</code> মডেলে <b>Residual Forecasting</b> (<code>x̂<sub>t</sub> = x<sub>t-1</sub> + model_delta</code>) যোগ করে এবং <code>GRU-PG</code> থেকে Residual বাদ দিয়ে:</p>

<div class="fig-wrap">
  <img src="{fig_res}" alt="Residual Forecasting Effect">
  <div class="fig-cap"><b>চিত্র ৭.২:</b> ১৩ ডিসেম্বরের Residual Forecast পরীক্ষার ফলাফল। <b>(a)</b> Residual যুক্ত করায় Private/Local GRU-র ব্যর্থ সাইট ৩৩–৫০% থেকে সরাসরি <b>০%</b>-এ নেমে এসেছে (এবং GRU-PG থেকে Residual তুলে নেওয়ায় ব্যর্থতা ০% থেকে ৪৬–৫০%-এ উঠে গেছে)! <b>(b)</b> তবে এর মূল্য হিসেবে বেশিরভাগ ক্ষেত্রে AUC-PR কমেছে।</div>
</div>

<ul>
  <li><b>দিকনির্দেশক প্রমাণ (Bidirectional Confirmation):</b> Residual যোগ করায় HAI 21.03-এ <code>GRU FedPG</code> (৬/১৮ → <b>০/১৮</b>), <code>GRU local</code> (৯/১৮ → <b>০/১৮</b>) এবং HAI 23.05-এ (৮/২৪ → <b>০/২৪</b>, ১১/২৪ → <b>০/২৪</b>) সব ব্যর্থতা নির্মূল হয়েছে! আবার <code>GRU-PG</code> থেকে Residual সরালে নতুন করে ব্যর্থতা জন্মে (০ → ৯/১৮ ও ১১/২৪)!</li>
  <li><b>সৎ Trade-off:</b> Residual যোগ করলে মডেল খুব ধীর লেভেল-শিফট (অনেক আক্রমণও) সহজে মানিয়ে নেয় বলে AUC-PR বেশিরভাগ ক্ষেত্রে কমে যায় (যেমন HAI 21.03-এ <code>GRU FedAvg</code> ০.৫৪৭ → ০.৩১৩, <code>GRU FedPG</code> ০.৩৯২ → ০.২৪৮)। অর্থাৎ <b>স্থিতিশীল থ্রেশহোল্ড চাইলে Residual/Graph, আর সর্বোচ্চ AUC-PR চাইলে Non-Residual!</b></li>
</ul>

<h3>Process-স্তরের Root-Cause Localisation (HAI 21.03-এ ৫০টি আক্রমণ)</h3>
<p>কোন প্রক্রিয়া (P1 Boiler, P2 Turbine, P3 Water Treatment, P4 Power) আক্রান্ত তা খুঁজে বের করতে <b>ST-GNN</b> শীর্ষে রয়েছে: <code>ST-GNN + FedAvg</code> পায় <b>AC@1 = ০.৯৭৮</b> (AC@2 = ০.৯৮২), এবং প্রাইভেট গ্রাফসহ <code>ST-GNN + FedPG</code> পায় <b>AC@1 = ০.৯৭৩</b> (AC@2 = ০.৯৮৭)—যা Random (০.৩২০), সবসময় P1 বলা Majority Baseline (০.৬৮০), <code>GDN + FedPG</code> (০.৮২৯) এবং <code>GRU + FedPG</code> (০.৮৮৬, Wilcoxon <i>p</i>=০.০০৬)-এর চেয়ে উল্লেখযোগ্যভাবে ভালো!</p>

<!-- ==================== CHAPTER 8 ==================== -->
<h1 class="chapter">অধ্যায় ৮: Differential Privacy, Robustness, Compression ও Edge Efficiency</h1>

<h2>৮.১ Client-level Differential Privacy (DP) কি টপোলজি ফাঁসের সমাধান দেয়?</h2>
<p>কেউ প্রশ্ন করতে পারেন: "FedPG ব্যবহার না করে সাধারণ <code>GRU + FedAvg</code>-এ যদি Client-Level <b>Differential Privacy (DP)</b> (ক্লায়েন্ট আপডেট <i>C</i>-তে clip করে <i>z·C</i> Gaussian Noise যোগ করা, <code>δ=10⁻⁵</code>, RDP accountant) যোগ করি, তবে কেমন হয়?" নিচের গ্রাফ এবং টেবিলটি দেখায় যে <b>DP এখানে ভালো সমাধান নয়:</b></p>

<div class="fig-wrap">
  <img src="{fig_dp}" alt="Differential Privacy Tradeoff">
  <div class="fig-cap"><b>চিত্র ৮.১:</b> <code>GRU + FedAvg</code>-এ Client-level Differential Privacy (Noise Multiplier <code>z</code> ও Privacy Budget <code>ε</code>)-এর প্রভাব। মৃদু নয়েজে (<code>z=0.03, ε ≈ ৪৫,৯০০</code>) Cosine ফাঁস কমে ০.৫-এ এলেও Jacobian আক্রমণ তখনো <b>০.৫৭০–০.৭০৬</b> ফাঁস করে! আর শক্তিশালী প্রাইভেসি দিলে (<code>z=10, ε=৪.৬৯</code>) ডিটেকশন <b>০.০২৫ / ০.১৪৬ AUC-PR</b>-এ ধ্বংস হয়ে যায়।</div>
</div>

<ul>
  <li><b>অর্থপূর্ণ DP (<code>ε=৪.৬৯, z=১০.০</code>):</b> ডিটেকশন সম্পূর্ণ অকেজো হয়ে পড়ে—HAI 21.03-এ AUC-PR <b>০.৫৪৮ → ০.০২৫</b>, HAI 23.05-এ ০.৩১৯ → ০.০৫৫, BATADAL-এ ০.৭০৪ → ০.১৪৬ (local-only থেকেও বহু নিচে)।</li>
  <li><b>মৃদু DP (<code>z=০.০৩, ε ≈ ৪.৫৯×১০⁴</code>):</b> আনুষ্ঠানিক প্রাইভেসি গ্যারান্টি খুব দুর্বল হলেও ডিটেকশন প্রায় টিকে থাকে (০.৫২৯), কিন্তু তখনো <b>Jacobian Model-Query</b> আক্রমণকারীর কাছে ০.৫৭০ (HAI 21.03), ০.৫৮৩ (HAI 23.05) এবং ০.৭০৬ (BATADAL) তথ্য ফাঁস হতেই থাকে!</li>
  <li>উল্লেখ্য, মাত্র ৪–৮ ক্লায়েন্টের জন্য নয়েজ অনেক বেশি লাগে; aggregate নয়েজ <i>z/√K</i> হারে কমে বলে একই ইউটিলিটি সহ <i>z=১</i> পেতে প্রায় <b>~১০০ গুণ বেশি ক্লায়েন্ট</b> লাগবে।</li>
</ul>

<h2>৮.২ Byzantine Robustness, Uplink Compression, Data Scarcity ও Computational Cost</h2>

<div class="fig-wrap">
  <img src="{fig7}" alt="Sensitivity Analysis">
  <div class="fig-cap"><b>চিত্র ৮.২ (<code>fig7_sensitivity.png</code>):</b> HAI 21.03-এ <code>ST-GNN + FedPG</code>-এর সংবেদনশীলতা বিশ্লেষণ: <b>(a)</b> Component Ablation (Smoothing, Robust Norm, Graph বা Residual সরালেই AUC-PR কমে ০.২৭৫–০.৩৬১-এ নেমে আসে); <b>(b)</b> Uplink সংকোচন (<code>int8</code>-এ ৪ গুণ ও <code>top-10%</code>-এ ৫ গুণ কম ডেটায় কোনো ক্ষতি নেই; <code>top-1%</code>-এ Error Feedback ছাড়া ধস নামে ০.২৪৯-এ); <b>(c)</b> মাত্র ১ বা ৪ ঘণ্টার ডেটা থাকলে GRU ফেডারেশন থেকে লাভ পায় (০.৩৭০→০.৪৯৪), কিন্তু ST-GNN local-ই ভালো থাকে।</div>
</div>

<table>
  <tr><th>পরীক্ষা ও সেটিং (HAI 21.03, ৩ সিড; সংকোচনে ২ সিড)</th><th>মূল ফলাফল (AUC-PR / মেট্রিক)</th><th>তাৎপর্য ও ব্যবহারিক নির্দেশনা</th></tr>
  <tr><td><b>Byzantine Robustness (১ বা ২ জন শত্রু ক্লায়েন্ট / ৬ জন)</b></td><td>Sign-flip আক্রমণে <code>FedAvg</code> ধসে পড়ে (০.৪০১ → <b>০.২৬৬ / ০.২৪৪</b>); <code>Median</code>, <code>Trimmed Mean</code>, <code>Multi-Krum</code> পুরো মান ধরে রাখে (<b>০.৩৯৬–০.৪০৪</b>)।</td><td>আক্রমণ না থাকলেও রবাস্ট এগ্রিগেটরের খরচ নগণ্য। <i>সততা:</i> ALIE আক্রমণ এখানে ডিটেকশন কমায়নি (উল্টো ০.৪৪–০.৪৬ হয়েছে), তাই ALIE-র বিরুদ্ধে দাবি করা হয়নি।</td></tr>
  <tr><td><b>Uplink Compression (২০ রাউন্ড, ৬ ক্লায়েন্ট)</b></td><td><code>FP32</code>: ১৯.৭৬ MB (০.৪০৭) | <code>int8</code>: <b>৪.৯৬ MB (০.৪১৮)</b> | <code>Top-10%</code>: <b>৩.৯৫ MB (০.৪০৬)</b> | <code>Top-1% + EF</code>: ০.৪০ MB (০.৩৮৮) | <code>Top-1% (No EF)</code>: ০.২৪৯।</td><td><code>int8</code> বা <code>Top-10%</code> দিয়ে ৪–৫ গুণ কম ব্যান্ডউইথে শূন্য ক্ষতিতে চালানো যায়; ৫০× সংকোচনে Error Feedback (EF) অপরিহার্য।</td></tr>
  <tr><td><b>Computational Efficiency (RTX 3060, Batch 512)</b></td><td><code>ST-GNN</code>: মাত্র <b>৪৬,৮১৭ প্যারাম</b>, <b>০.১৬৫ MB/রাউন্ড</b> (FedPG), ৪৬৬ MB VRAM, GPU Latency <b>১.৫১ ms</b>, CPU Latency <b>১.০৭ ms</b>।</td><td><code>GRU</code>-এর চেয়ে ~৩.৫× ও <code>USAD</code>-এর চেয়ে ~৫০০× কম ডেটা! HAI প্রতি ১ সেকেন্ডে ডেটা আসে, তাই সাধারণ CPU-তেও রিয়েল-টাইম চলে।</td></tr>
</table>

<div class="fig-wrap">
  <img src="{fig_tl}" alt="Score Timeline">
  <div class="fig-cap"><b>চিত্র ৮.৩ (<code>score_timeline_test2.png</code>):</b> HAI 21.03-এর <code>test2</code> ফাইলে ১,২০,০০০ সেকেন্ড জুড়ে অ্যানোমালি স্কোর (নীল রেখা), validation থেকে স্থির থ্রেশহোল্ড <code>τ</code> (লাল রেখা) এবং প্রকৃত আক্রমণ সময়কাল (হলুদ দাগ)। আক্রমণের সময় স্কোর স্পষ্টভাবে থ্রেশহোল্ডের অনেক ওপরে উঠে যায় এবং স্বাভাবিক সময়ে প্রায় সবসময় নিচে থাকে।</div>
</div>

<!-- ==================== CHAPTER 9 ==================== -->
<h1 class="chapter">অধ্যায় ৯: পূর্ববর্তী কাজের সাথে তুলনা, আমাদের নতুনত্ব এবং যা দাবি করছি না</h1>

<h2>৯.১ পূর্ববর্তী গবেষণাপত্রের সাথে তুলনামূলক বিশ্লেষণ</h2>
<table>
  <tr><th style="width:20%;">পূর্ববর্তী কাজ</th><th style="width:32%;">তারা কী করেছে ও সীমাবদ্ধতা</th><th style="width:48%;">আমাদের কাজ কীভাবে আলাদা ও এগিয়ে?</th></tr>
  <tr><td><b>DeepFed</b> (Li et al., TII 2021) & <b>FL-STAM</b> (Wang et al., 2025/26)</td><td>CNN–GRU বা Graph Attention+Transformer দিয়ে FL চালায়; Paillier এনক্রিপশন ব্যবহার করে বা সব ওজন শেয়ার করে। <i>সীমাবদ্ধতা:</i> এনক্রিপশন শুধু ট্রানজিটে রক্ষা করে, গ্লোবাল মডেলে এনকোড হওয়া টপোলজি মাপেনি।</td><td>আমরা প্রমাণ করেছি যে সমস্ত ওজন শেয়ার করা মডেল (এবং Secure Aggregation) কারখানার টপোলজি ফাঁস করে। <code>FedPG</code> দিয়ে তা কাঠামোগতভাবে বন্ধ করে ৩টি ডেটাসেটে মূল্য মেপেছি।</td></tr>
  <tr><td><b>GDN</b> (Deng & Hooi, AAAI 2021)</td><td>কেন্দ্রীয়ভাবে top-k sensor graph ও Median/IQR স্কোরিং করে। <i>সীমাবদ্ধতা:</i> অফিসিয়াল কোডে test-set statistics দিয়ে নরম্যালাইজ করে এবং <code>-report best</code>-এ টেস্ট-লেবেল দেখে থ্রেশহোল্ড বেছে নেয়!</td><td>আমরা শতভাগ zero-leakage validation-only থ্রেশহোল্ড ব্যবহার করেছি। ন্যায্য FL প্রোটোকলে <code>GDN + FedPG</code> ১৮টির ৯টি ও ২৪টির ১৯টি সাইটে calibration-ব্যর্থ হয়; আমাদের <code>ST-GNN</code> ০টি সাইটে ব্যর্থ হয় এবং Localisation ভালো (০.৯৭৩ বনাম ০.৮২৯)।</td></tr>
  <tr><td><b>USAD</b> (Audibert et al., KDD 2020)</td><td>কেন্দ্রীয় Adversarial Autoencoder (২.২ কোটি প্যারামিটার)।</td><td>FL-এ <code>USAD</code> ভেঙে পড়ে (০.১২৭ AUC-PR) এবং ~১০.১ GB আপলোড চায়; সেখানে <code>ST-GNN FedPG</code> মাত্র ১৯.৮ MB-এ ০.৪০৭ AUC-PR ও ০.৯৭৩ AC@1 দেয়।</td></tr>
  <tr><td><b>Tursucular et al.</b> (arXiv 2026)</td><td>HAI 23.05-এ <b>Vertical FL</b> (ক্লায়েন্ট = প্রসেস P1–P3), সার্ভারে GAT বসিয়েছে; known graph skeleton ধরে নিয়েছে।</td><td>আমরা <b>Horizontal FL</b> (ভিন্ন সাইট), কোনো পূর্ব-নকশা ছাড়াই সাইটের ভেতরে গ্রাফ শিখে তা সাইটেই গোপন রাখি (সার্ভার গ্রাফ পায় না)।</td></tr>
  <tr><td><b>AutoFed</b> (Zhao et al., arXiv 2025)</td><td>ট্রাফিক প্রেডিকশনে node-dependent প্যারামিটার লোকাল রাখে (শেপ ভিন্ন হওয়ার কারণে)।</td><td>মেকানিজম একই হলেও আমরা ICS অ্যানোমালি ডিটেকশনে এর প্রথম <b>গোপনীয়তা-ফাঁস পরিমাপ</b>, সাইট-ক্যালিব্রেশন বিশ্লেষণ ও Localisation করেছি।</td></tr>
  <tr><td><b>Galal</b> (arXiv 2026)</td><td>Edge-IIoTset-এ "0" বনাম "0.0" serialisation ত্রুটি বের করেন (৪ কলাম)।</td><td>আমরা স্বাধীনভাবে তা নিশ্চিত করে <code>mqtt.msg</code> যোগ করেছি এবং Unsupervised & Federated AE-তে এর বিশাল প্রভাব (০.৯৯৮ → ০.৭২৮) প্রমাণ করেছি।</td></tr>
</table>

<h2>৯.২ আমাদের ৬টি মূল নতুনত্ব (Novelty) এবং যা সততার সাথে দাবি করছি না</h2>
<div class="two-col">
  <div class="box box-good" style="margin:0;">
    <span class="box-title">আমাদের ৬টি মূল বৈজ্ঞানিক অবদান (What We Claim):</span>
    <ol style="margin-bottom:0; font-size:9.3pt;">
      <li><b>প্রথম পরিমাণগত টপোলজি-ফাঁস পরিমাপ:</b> Horizontal FL ICS-এ নথিভুক্ত কন্ট্রোল-লুপ ও নাম-কন্ট্রোলড বেসলাইন দিয়ে ৩টি ডেটাসেটে প্রমাণ—সেরা ডিটেক্টর কাঁচা ডেটার কাছাকাছি বা output layer-এ ০.৭৫–০.৭৬ ফাঁস করে, যা Secure Aggregation-এও থামে না ও নামের বাইরেও তথ্য প্রকাশ করে (০.৬১৩–০.৭৭৯)।</li>
      <li><b>Detection বনাম Privacy Trade-off:</b> সেরা ডিটেক্টরই সবচেয়ে বেশি ফাঁস করে; আর <code>FedPG</code>-র ক্ষতি ডেটাসেট-নির্ভর (HAI-এ ~০.১০–০.১৪, BATADAL-এ ০.০০৪)।</li>
      <li><b>Validation Loss-এর ব্যর্থতা প্রমাণ:</b> আক্রমণ-লেবেল ছাড়া শুধু validation MSE দেখে গোপনীয়তার ক্ষতি আন্দাজ করা যায় না (BATADAL-এ +৬০.৫% MSE → ০ ক্ষতি; ২৩.০৫-এ +২.৮% MSE → ০.১০৭ ক্ষতি)।</li>
      <li><b>Calibration ব্যর্থতা ও Residual কারণ প্রমাণ:</b> Non-residual private GRU/GDN-এর ৩৩–৭৯% সাইট-ব্যর্থতা level-shift-এর কারণে হয়, যা Residual Forecasting যোগে ১০০% দূর হয় (এবং গ্রাফ মডেল প্রাকৃতিকভাবেই ০/৪২ ব্যর্থ হয়)।</li>
      <li><b>শক্তিশালী আক্রমণ ও DP বিশ্লেষণ:</b> Multi-round joint inversion (recovery cos ০.০৩–০.০৯) FedPG ভাঙতে পারে না; আবার DP কেবল Jacobian ফাঁস রেখেই ডিটেকশন ধ্বংস করে।</li>
      <li><b>কঠোর Dataset Audit:</b> Edge-IIoTset serialisation ত্রুটি, ToN-IoT বর্জন ও ৩টি ডেটাসেটে zero-leakage পুনরুৎপাদনযোগ্যতা।</li>
    </ol>
  </div>
  <div class="box box-bad" style="margin:0;">
    <span class="box-title">সততার সাথে আমরা যা দাবি করছি না (Honest Refinements):</span>
    <ul style="margin-bottom:0; font-size:9.3pt;">
      <li><b>"ST-GNN + FedPG সেরা ডিটেক্টর":</b> না! <code>GRU/MLP + FedAvg</code>-ই সেরা ডিটেক্টর (আমাদের মডেলটি গোপনীয়তা ও সাইট-স্থায়িত্বের trade-off-এর জন্য)।</li>
      <li><b>"গোপন রাখলে গ্রাফ মডেল GRU-কে হারায়":</b> আগের এই দাবি সমান টিউনিং ও BATADAL-এ টেকেনি। HAI-এ দুটি সমান, BATADAL-এ Private GRU স্পষ্ট সেরা (০.৭০০ বনাম ০.৪৯৭)।</li>
      <li><b>"গ্রাফ মডেল ৩–৪× কম false alarm দেয়":</b> পুরনো episode-ভিত্তিক এই দাবি প্রত্যাহার করা হয়েছে; সঠিক মাপ হলো point-wise site FPR।</li>
      <li><b>"Validation-এ খরচ সস্তায় মাপা যায়":</b> ভুল প্রমাণিত ও প্রত্যাহার করা হয়েছে।</li>
      <li><b>"FedPG গাণিতিকভাবে অজেয়":</b> না, এর সুরক্ষা <i>empirical</i> (non-identifiability), আনুষ্ঠানিক প্রাইভেসি বাউন্ড নয়।</li>
      <li><b>"ALIE-র বিরুদ্ধে সুরক্ষা":</b> ALIE এখানে অদ্ভুতভাবে AUC-PR বাড়িয়েছে, তাই এর বিরুদ্ধে robustness দাবি করা হয়নি।</li>
    </ul>
  </div>
</div>

<!-- ==================== CHAPTER 10 & 11 ==================== -->
<h1 class="chapter">অধ্যায় ১০: বর্তমান দুর্বলতা ও সীমাবদ্ধতা (Current Laggings & Limitations)</h1>
<p>১৩ ডিসেম্বর ২০২৬-এর সর্বশেষ অডিট (<code>paper_journal/audit_and_missing_evidence.md</code>) অনুযায়ী আমাদের গবেষণায় এখনো যে সীমাবদ্ধতা ও অসম্পূর্ণ অংশগুলো রয়ে গেছে, টিমের সবার সুবিধার্থে তার সম্পূর্ণ তালিকা নিচে দেওয়া হলো:</p>

<ol>
  <li><b>বাস্তব ভিন্ন প্রতিষ্ঠান (Separate Organisations) ও পর্যাপ্ত প্ল্যান্টের অভাব:</b> আমাদের ক্লায়েন্টগুলো আসলে একই কারখানার ভিন্ন পরিচালন সময়কাল (Operating Periods), আলাদা স্বাধীন কোম্পানি নয়। তাছাড়া HAI 21.03 ও 23.05 একই টেস্টবেডের দুটি ভার্সন, আর BATADAL একটি সিমুলেশন (ঘণ্টাভিত্তিক, মাত্র ১৪টি আক্রমণ)। বাস্তব পানি শোধনাগার <b>SWaT / WADI</b> আমরা অ্যাক্সেস পাইনি।</li>
  <li><b>ST-GNN, GDN ও Hybrid-এ Stronger Joint FedPG Attack চালানো হয়নি:</b> ৫-রাউন্ড Joint Gradient Inversion কেবল <code>GRU + FedPG</code>-এর ওপর চালানো হয়েছে; ST-GNN, GDN বা Hybrid FedPG-এর ওপর কিংবা auxiliary data / learned prior-সহ আক্রমণকারীর পরীক্ষা এখনো বাকি (ST-GNN-এ চালানো ব্যয়বহুল, ~১৫–২২ GPU ঘণ্টা)।</li>
  <li><b>অনেক ক্লায়েন্ট ও Subsampling-সহ Differential Privacy পরীক্ষা বাকি:</b> বর্তমান DP পরীক্ষা মাত্র ৪–৮টি ক্লায়েন্টে চালানো, যেখানে বড় ফেডারেশনে (যেমন ১০০+ ক্লায়েন্ট ও client subsampling) এবং <i>C</i> (clipping bound)-এর প্রাইভেসি বাজেট হিসাব করে পরীক্ষা করা হয়নি। এছাড়া USAD-এর ফাঁস মাপা হয়নি।</li>
  <li><b>অন্য দুটি ডেটাসেটে কিছু পরীক্ষার অভাব:</b> Process-level Localisation (শুধু HAI 21.03-এ আছে; 23.05 ও BATADAL-এ লেবেল নেই), Byzantine Robustness, Compression ও Data-Scarcity পরীক্ষা কেবল HAI 21.03-এ করা হয়েছে।</li>
  <li><b>Model Selection ও Convergence সীমাবদ্ধতা:</b> বেশিরভাগ রান ২০ রাউন্ডে থামানো হয়েছে (সব মডেল পুরোপুরি converge করেনি); validation MSE ডিটেকশন-গুণমানের নিখুঁত প্রতিনিধি নয়; এবং calibration ব্যর্থতার <code>FPR &gt; ০.২০</code> সীমাটি ফলাফল দেখার পর (post-hoc) বেছে নেওয়া (০.১ বা ০.৫ পরীক্ষা করা হয়নি)।</li>
  <li><b>পরিসংখ্যানিক সীমা ও Seed সংখ্যা:</b> মূল পরীক্ষাগুলো ৩টি সিডের ওপর নির্ভরশীল (compression-এ ২টি সিড)। BATADAL-এর গ্রাফ মডেল CPU-তে bit-reproducible নয় (AUC-PR-এ ০.০১১ পর্যন্ত পার্থক্য)।</li>
  <li><b>ম্যানুস্ক্রিপ্ট ও কোড রিলিজ পেন্ডিং:</b> পেপারে author block, data-availability ও পাবলিক কোড রিপোজিটরি লিংক এখনো বাকি আছে (বর্তমানে "on reasonable request" রাখা হয়েছে)।</li>
</ol>

<h1 class="chapter">অধ্যায় ১১: আমাদের পরবর্তী করণীয় ও উন্নতির রোডম্যাপ (What We Need to Improve Next)</h1>
<p>আমাদের গবেষণাকে নিখুঁত করে শীর্ষ আন্তর্জাতিক জার্নালে (যেমন IEEE TIFS / TDSC / IoT-J) প্রকাশের উপযোগী করতে নিচের ৬টি কাজ অগ্রাধিকার ভিত্তিতে সম্পন্ন করতে হবে:</p>
<table>
  <tr><th style="width:10%;">অগ্রাধিকার</th><th style="width:32%;">কোন কাজটি করতে হবে</th><th style="width:58%;">কেন জরুরি ও কীভাবে করব?</th></tr>
  <tr class="highlight"><td><b>ধাপ ১</b></td><td><b>SWaT / WADI বা আরেকটি বাস্তব প্ল্যান্ট যুক্ত করা</b></td><td>বর্তমানে HAI ও সিমুলেটেড BATADAL আছে। তৃতীয় একটি ভিন্ন বাস্তব ICS টেস্টবেড (SWaT/WADI আবেদন করে) বা একাধিক স্বাধীন কারখানার ডেটা আনলে বহিঃপ্রয়োগযোগ্যতা (Generalisability) অনেক বাড়বে।</td></tr>
  <tr><td><b>ধাপ ২</b></td><td><b>Auxiliary Data ও ST-GNN/Hybrid-এ Joint Attack পরীক্ষা</b></td><td>আক্রমণকারীর হাতে যদি কারখানার সাধারণ কিছু প্রাক-জ্ঞান (auxiliary data / learned prior) থাকে, তবে FedPG কতটা নিরাপদ? এটি ST-GNN ও Hybrid FedPG-তে যাচাই করতে হবে।</td></tr>
  <tr><td><b>ধাপ ৩</b></td><td><b>Residual + Non-Residual Hybrid Calibration সমাধান</b></td><td>আমরা প্রমাণ করেছি Residual যোগ করলে থ্রেশহোল্ড ব্যর্থতা ০% হয়, কিন্তু AUC-PR কমে। এমন একটি ডুয়াল-হেড বা Adaptive Calibration (যেমন অনলাইন moving quantile / drift adaptation) তৈরি করা দরকার যা থ্রেশহোল্ড স্থির রেখেও উচ্চ AUC-PR ধরে রাখবে।</td></tr>
  <tr><td><b>ধাপ ৪</b></td><td><b>Large-K Differential Privacy ও লেবেল-ছাড়া Cost Estimator</b></td><td>১০০+ ক্লায়েন্ট ও সাব-স্যাম্পলিংয়ে DP পরীক্ষা এবং আক্রমণ-লেবেল ছাড়াই শুধু validation ডিস্ট্রিবিউশন দেখে FedPG-র খরচ আন্দাজের নতুন তাত্ত্বিক মেট্রিক বের করা।</td></tr>
  <tr><td><b>ধাপ ৫</b></td><td><b>HAI 23.05 ও BATADAL-এ Robustness/Compression সম্প্রসারণ</b></td><td>Byzantine Robustness (Krum/Trimmed Mean), int8/Top-k Compression ও Calibration cut-off (FPR &gt; 0.1 ও 0.5) বাকি দুটি ডেটাসেটেও চালিয়ে পূর্ণাঙ্গ করা।</td></tr>
  <tr><td><b>ধাপ ৬</b></td><td><b>Journal Manuscript চূড়ান্ত রিভিউ ও কোড প্রকাশ</b></td><td><code>paper_journal/manuscript.docx</code>-এ লেখক পরিচিতি যুক্ত করা, Word/WPS-এ ১৩টি সমীকরণের রেন্ডারিং চেক করা এবং রিভিউয়ারদের জন্য পরিষ্কার GitHub কোড রিলিজ তৈরি করা।</td></tr>
</table>

<!-- ==================== CHAPTER 12 ==================== -->
<h1 class="chapter">অধ্যায় ১২: প্রজেক্ট কোডবেস ম্যাপ (Team Quick-Start Guide)</h1>
<p>দলের যেকোনো নতুন সদস্য যাতে সহজেই বুঝতে পারেন কোন ফোল্ডারে কী আছে এবং কোথা থেকে ফলাফল আসছে, তার সম্পূর্ণ মানচিত্র নিচে দেওয়া হলো:</p>

<table>
  <tr><th style="width:26%;">ফোল্ডার / ফাইল</th><th style="width:74%;">কাজ ও ভেতরের বিষয়বস্তু</th></tr>
  <tr><td><code>src/</code></td><td><b>মূল প্রোডাকশন কোড:</b> <code>config.py</code> (RTX 3060 GPU / BF16 সেটিংস), <code>data/</code> (HAI 21.03, 23.05, BATADAL ও Edge-IIoTset লোডার ও federated pooled normalisation), <code>models/</code> (<code>ts_models.py</code>: ZScore, Persistence, MLP, GRU, GRU-PG, USAD, GDN, ST-GNN, Hybrid), <code>fl/</code> (<code>trainer.py</code>, <code>aggregation.py</code>: FedAvg/Median/Trimmed-Mean/Multi-Krum, <code>compression.py</code>, <code>attacks.py</code>), <code>eval/</code> (স্কোরিং, মেট্রিক্স ও <code>AC@k</code>)।</td></tr>
  <tr><td><code>experiments/</code></td><td><b>সমস্ত পরীক্ষা চালানোর স্ক্রিপ্ট:</b> <code>run_hai.py</code> (main, ablation, comm, robust, scarce), <code>run_leakage.py</code>, <code>attack_topology.py</code>, <code>attack_inversion.py</code>, <code>attack_fedpg_multiround.py</code>, <code>run_dp.py</code>, <code>run_revision_gpu.py</code>, <code>calibration_diagnosis.py</code>, <code>run_confirmatory.py</code>, <code>bootstrap_events.py</code>, <code>multiple_comparisons.py</code>, <code>audit_toniot.py</code>, <code>run_edge.py</code>, <code>analyze.py</code>।</td></tr>
  <tr><td><code>results/tables/</code> ও <code>results/figures/</code></td><td><b>চূড়ান্ত প্রমাণ ভাণ্ডার:</b> ৫৫টির বেশি স্বয়ংক্রিয়ভাবে তৈরি Markdown/CSV ফলাফল-টেবিল এবং সকল গ্রাফ। কোনো সংখ্যা হাতে লেখা হয়নি।</td></tr>
  <tr><td><code>tests/</code></td><td><b>৪১টি ইউনিট টেস্ট:</b> <code>pytest</code>-এ চালিয়ে Aggregation সঠিকতা, FedPG প্যারামিটার কখনো আপলোড না হওয়া, SHA-256 ও লেবেল-মিল যাচাই করা যায়।</td></tr>
  <tr><td><code>paper_journal/</code></td><td><b>জার্নাল ম্যানুস্ক্রিপ্ট প্যাকেজ:</b> <code>manuscript.docx/pdf</code>, <code>supplementary.docx/pdf</code>, <code>audit_and_missing_evidence.md</code>, <code>data.json</code> ও <code>build/check_manuscript.py</code> (স্বয়ংক্রিয় সংখ্যা যাচাইকারী)।</td></tr>
  <tr><td><code>main.ipynb</code> ও <code>legacy/</code></td><td><code>main.ipynb</code> হলো ফলাফল প্রদর্শনকারী নোটবুক (<code>experiments/build_notebook.py</code> দিয়ে তৈরি)। <code>legacy/</code> ফোল্ডারে আগের ভুল কোড ও পুরনো রিপোর্ট ইতিহাসের জন্য রাখা হয়েছে (সংশোধিত গবেষণায় ব্যবহার্য নয়)।</td></tr>
</table>

<div class="box box-good">
  <span class="box-title">সারসংক্ষেপ বার্তা (দলের সবার জন্য):</span>
  আমাদের গবেষণাটি এখন অত্যন্ত পরিপক্ব এবং বৈজ্ঞানিকভাবে সৎ। আমরা দেখিয়েছি: <b>(১)</b> সেরা ফেডারেটেড ডিটেক্টরগুলো কারখানার কন্ট্রোল টপোলজি কাঁচা ডেটার কাছাকাছি বা output layer-এ ০.৭৫+ ফাঁস করে, <b>(২)</b> Secure Aggregation তা আটকাতে পারে না ও DP ইউটিলিটি নষ্ট করে, <b>(৩)</b> Sensor-indexed ওজন সাইটে রাখলে (FedPG) ৫-রাউন্ড জয়েন্ট আক্রমণেও ওজন ফাঁস হয় না, কিন্তু এর মূল্য ডেটাসেটভেদে শূন্য থেকে ০.১৪ AUC-PR হতে পারে (যা validation loss জানাতে পারে না), এবং <b>(৪)</b> Non-residual প্রাইভেট মডেলগুলো সাইট-ক্যালিব্রেশনে ব্যর্থ হয়, যা Residual Forecasting ও ST-GNN/Hybrid প্রাকৃতিকভাবেই সমাধান করে।
</div>

</body>
</html>
"""
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"HTML written to: {HTML_PATH} ({len(html):,} chars)")
    return HTML_PATH


def render_pdf(html_path: str):
    if not os.path.exists(CHROME_PATH):
        raise FileNotFoundError(f"Chrome not found at {CHROME_PATH}")

    file_url = "file:///" + html_path.replace("\\", "/").replace(" ", "%20")
    for out_pdf in [PDF_OUT_ROOT, PDF_OUT_DOCS]:
        cmd = [
            CHROME_PATH,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--allow-file-access-from-files",
            f"--print-to-pdf={out_pdf}",
            "--no-pdf-header-footer",
            file_url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0:
            print("STDERR:", res.stderr)
            raise RuntimeError(f"Chrome failed with code {res.returncode}")
        print(f"PDF generated: {out_pdf} ({os.path.getsize(out_pdf):,} bytes)")


if __name__ == "__main__":
    html_p = build_html()
    render_pdf(html_p)
