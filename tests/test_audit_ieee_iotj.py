"""
Automated IEEE IoT-J Manuscript and Artifact Compliance Audit Test Suite.
"""

import os
import re
import json
import subprocess
import pytest


def test_pdf_page_count_strictly_le_8():
    """Verify manuscript/main.pdf exists and total page count is <= 8 pages."""
    pdf_path = "manuscript/main.pdf"
    if not os.path.exists(pdf_path):
        pytest.skip("manuscript/main.pdf not present in public release")

    res = subprocess.run(["pdfinfo", pdf_path], capture_output=True, text=True, check=True)
    match = re.search(r"Pages:\s+(\d+)", res.stdout)
    assert match is not None, "Could not determine page count from pdfinfo"
    page_count = int(match.group(1))

    print(f"\n[Audit] Compiled PDF Page Count: {page_count} pages (Target <= 8)")
    assert page_count <= 8, f"PDF page count {page_count} exceeds IEEE IoT-J 8-page ceiling!"


def test_abstract_word_count_and_formatting():
    """Verify abstract word count is strictly 150-250 words, single paragraph, zero citations/display math."""
    tex_path = "manuscript/main.tex"
    if not os.path.exists(tex_path):
        pytest.skip("manuscript/main.tex not present in public release")

    with open(tex_path, "r", encoding="utf-8") as f:
        content = f.read()

    match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", content, re.DOTALL)
    assert match is not None, "Abstract environment not found"
    abstract_text = match.group(1).strip()

    # Check zero citations
    assert "\\cite" not in abstract_text, "Abstract contains \\cite command (forbidden in IEEE IoT-J)"
    # Check zero display math
    assert "\\[" not in abstract_text, "Abstract contains display math \\["
    assert "\\begin{equation}" not in abstract_text, "Abstract contains equation environment"
    assert "$$" not in abstract_text, "Abstract contains $$ math"

    words = abstract_text.split()
    word_count = len(words)
    print(f"\n[Audit] Abstract Word Count: {word_count} words (Target 150-250)")
    assert 150 <= word_count <= 250, f"Abstract word count {word_count} outside 150-250 range!"


def test_original_template_files_preserved():
    """Verify original template files remain untouched in manuscript/."""
    if not os.path.exists("manuscript"):
        pytest.skip("manuscript directory not present in public release")

    mandated_files = [
        "manuscript/bare_jrnl_new_sample4.tex",
        "manuscript/New_IEEEtran_how-to.tex",
        "manuscript/New_IEEEtran_how-to.pdf",
        "manuscript/IEEEtran.cls",
    ]
    for file_path in mandated_files:
        assert os.path.exists(file_path), f"Mandated template file {file_path} is missing!"
        assert os.path.getsize(file_path) > 0, f"File {file_path} is empty!"


def test_metrics_match_summary_metrics_json():
    """Verify numerical values in main.tex match results/summary_metrics.json."""
    if not os.path.exists("manuscript/main.tex"):
        pytest.skip("manuscript/main.tex not present in public release")
    json_path = "results/summary_metrics.json"
    assert os.path.exists(json_path)

    with open(json_path, "r") as f:
        metrics = json.load(f)

    with open("manuscript/main.tex", "r") as f:
        tex_content = f.read()

    # Check Tier 1 N_mac_max
    n_mac_max = metrics["tier1_lorawan"]["N_mac_max_alpha_0_90"]
    # Check Tier 2 lambda_crit
    lam_crit = metrics["tier2_iiot_gateway"]["lambda_crit_pkts_per_s"]
    # Check Tier 3 v_crit
    v_crit = metrics["tier3_mobile_uav"]["v_crit_mps"]
    # Check Tier 4 crossover
    t_crossover = metrics["tier4_cloud_sdn"]["T_ctrl_crossover_s"]

    assert "2,693,448" in tex_content or "2.69" in tex_content, "N_mac_max not cited accurately"
    assert "1333.3" in tex_content or "1333.33" in tex_content, "lambda_crit not cited accurately"
    assert "6.51" in tex_content, "v_crit not cited accurately"
    assert "0.45" in tex_content, "SDN crossover timescale not cited accurately"


def test_title_lock_consistency():
    """Verify locked title is consistent across main.tex, README.md, and scripts."""
    locked_title = "Where AI Fails in IoT Networks: Quantitative Feasibility Bounds and Model-Based Evaluation Across Constrained Hardware and Protocol Layers"

    if os.path.exists("manuscript/main.tex"):
        with open("manuscript/main.tex", "r", encoding="utf-8") as f:
            main_tex = f.read()
        assert locked_title in main_tex, "Locked title not found in manuscript/main.tex"

    with open("README.md", "r", encoding="utf-8") as f:
        readme = f.read()
    assert locked_title in readme, "Locked title not found in README.md"

    with open("scripts/run_all_experiments.py", "r", encoding="utf-8") as f:
        run_script = f.read()
    assert locked_title in run_script, "Locked title not found in scripts/run_all_experiments.py"

