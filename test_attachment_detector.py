# -*- coding: utf-8 -*-
"""
test_attachment_detector.py
"""

import pytest
import attachment_detector

def test_safe_pdf():
    res = attachment_detector.analyze_attachment("invoice.pdf")
    assert res["filename"] == "invoice.pdf"
    assert res["extension"] == ".pdf"
    assert res["category"] == "Document"
    assert res["risk_score"] == 0
    assert res["risk_level"] == "Safe"
    assert res["recommendation"] == "Safe to open."
    assert len(res["reasons"]) == 0

def test_safe_docx():
    res = attachment_detector.analyze_attachment("resume.docx")
    assert res["extension"] == ".docx"
    assert res["category"] == "Document"
    assert res["risk_score"] == 0
    assert res["risk_level"] == "Safe"

def test_safe_xlsx():
    res = attachment_detector.analyze_attachment("budget.xlsx")
    assert res["extension"] == ".xlsx"
    assert res["risk_score"] == 0

def test_safe_pptx():
    res = attachment_detector.analyze_attachment("presentation.pptx")
    assert res["extension"] == ".pptx"
    assert res["risk_score"] == 0

def test_executable_exe():
    res = attachment_detector.analyze_attachment("installer.exe")
    assert res["extension"] == ".exe"
    assert res["category"] == "Executable"
    assert res["risk_score"] == 95
    assert res["risk_level"] == "Critical"
    assert "Executable file detected." in res["reasons"]
    assert res["recommendation"] == "Block immediately."

def test_executable_bat():
    res = attachment_detector.analyze_attachment("script.bat")
    assert res["extension"] == ".bat"
    assert res["category"] == "Executable"
    assert res["risk_score"] == 95

def test_executable_scr():
    res = attachment_detector.analyze_attachment("screensaver.scr")
    assert res["extension"] == ".scr"
    assert res["category"] == "Executable"
    assert res["risk_score"] == 95

def test_macro_docm():
    res = attachment_detector.analyze_attachment("invoice.docm")
    assert res["extension"] == ".docm"
    assert res["category"] == "Document"
    assert res["risk_score"] == 80
    assert res["risk_level"] == "High"
    assert "Macro-enabled Office document detected." in res["reasons"]
    assert res["recommendation"] == "Do not open unless verified."

def test_macro_xlsm():
    res = attachment_detector.analyze_attachment("sheet.xlsm")
    assert res["extension"] == ".xlsm"
    assert res["risk_score"] == 80

def test_macro_pptm():
    res = attachment_detector.analyze_attachment("slide.pptm")
    assert res["extension"] == ".pptm"
    assert res["risk_score"] == 80

def test_script_js():
    res = attachment_detector.analyze_attachment("payload.js")
    assert res["extension"] == ".js"
    assert res["category"] == "Script"
    assert res["risk_score"] == 90
    assert res["risk_level"] == "Critical"
    assert "Script file detected." in res["reasons"]

def test_script_py():
    res = attachment_detector.analyze_attachment("tool.py")
    assert res["extension"] == ".py"
    assert res["category"] == "Script"
    assert res["risk_score"] == 90

def test_archive_zip():
    res = attachment_detector.analyze_attachment("backup.zip")
    assert res["extension"] == ".zip"
    assert res["category"] == "Archive"
    assert res["risk_score"] == 45
    assert res["risk_level"] == "Medium"
    assert "Archive file detected." in res["reasons"]
    assert res["recommendation"] == "Verify sender before opening."

def test_archive_rar():
    res = attachment_detector.analyze_attachment("archive.rar")
    assert res["extension"] == ".rar"
    assert res["risk_score"] == 45

def test_archive_tar_gz():
    res = attachment_detector.analyze_attachment("package.tar.gz")
    assert res["extension"] == ".gz"
    assert res["category"] == "Archive"
    assert res["risk_score"] == 45
    # Should not trigger double extension warning
    assert "Double extension detected." not in res["reasons"]

def test_iso_image():
    res = attachment_detector.analyze_attachment("image.iso")
    assert res["extension"] == ".iso"
    assert res["category"] == "Archive"
    assert res["risk_score"] == 75
    assert res["risk_level"] == "High"
    assert "ISO disk image detected." in res["reasons"]

def test_double_extension_exe():
    res = attachment_detector.analyze_attachment("invoice.pdf.exe")
    assert res["extension"] == ".exe"
    assert res["category"] == "Executable"
    assert res["risk_score"] == 100
    assert res["risk_level"] == "Critical"
    assert "Double extension detected." in res["reasons"]

def test_double_extension_scr():
    res = attachment_detector.analyze_attachment("resume.docx.scr")
    assert res["extension"] == ".scr"
    assert res["category"] == "Executable"
    assert res["risk_score"] == 100
    assert "Double extension detected." in res["reasons"]

def test_double_extension_js():
    res = attachment_detector.analyze_attachment("photo.jpg.js")
    assert res["extension"] == ".js"
    assert res["category"] == "Script"
    assert res["risk_score"] == 100
    assert "Double extension detected." in res["reasons"]

def test_long_filename_safe():
    # 121 character PDF
    long_name = "a" * 117 + ".pdf"
    res = attachment_detector.analyze_attachment(long_name)
    assert res["extension"] == ".pdf"
    assert res["risk_score"] == 15
    assert res["risk_level"] == "Safe"
    assert "Filename exceeds 120 characters." in res["reasons"]

def test_long_filename_exe():
    # 121 character EXE
    long_name = "a" * 117 + ".exe"
    res = attachment_detector.analyze_attachment(long_name)
    assert res["extension"] == ".exe"
    assert res["risk_score"] == 100  # Clamped to 100
    assert res["risk_level"] == "Critical"
    assert "Filename exceeds 120 characters." in res["reasons"]

def test_unknown_extension():
    res = attachment_detector.analyze_attachment("config.customconf")
    assert res["extension"] == ".customconf"
    assert res["category"] == "Unknown"
    assert res["risk_score"] == 25
    assert res["risk_level"] == "Low"
    assert "Unknown extension detected." in res["reasons"]

def test_image_png():
    res = attachment_detector.analyze_attachment("avatar.png")
    assert res["extension"] == ".png"
    assert res["category"] == "Image"
    assert res["risk_score"] == 0
    assert res["risk_level"] == "Safe"

def test_audio_mp3():
    res = attachment_detector.analyze_attachment("song.mp3")
    assert res["extension"] == ".mp3"
    assert res["category"] == "Audio"
    assert res["risk_score"] == 0

def test_video_mp4():
    res = attachment_detector.analyze_attachment("movie.mp4")
    assert res["extension"] == ".mp4"
    assert res["category"] == "Video"
    assert res["risk_score"] == 0

def test_empty_filename():
    res1 = attachment_detector.analyze_attachment("")
    assert res1["filename"] == ""
    assert res1["risk_score"] == 100
    assert res1["risk_level"] == "Critical"
    
    res2 = attachment_detector.analyze_attachment("   ")
    assert res2["filename"] == ""
    assert res2["risk_score"] == 100

def test_uppercase_extension():
    res = attachment_detector.analyze_attachment("document.PDF")
    assert res["extension"] == ".PDF"
    assert res["category"] == "Document"
    assert res["risk_score"] == 0

def test_mixed_case_extension():
    res = attachment_detector.analyze_attachment("payload.jS")
    assert res["extension"] == ".jS"
    assert res["category"] == "Script"
    assert res["risk_score"] == 90

def test_hidden_executable_space():
    res = attachment_detector.analyze_attachment("report.pdf .exe")
    assert res["extension"] == ".exe"
    assert res["category"] == "Executable"
    assert res["risk_score"] == 100
    assert res["risk_level"] == "Critical"
    assert "Hidden executable detected." in res["reasons"]
