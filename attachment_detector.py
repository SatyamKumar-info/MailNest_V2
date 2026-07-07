# -*- coding: utf-8 -*-
"""
attachment_detector.py

This module implements an offline attachment security analyzer for the MailNest
Email Security Gateway. It inspects filenames and extensions locally to flag
suspicious files before any machine learning pipeline processes them.
"""

from typing import TypedDict, List

# Extention categories
DOCUMENTS = {'pdf', 'doc', 'docx', 'docm', 'xls', 'xlsx', 'xlsm', 'ppt', 'pptx', 'pptm'}
ARCHIVES = {'zip', 'rar', '7z', 'tar', 'gz', 'iso'}
EXECUTABLES = {'exe', 'dll', 'msi', 'bat', 'cmd', 'scr', 'ps1', 'jar', 'apk', 'com'}
SCRIPTS = {'js', 'vbs', 'hta', 'py', 'sh'}
IMAGES = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'svg', 'webp'}
AUDIO = {'mp3', 'wav', 'ogg'}
VIDEO = {'mp4', 'avi', 'mkv', 'mov'}

ALL_KNOWN_EXTENSIONS = DOCUMENTS | ARCHIVES | EXECUTABLES | SCRIPTS | IMAGES | AUDIO | VIDEO


class AttachmentAnalysisResult(TypedDict):
    filename: str
    extension: str
    risk_score: int
    risk_level: str
    category: str
    reasons: List[str]
    recommendation: str


def analyze_attachment(file_name: str) -> AttachmentAnalysisResult:
    """
    Analyzes an attachment filename locally for security risks.
    
    Args:
        file_name (str): The filename of the attachment to analyze.
        
    Returns:
        AttachmentAnalysisResult: The risk assessment dictionary containing
                                  filename, extension, risk_score, risk_level,
                                  category, reasons, and recommendation.
    """
    # Handle empty/whitespace filename
    if not file_name or not file_name.strip():
        return {
            "filename": "",
            "extension": "",
            "risk_score": 100,
            "risk_level": "Critical",
            "category": "Unknown",
            "reasons": ["Empty filename provided."],
            "recommendation": "Block immediately."
        }
        
    reasons = []
    
    # 1. Extract raw extension and clean extension
    last_dot_idx = file_name.rfind('.')
    if last_dot_idx == -1:
        ext = ""
        clean_ext = ""
    else:
        ext = file_name[last_dot_idx:]
        clean_ext = file_name[last_dot_idx+1:].lower().strip()

    # 2. Determine Category
    if clean_ext in DOCUMENTS:
        category = "Document"
    elif clean_ext in ARCHIVES:
        category = "Archive"
    elif clean_ext in EXECUTABLES:
        category = "Executable"
    elif clean_ext in SCRIPTS:
        category = "Script"
    elif clean_ext in IMAGES:
        category = "Image"
    elif clean_ext in AUDIO:
        category = "Audio"
    elif clean_ext in VIDEO:
        category = "Video"
    else:
        category = "Unknown"

    # 3. Determine Base Risk Score
    base_risk = 0
    if clean_ext in EXECUTABLES:
        base_risk = 95
        reasons.append("Executable file detected.")
    elif clean_ext in SCRIPTS:
        base_risk = 90
        reasons.append("Script file detected.")
    elif clean_ext in {'docm', 'xlsm', 'pptm'}:
        base_risk = 80
        reasons.append("Macro-enabled Office document detected.")
    elif clean_ext == 'iso':
        base_risk = 75
        reasons.append("ISO disk image detected.")
    elif clean_ext in {'zip', 'rar', '7z', 'tar', 'gz'}:
        base_risk = 45
        reasons.append("Archive file detected.")
    elif clean_ext in {'pdf', 'docx', 'xlsx', 'pptx'}:
        base_risk = 0
    elif clean_ext in DOCUMENTS:
        base_risk = 0
    elif clean_ext in IMAGES | AUDIO | VIDEO:
        base_risk = 0
    else:
        # Unknown extension or empty extension
        base_risk = 25
        reasons.append("Unknown extension detected.")

    risk_score = base_risk

    # 4. Check Override Rules
    
    # Rule 7: Double Extension detection
    is_double_ext = False
    parts = file_name.split('.')
    if len(parts) > 2:
        penultimate = parts[-2].lower().strip()
        last_ext = parts[-1].lower().strip()
        # Exclude common legitimate archive extensions (tar.gz)
        if f"{penultimate}.{last_ext}" != "tar.gz":
            if penultimate in ALL_KNOWN_EXTENSIONS:
                is_double_ext = True
                
    # Rule 9: Hidden Executable detection
    is_hidden_exe = False
    if last_dot_idx > 0:
        if clean_ext in EXECUTABLES or clean_ext in SCRIPTS:
            if file_name[last_dot_idx - 1].isspace():
                is_hidden_exe = True

    # Apply overrides
    if is_double_ext:
        risk_score = 100
        reasons.append("Double extension detected.")
    if is_hidden_exe:
        risk_score = 100
        reasons.append("Hidden executable detected.")

    # Rule 8: Very Long Filename check
    if len(file_name) > 120:
        if risk_score < 100:
            risk_score += 15
            if risk_score > 100:
                risk_score = 100
        reasons.append("Filename exceeds 120 characters.")

    # 5. Determine Risk Level
    if 0 <= risk_score <= 20:
        risk_level = "Safe"
    elif 21 <= risk_score <= 40:
        risk_level = "Low"
    elif 41 <= risk_score <= 60:
        risk_level = "Medium"
    elif 61 <= risk_score <= 80:
        risk_level = "High"
    else:
        risk_level = "Critical"

    # 6. Determine Recommendation
    if risk_level == "Safe":
        recommendation = "Safe to open."
    elif risk_level == "Low":
        recommendation = "Open only if expected."
    elif risk_level == "Medium":
        recommendation = "Verify sender before opening."
    elif risk_level == "High":
        recommendation = "Do not open unless verified."
    else:
        recommendation = "Block immediately."

    return {
        "filename": file_name,
        "extension": ext,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "category": category,
        "reasons": reasons,
        "recommendation": recommendation
    }
