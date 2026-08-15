import json
import re
import logging
from core.pdf_ocr import OCRProcessor

logger = logging.getLogger(__name__)

def convert_pdf_to_reference_json(pdf_path, output_json_path, api_key):
    """Convert a PDF of reference answers to the required JSON format"""
    logger.info("Converting PDF reference answers to JSON format")
    
    # Extract text from PDF
    ocr = OCRProcessor(api_key=api_key)
    extracted_text = ocr.extract_text_from_file(pdf_path)
    
    # Process the extracted text to identify questions and answers
    reference_dict = parse_reference_text(extracted_text)
    
    # Save as JSON
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(reference_dict, f, indent=2)
    
    logger.info("Converted %d reference answers to JSON: %s", len(reference_dict), output_json_path)
    return output_json_path

def parse_reference_text(text):
    """Parse extracted text into questions and answers dict with support for multiple formats"""
    reference_dict = {}
    
    # Split into lines
    lines = text.split('\n')
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        
        # --- PATTERN 1: "X marker" on a separate line ---
        marker_match = re.search(r'(\d+)\s*marker', line, re.IGNORECASE)
        if marker_match:
            mark_value = marker_match.group(1)
            
            # Look for question on next line(s)
            question_text = ""
            answer_text = ""
            j = i + 1
            
            # Find question text (starts with q) and collect until "marking scheme"
            while j < len(lines) and "marking scheme" not in lines[j].lower():
                if lines[j].strip().startswith(("q)", "q.")):
                    question_text += lines[j].strip()[2:].strip() + " "
                elif question_text:  # If we've already started collecting question text
                    question_text += lines[j].strip() + " "
                j += 1
                
            # Now look for the marking scheme/answer
            while j < len(lines) and j < i + 30:  # Expanded search range
                if any(scheme in lines[j].lower() for scheme in ["marking scheme", "mark scheme", "answer", "solution"]):
                    j += 1  # Skip the header line
                    # Collect all lines until next marker or multiple blank lines
                    while j < len(lines):
                        if (re.search(r'(\d+)\s*marker', lines[j], re.IGNORECASE) or 
                            (not lines[j].strip() and j+1 < len(lines) and not lines[j+1].strip())):
                            break
                        answer_text += lines[j].strip() + " "
                        j += 1
                    break
                j += 1
            
            # Format the question with mark value and save to dict
            if question_text:
                full_question = question_text.strip() + f" ({mark_value} marks)"
                reference_dict[full_question] = answer_text.strip()
            
            i = j  # Move to the next potential question
            
        # --- PATTERN 2: Various standard question formats ---
        else:
            # Check for various question patterns
            question_patterns = [
                (r'(\d+)\.\s+(.+)', r"\2"),                             # "1. Question text"
                (r'[Qq]uestion\s+\d+[\.:]?\s*(.+)', r"\1"),             # "Question 1: text"
                (r'(.+)\s+\((\d+)\s*marks?\)', r"\1 (\2 marks)"),       # "Text (5 marks)"
                (r'(.+)\s+\((\d+)\s*points?\)', r"\1 (\2 points)"),     # "Text (5 points)"
                (r'(.+)\s+\[(\d+)\s*marks?\]', r"\1 (\2 marks)"),       # "Text [5 marks]"
                (r'(.+)\?\s*\((\d+)\s*marks?\)', r"\1? (\2 marks)"),    # "Text? (5 marks)"
                (r'q\d+[\.:]?\s*(.+)', r"\1")                           # "q1: text" or "q1. text"
            ]
            
            matched = False
            for pattern, replacement in question_patterns:
                match = re.match(pattern, line, re.IGNORECASE)
                if match:
                    matched = True
                    
                    # Extract question text
                    if '(' in replacement and 'marks' in replacement:
                        # Already has mark information
                        question_text = re.sub(pattern, replacement, line, flags=re.IGNORECASE)
                    else:
                        # Look for mark information in the line
                        mark_info = re.search(r'(\d+)\s*marks?', line, re.IGNORECASE)
                        if mark_info:
                            marks = mark_info.group(1)
                            question_text = re.sub(pattern, replacement, line, flags=re.IGNORECASE) + f" ({marks} marks)"
                        else:
                            # Do not fabricate a mark allocation. Preserve the question
                            # text as extracted; GradingEngine.detect_mark_allocation()
                            # will correctly raise RubricValidationError (review required)
                            # rather than silently grading this question out of an
                            # invented total.
                            question_text = re.sub(pattern, replacement, line, flags=re.IGNORECASE)
                    
                    # Look for answer in subsequent lines
                    answer_text = ""
                    j = i + 1
                    
                    # Skip blank lines
                    while j < len(lines) and not lines[j].strip():
                        j += 1
                    
                    # Collect answer until next potential question or multiple blank lines
                    while j < len(lines):
                        next_line = lines[j].strip()
                        
                        # Stop if we hit another question
                        if any(re.match(p[0], next_line, re.IGNORECASE) for p in question_patterns):
                            break
                            
                        # Stop if we hit marker pattern
                        if re.search(r'(\d+)\s*marker', next_line, re.IGNORECASE):
                            break
                            
                        # Stop on multiple blank lines
                        if not next_line and j+1 < len(lines) and not lines[j+1].strip():
                            break
                            
                        answer_text += next_line + " "
                        j += 1
                    
                    # Add to dictionary
                    reference_dict[question_text] = answer_text.strip()
                    i = j  # Move to next section
                    break
            
            if not matched:
                i += 1  # Not a question, move to next line
    
    return reference_dict
