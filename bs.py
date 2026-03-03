import os
from google import genai
from PyPDF2 import PdfReader

# Load API key from environment variable
client = genai.Client(api_key=os.getenv("AIzaSyBA7L4iv0gnp97RmDSnw1r9V-uNSwBHcyk"))

def extract_pdf_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text

def analyze_financial_report(report_text):

    prompt = f"""
You are a senior financial analyst.

Analyze this annual report and provide:

1. Revenue growth trends
2. Debt trends
3. Major risk factors
4. Executive summary (max 200 words)
5. Investment thesis (bullet points)

REPORT:
{report_text[:12000]}
"""

    response = client.models.generate_content(
        model="gemini-3-flash-preview",   # ✅ THIS is correct for new API
        contents=prompt
    )

    return response.text

def main():
    pdf_path = input("Enter path to annual report PDF: ")
    print("\n📄 Extracting PDF text...")
    report_text = extract_pdf_text(pdf_path)

    print("🤖 Analyzing with Gemini...\n")
    analysis = analyze_financial_report(report_text)

    print("\n========== AI FINANCIAL ANALYSIS ==========\n")
    print(analysis)

if __name__ == "__main__":
    main()
