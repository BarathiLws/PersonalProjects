Resume Match Analyzer
=====================

This app analyzes a resume against a job description and generates a structured report.

Setup Requirements
-----------------
Before running the app, make sure you set up your API key:

1. Create a file named .env in the project folder.
2. Add your OpenAI API key in the following format:
   OPENAI_API_KEY=your_openai_api_key_here
3. Optional: set the model name if needed:
   OPENAI_MODEL=gpt-4o-mini

Install dependencies:
---------------------
pip install -r requirements.txt

Run the app:
------------
chainlit run app1.py

Important Notes
---------------
- The app will not run properly until the API key is configured.
- Do not share your .env file or API key with others.
