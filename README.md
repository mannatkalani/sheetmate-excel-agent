# SheetMate: AI Agent for Excel

An add-in that works beside your sheet in Microsoft Excel. It flags data errors, answers questions about your data and writes changes only after you approve them.

## Features

- **Error detection:** blanks, duplicate rows, invalid numbers and dates, out-of-range values, unusual values and likely misspellings, marked in red.
- **Fix errors:** proposes corrections for misspellings and extra spaces.
- **Import records:** reads images, PDFs, XLSX, CSV and text files, and proposes new rows (or a new table in an empty sheet).
- **Ask your data:** totals and averages are calculated in Python; relevant rows are retrieved by keyword for the model.
- **Web search:** through a separate research agent.
- **Human approval:** nothing suggested by the model is written without your approval. Undo is available.
- **Chat history:** saved in the browser.

## How it works

```
Excel task pane (Office.js)
        |  REST
FastAPI server
        |-- rule checks (pandas, no model call)
        |-- file extraction (Gemini)
        '-- Google ADK agent: audit, read rows, stats, retrieval, propose changes
                 '-- web research agent (Google Search)
```

## Setup (macOS)

You need Python 3.10+, Node.js, a [Gemini API key](https://aistudio.google.com/apikey) and Excel.

```bash
git clone https://github.com/mannatkalani/sheetmate-excel-agent.git
cd sheetmate-excel-agent
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # add your API key to .env
npx office-addin-dev-certs install
uvicorn server:app --port 3000 --ssl-keyfile ~/.office-addin-dev-certs/localhost.key --ssl-certfile ~/.office-addin-dev-certs/localhost.crt
```

Check that `https://localhost:3000` opens without a certificate warning.

### Add it to Excel on the web

**Home → Add-ins → More Add-ins → My Add-ins → Manage My Add-ins → Upload My Add-in**, then select `manifest.xml`.

Chrome may block Excel on the web from reaching a local server. Allow local network access for the Excel site if Chrome offers it.

## Usage

Keep headings in row 1, then try:

- `Set D8 to 34`
- `What is the average loan amount by city?`
- Attach a bill or table photo and press **Send**

## Limitations

- Runs locally for a single user; there is no login.
- Handles up to 3000 rows per sheet.
- Retrieval is keyword based, not embedding based.
- Extracted data can be wrong. Check it before approving.
- Sheet contents and attached files are sent to Google's API. Do not use sensitive data.
- Error marks are real cell fills. Use **Clear marks** before sharing a workbook.

## Raw data to table

- Paste unstructured records into the chat on a blank tab. SheetMate chooses the columns and shows a preview before writing.
- **Make ledger** turns a simple list into a daily ledger with totals, on a new tab.
- Short commands can add columns, format, sort, filter and chart.
