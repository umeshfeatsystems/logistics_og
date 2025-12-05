# Logistics Document Extraction System

## Overview
A FastAPI-based system for extracting data from logistics documents (Invoices and Airway Bills) using Google Gemini API.

## Setup

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Environment Configuration**
   Create a `.env` file in the root directory and add your Gemini API key:
   ```
   GEMINI_API_KEY=your_api_key_here
   LOG_LEVEL=INFO
   ```

3. **Run the Server**
   ```bash
   uvicorn main:app --reload
   ```

## API Endpoints

### `POST /process`
Upload a PDF for processing.
- **file**: PDF file
- **model_name**: (Optional) Model to use (e.g., `gemini-1.5-pro`)

Returns a `job_id`.

### `GET /results/{job_id}`
Get the status and results of a processing job.

### `POST /evaluate`
Compare extraction accuracy across multiple models.
- **file**: PDF file
- **ground_truth**: JSON string of expected data

## Architecture
- **Phase 1**: Classification (Gemini) - Identifies document types and page ranges.
- **Phase 2**: Splitting (pypdf) - Splits the PDF into individual documents.
- **Phase 3**: Extraction (Gemini) - Extracts structured data from each document.
