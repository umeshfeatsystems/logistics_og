import asyncio
import json
import os
import sys
import pandas as pd
import re
from typing import List, Dict, Any
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich import box

# --- PATH SETUP ---
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- IMPORTS ---
from models.gemini_config import configure_gemini
from utils.helpers import setup_logging
from services.extractor import extract_invoice, extract_airway_bill
from models.schemas import Invoice, AirwayBill

# --- INITIALIZATION ---
configure_gemini()
logger = setup_logging("benchmark")
console = Console()

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "data", "documents")
GT_DIR = os.path.join(BASE_DIR, "data", "ground_truth")

# TEST_ONLY_FILE = "neb06511186.pdf"
TEST_ONLY_FILE = None 

BENCHMARK_MODEL = "gemini-2.5-pro"

# --- 1. EXPANDED PROFESSIONAL MAPPINGS ---
# We now check Entities (Who) and Dates (When), not just Amounts.

AWB_MAPPING = {
    # Identity
    "master_awb_no": "master_awb_no",
    "house_awb_no": "house_awb_no",
    # Entities (CRITICAL FOR BILLING)
    "shipper_name": "shipper_name",
    "consignee_name": "consignee_name", # Ensure your JSON has this key!
    # Payload
    "gross_weight_kg": "gross_weight_kg",
    "chargeable_weight_kg": "chargeable_weight_kg",
    "pkg_in_qty": "pkg_in_qty",
    # Financials
    "total_frieght": "total_freight",
    "frieght_currency": "currency",
}

INVOICE_MAPPING = {
    # Identity
    "invoice_number": "invoice_number",
    "invoice_date": "invoice_date",
    # Entities
    "seller_name": "seller_name",
    "buyer_name": "buyer_name",
    # Financials
    "invoice_currency": "currency",
    "total_amount": "total_amount",
    "invoice_toi": "invoice_toi",
    # Line Items
    "item_description": "item_description",
    "item_part_no": "item_part_no",
    "item_quantity": "quantity",
    "item_unit_price": "rate",
    "item_uom": "unit"
}

# --- 2. ADVANCED NORMALIZATION ---
class BenchmarkPostProcessor:
    def normalize_text(self, text: Any) -> str:
        """
        Professional text cleaning:
        1. Converts to lower case
        2. Removes newlines (crucial for PDF multi-line text)
        3. Removes extra spaces
        4. Removes punctuation marks that confuse exact matches
        """
        if not text: return ""
        text = str(text).lower()
        text = text.replace("\n", " ").replace("\r", "")
        text = re.sub(r'\s+', ' ', text) # Merge multiple spaces
        text = re.sub(r'[^\w\s]', '', text) # Remove punctuation (inc., ltd., etc)
        return text.strip()

    def normalize_number(self, val: Any) -> str:
        """Handles float precision issues (100.0 vs 100)."""
        if val is None: return ""
        # Remove currency symbols and commas
        s_val = str(val).replace(",", "").replace("$", "").replace("€", "")
        # Extract digits
        try:
            f_val = float(s_val)
            return f"{f_val:.2f}"
        except ValueError:
            return str(val).strip()

    def process_invoice(self, data: Dict[str, Any]) -> Dict[str, Any]:
        toi = data.get("invoice_toi", "") or ""
        if toi and "FCA" in str(toi).upper(): data["invoice_toi"] = "FOB"
        return data

    def process_airway_bill(self, data: Dict[str, Any]) -> Dict[str, Any]:
        def clean_awb(value):
            if not value: return None
            return "".join(filter(str.isalnum, str(value)))
            
        def clean_numeric(value):
            if not value: return None
            return "".join(c for c in str(value) if c.isdigit() or c == '.')

        # ID Cleaning
        if "master_awb_no" in data: data["master_awb_no"] = clean_awb(data["master_awb_no"])
        if "house_awb_no" in data: data["house_awb_no"] = clean_awb(data["house_awb_no"])
        
        # Weight Cleaning
        if "gross_weight_kg" in data: data["gross_weight_kg"] = clean_numeric(data.get("gross_weight_kg"))
        if "chargeable_weight_kg" in data: data["chargeable_weight_kg"] = clean_numeric(data.get("chargeable_weight_kg"))
        
        return data

processor = BenchmarkPostProcessor()

class BenchmarkEngine:
    def __init__(self):
        self.results = []

    def clean_gt_key(self, key: str) -> str:
        return key.strip().replace(",", "")

    def load_ground_truth(self, filename: str) -> List[Dict]:
        path = os.path.join(GT_DIR, filename)
        if not os.path.exists(path):
            console.print(f"[bold red]Error:[/bold red] Ground truth file not found: {path}")
            return []
        
        with open(path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
            
        cleaned_data = []
        for entry in raw_data:
            clean_entry = {self.clean_gt_key(k): v for k, v in entry.items()}
            cleaned_data.append(clean_entry)
        return cleaned_data

    def flatten_invoice_extraction(self, invoice: Invoice, filename: str) -> List[Dict]:
        flat_rows = []
        invoice_dict = invoice.model_dump()
        
        if not invoice.items:
            row = {k: v for k, v in invoice_dict.items() if k != "items"}
            row["File Name"] = filename
            flat_rows.append(row)
            return flat_rows

        for item in invoice.items:
            row = {k: v for k, v in invoice_dict.items() if k != "items"}
            row.update(item.model_dump())
            row["File Name"] = filename
            flat_rows.append(row)
        
        return flat_rows

    def calculate_match(self, pred: Any, truth: Any) -> int:
        """Decides which normalization strategy to use based on content."""
        # Check if it looks like a number
        is_numeric = False
        try:
            float(str(pred).replace(",", ""))
            float(str(truth).replace(",", ""))
            is_numeric = True
        except:
            is_numeric = False

        if is_numeric:
            return 1 if processor.normalize_number(pred) == processor.normalize_number(truth) else 0
        else:
            return 1 if processor.normalize_text(pred) == processor.normalize_text(truth) else 0

    def get_target_files(self, gt_data: List[Dict]) -> set:
        available_files = {x.get("File Name") for x in gt_data if x.get("File Name")}
        if TEST_ONLY_FILE:
            return {TEST_ONLY_FILE} if TEST_ONLY_FILE in available_files else set()
        return available_files

    async def run_awb_test(self):
        gt_data = self.load_ground_truth("Airwaybill.json")
        files_to_process = self.get_target_files(gt_data)
        if not files_to_process: return

        console.print(f"[bold blue]Processing {len(files_to_process)} AWB files...[/bold blue]")

        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}")) as progress:
            task = progress.add_task("[green]Extracting AWBs...", total=len(files_to_process))
            
            for filename in files_to_process:
                pdf_path = os.path.join(DOCS_DIR, filename)
                file_gt = next((x for x in gt_data if x.get("File Name") == filename), None)
                
                if not os.path.exists(pdf_path):
                    progress.advance(task)
                    continue

                try:
                    extracted_obj, _ = await extract_airway_bill(pdf_path, BENCHMARK_MODEL)
                    extracted_data = extracted_obj.model_dump()
                    extracted_data = processor.process_airway_bill(extracted_data)
                except Exception as e:
                    console.print(f"[red]Failed to extract {filename}: {e}[/red]")
                    progress.advance(task)
                    continue

                for gt_key, model_key in AWB_MAPPING.items():
                    # Only check if the Ground Truth actually contains this field
                    if gt_key in file_gt and file_gt[gt_key]:
                        truth = file_gt[gt_key]
                        pred = extracted_data.get(model_key)
                        match = self.calculate_match(pred, truth)
                        
                        self.results.append({
                            "Type": "AWB",
                            "File": filename,
                            "Field": model_key,
                            "Ground Truth": truth,
                            "Predicted": pred,
                            "Match": match
                        })
                progress.advance(task)

    async def run_invoice_test(self):
        gt_data = self.load_ground_truth("InvoiceData.json")
        files_to_process = self.get_target_files(gt_data)
        if not files_to_process: return

        console.print(f"[bold blue]Processing {len(files_to_process)} Invoice files...[/bold blue]")
        
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}")) as progress:
            task = progress.add_task("[green]Extracting Invoices...", total=len(files_to_process))
            
            for filename in files_to_process:
                pdf_path = os.path.join(DOCS_DIR, filename)
                file_gt_rows = [x for x in gt_data if x.get("File Name") == filename]
                
                if not os.path.exists(pdf_path):
                    progress.advance(task)
                    continue

                try:
                    extracted_obj, _ = await extract_invoice(pdf_path, BENCHMARK_MODEL)
                    flat_predictions = self.flatten_invoice_extraction(extracted_obj, filename)
                    flat_predictions = [processor.process_invoice(row) for row in flat_predictions]
                except Exception as e:
                    console.print(f"[red]Failed to extract {filename}: {e}[/red]")
                    progress.advance(task)
                    continue

                max_rows = max(len(file_gt_rows), len(flat_predictions))
                for i in range(max_rows):
                    gt_row = file_gt_rows[i] if i < len(file_gt_rows) else {}
                    pred_row = flat_predictions[i] if i < len(flat_predictions) else {}
                    
                    for gt_key, model_key in INVOICE_MAPPING.items():
                        if gt_key in gt_row and gt_row[gt_key]:
                            truth = gt_row[gt_key]
                            pred = pred_row.get(model_key)
                            match = self.calculate_match(pred, truth)
                            
                            self.results.append({
                                "Type": "Invoice",
                                "File": filename,
                                "Field": model_key,
                                "Ground Truth": truth,
                                "Predicted": pred,
                                "Match": match
                            })
                progress.advance(task)

    def print_report(self):
        if not self.results:
            console.print("[red]No results to report.[/red]")
            return

        df = pd.DataFrame(self.results)
        accuracy = (df["Match"].sum() / len(df)) * 100
        
        console.print("\n[bold underline]PROFESSIONAL BENCHMARK REPORT[/bold underline]\n")
        console.print(f"Overall Accuracy: [bold green]{accuracy:.2f}%[/bold green]")
        
        console.print("\n[bold blue]Detailed Verification (Extracted vs Expected)[/bold blue]")
        comp_table = Table(box=box.SIMPLE_HEAD)
        comp_table.add_column("File", style="cyan")
        comp_table.add_column("Field", style="magenta")
        comp_table.add_column("Expected (Ground Truth)", style="green")
        comp_table.add_column("Extracted (AI)", style="yellow")
        comp_table.add_column("Status", justify="center")

        # Sort by match status (Errors first)
        df_sorted = df.sort_values(by="Match", ascending=True)

        for _, row in df_sorted.iterrows():
            status = "✅" if row["Match"] == 1 else "❌"
            expected = str(row["Ground Truth"])[:40] if row["Ground Truth"] else "<Empty>"
            extracted = str(row["Predicted"])[:40] if row["Predicted"] else "<Empty>"
            
            comp_table.add_row(
                str(row["File"]),
                str(row["Field"]),
                expected,
                extracted,
                status
            )
        
        console.print(comp_table)
        console.print("\n")

if __name__ == "__main__":
    engine = BenchmarkEngine()
    asyncio.run(engine.run_awb_test())
    asyncio.run(engine.run_invoice_test())
    engine.print_report()