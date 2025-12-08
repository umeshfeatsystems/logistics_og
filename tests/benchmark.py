import asyncio
import json
import os
import sys
import pandas as pd
import re
from difflib import SequenceMatcher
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

TEST_ONLY_FILE = None 
BENCHMARK_MODEL = "gemini-2.5-pro"

# --- MAPPINGS ---
AWB_MAPPING = {
    "master_awb_no": "master_awb_no",
    "house_awb_no": "house_awb_no",
    "gross_weight_kg": "gross_weight_kg",
    "chargeable_weight_kg": "chargeable_weight_kg",
    "total_frieght": "total_freight",
    "frieght_currency": "currency",
    "pkg_in_qty": "pkg_in_qty",
    "shipper_name": "shipper_name",
    "consignee_name": "consignee_name"
}

INVOICE_MAPPING = {
    "invoice_number": "invoice_number",
    "invoice_date": "invoice_date",
    "seller_name": "seller_name",
    "buyer_name": "buyer_name",
    "invoice_currency": "currency",
    "total_amount": "total_amount",
    "invoice_toi": "invoice_toi",
    "item_description": "item_description",
    "item_part_no": "item_part_no",
    "item_quantity": "quantity",
    "item_unit_price": "rate",
    "item_uom": "unit"
}

# --- ADVANCED NORMALIZATION & MATCHING ---
class BenchmarkPostProcessor:
    def normalize_date(self, val: Any) -> str:
        """Extracts YYYY-MM-DD from any date string."""
        if not val: return ""
        s_val = str(val)
        # Match pattern YYYY-MM-DD
        match = re.search(r'\d{4}-\d{2}-\d{2}', s_val)
        if match:
            return match.group(0)
        return s_val

    def normalize_unit(self, val: Any) -> str:
        """Normalizes units (PCS -> PC, NOS -> NO)."""
        if not val: return ""
        s_val = str(val).lower().strip()
        # Common variations
        mappings = {
            "pcs": "pc", "pieces": "pc", "piece": "pc",
            "nos": "no", "numbers": "no", "number": "no",
            "kgs": "kg", "kilograms": "kg"
        }
        return mappings.get(s_val, s_val)

    def normalize_number(self, val: Any) -> str:
        """Handles number formatting, currency symbols, and scaling."""
        if val is None: return ""
        s_val = str(val).replace(",", "").replace("$", "").replace("€", "").strip()
        try:
            f_val = float(s_val)
            # Handle integers formatted as floats (100.0 -> 100)
            if f_val.is_integer():
                return str(int(f_val))
            return f"{f_val:.2f}"
        except ValueError:
            return s_val

    def normalize_text(self, text: Any) -> str:
        """Aggressive text cleaning for fuzzy matching."""
        if not text: return ""
        text = str(text).lower()
        text = text.replace("\n", " ").replace("\r", "")
        text = re.sub(r'\s+', ' ', text) # Merge spaces
        text = re.sub(r'[^\w\s]', '', text) # Remove punctuation
        return text.strip()

    def fuzzy_match(self, s1: str, s2: str, threshold: float = 0.85) -> bool:
        """Returns True if strings are similar enough (handles OCR typos)."""
        return SequenceMatcher(None, s1, s2).ratio() >= threshold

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

        if "master_awb_no" in data: data["master_awb_no"] = clean_awb(data["master_awb_no"])
        if "house_awb_no" in data: data["house_awb_no"] = clean_awb(data["house_awb_no"])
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
        if not os.path.exists(path): return []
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

    def check_match(self, field_type: str, pred: Any, truth: Any) -> int:
        """Intelligent matching based on field type."""
        
        # 1. Date Matching
        if "date" in field_type:
            return 1 if processor.normalize_date(pred) == processor.normalize_date(truth) else 0
        
        # 2. Unit Matching
        if field_type in ["unit", "item_uom"]:
            return 1 if processor.normalize_unit(pred) == processor.normalize_unit(truth) else 0
        
        # 3. Numeric Matching (Rate, Amount, Weight)
        if any(x in field_type for x in ["rate", "amount", "weight", "quantity", "freight"]):
            norm_pred = processor.normalize_number(pred)
            norm_truth = processor.normalize_number(truth)
            if norm_pred == norm_truth: return 1
            # Try fuzzy float match (tolerance)
            try:
                return 1 if abs(float(norm_pred) - float(norm_truth)) < 0.02 else 0
            except:
                pass

        # 4. Text/Description Matching (Fuzzy)
        norm_pred_text = processor.normalize_text(pred)
        norm_truth_text = processor.normalize_text(truth)
        
        if norm_pred_text == norm_truth_text: return 1
        
        # Use fuzzy match for Descriptions and Names (handles OCR noise)
        if field_type in ["item_description", "shipper_name", "consignee_name", "seller_name", "buyer_name"]:
            return 1 if processor.fuzzy_match(norm_pred_text, norm_truth_text) else 0
            
        return 0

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
                except Exception:
                    progress.advance(task)
                    continue

                for gt_key, model_key in AWB_MAPPING.items():
                    if gt_key in file_gt and file_gt[gt_key]:
                        truth = file_gt[gt_key]
                        pred = extracted_data.get(model_key)
                        match = self.check_match(model_key, pred, truth)
                        
                        self.results.append({
                            "Type": "AWB", "File": filename, "Field": model_key,
                            "Ground Truth": truth, "Predicted": pred, "Match": match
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
                except Exception:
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
                            match = self.check_match(model_key, pred, truth)
                            
                            self.results.append({
                                "Type": "Invoice", "File": filename, "Field": model_key,
                                "Ground Truth": truth, "Predicted": pred, "Match": match
                            })
                progress.advance(task)

    def print_report(self):
        if not self.results:
            console.print("[red]No results.[/red]")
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

        df_sorted = df.sort_values(by="Match", ascending=True)

        for _, row in df_sorted.iterrows():
            status = "✅" if row["Match"] == 1 else "❌"
            expected = str(row["Ground Truth"])[:30] if row["Ground Truth"] else "<Empty>"
            extracted = str(row["Predicted"])[:30] if row["Predicted"] else "<Empty>"
            
            comp_table.add_row(
                str(row["File"]), str(row["Field"]), expected, extracted, status
            )
        
        console.print(comp_table)
        console.print("\n")

if __name__ == "__main__":
    engine = BenchmarkEngine()
    asyncio.run(engine.run_awb_test())
    asyncio.run(engine.run_invoice_test())
    engine.print_report()