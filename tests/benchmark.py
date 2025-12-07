import asyncio
import json
import os
import pandas as pd
from typing import List, Dict, Any
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

# Add parent dir to path so we can import services
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.extractor import extract_invoice, extract_airway_bill
from models.schemas import Invoice, AirwayBill

console = Console()

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "data", "documents")
GT_DIR = os.path.join(BASE_DIR, "data", "ground_truth")

# [DEV MODE] Set this to the EXACT filename as it appears in your JSON.
# Example: "neb06511186.pdf" or "HAWB_SIN-10076768_SGSIN261120252025112618251148799999AFHAWB.pdf"
# Set to None to run all files.
TEST_ONLY_FILE = "neb06511186.pdf"
# TEST_ONLY_FILE = None 

# --- MAPPINGS ---
# Maps Ground Truth keys (after cleaning) to Pydantic Model keys
AWB_MAPPING = {
    "master_awb_no": "master_awb_no",
    "house_awb_no": "house_awb_no",
    "gross_weight_kg": "gross_weight_kg",
    "chargeable_weight_kg": "chargeable_weight_kg",
    "total_frieght": "total_freight",  # Handling typo in GT
    "frieght_currency": "currency",    # Handling mapping
    "pkg_in_qty": "pkg_in_qty"
}

INVOICE_MAPPING = {
    "invoice_number": "invoice_number",
    "invoice_date": "invoice_date",
    "invoice_currency": "currency",
    "invoice_toi": "invoice_toi",
    # Item level
    "item_description": "item_description",
    "item_part_no": "item_part_no",
    "item_quantity": "quantity",
    "item_unit_price": "rate",
    "item_uom": "unit",
    "item_origin_country": "country_of_origin",
    "item_cth": "item_cth"
}

class BenchmarkEngine:
    def __init__(self):
        self.results = []

    def clean_gt_key(self, key: str) -> str:
        """Removes whitespace, trailing commas, and normalizes keys."""
        return key.strip().replace(",", "")

    def load_ground_truth(self, filename: str) -> List[Dict]:
        path = os.path.join(GT_DIR, filename)
        if not os.path.exists(path):
            console.print(f"[bold red]Error:[/bold red] Ground truth file not found: {path}")
            return []
        
        with open(path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
            
        # Clean keys immediately upon load
        cleaned_data = []
        for entry in raw_data:
            clean_entry = {self.clean_gt_key(k): v for k, v in entry.items()}
            cleaned_data.append(clean_entry)
        return cleaned_data

    def flatten_invoice_extraction(self, invoice: Invoice, filename: str) -> List[Dict]:
        """Flattens hierarchical Invoice object to match flat Ground Truth."""
        flat_rows = []
        invoice_dict = invoice.dict()
        
        # If no items, add just the header
        if not invoice.items:
            row = {k: v for k, v in invoice_dict.items() if k != "items"}
            row["File Name"] = filename
            flat_rows.append(row)
            return flat_rows

        for item in invoice.items:
            # Start with header fields
            row = {k: v for k, v in invoice_dict.items() if k != "items"}
            # Update with item fields
            row.update(item.dict())
            row["File Name"] = filename
            flat_rows.append(row)
        
        return flat_rows

    def normalize_value(self, val: Any) -> str:
        """Normalizes values for comparison (strings, floats, dates)."""
        if val is None:
            return ""
        s_val = str(val).strip().lower()
        # Remove common formatting chars
        s_val = s_val.replace(",", "") # Handle 1,000.00 vs 1000.00
        # Basic float normalization
        try:
            f_val = float(s_val)
            return f"{f_val:.2f}"
        except ValueError:
            pass
        return s_val

    def calculate_match(self, pred: Any, truth: Any) -> int:
        return 1 if self.normalize_value(pred) == self.normalize_value(truth) else 0

    def get_target_files(self, gt_data: List[Dict]) -> set:
        """Determines which files to process based on GT and Config."""
        available_files = {x.get("File Name") for x in gt_data if x.get("File Name")}
        
        if TEST_ONLY_FILE:
            if TEST_ONLY_FILE in available_files:
                return {TEST_ONLY_FILE}
            else:
                return set() # File not in this specific GT dataset
        return available_files

    async def run_awb_test(self):
        gt_data = self.load_ground_truth("Airwaybill.json")
        files_to_process = self.get_target_files(gt_data)
        
        if not files_to_process and TEST_ONLY_FILE:
            # Only warn if we are running AWB test but file is missing from AWB GT
            # It might be an Invoice file, so we don't want to panic yet.
            pass
        
        if not files_to_process:
             return

        console.print(f"[bold blue]Processing {len(files_to_process)} AWB files...[/bold blue]")

        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}")) as progress:
            task = progress.add_task("[green]Extracting AWBs...", total=len(files_to_process))
            
            for filename in files_to_process:
                pdf_path = os.path.join(DOCS_DIR, filename)
                
                # Filter GT for this file
                file_gt = next((x for x in gt_data if x.get("File Name") == filename), None)
                
                if not os.path.exists(pdf_path):
                    console.print(f"[yellow]Skipping {filename} (PDF not found)[/yellow]")
                    progress.advance(task)
                    continue

                # Run AI
                try:
                    extracted_obj, _ = await extract_airway_bill(pdf_path, "gemini-3-pro-preview")
                    extracted_data = extracted_obj.dict()
                except Exception as e:
                    console.print(f"[red]Failed to extract {filename}: {e}[/red]")
                    progress.advance(task)
                    continue

                # Compare Fields
                for gt_key, model_key in AWB_MAPPING.items():
                    if gt_key in file_gt:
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

        if not files_to_process and TEST_ONLY_FILE:
             # Only warn if missing from BOTH
             pass
        
        if not files_to_process:
            return

        console.print(f"[bold blue]Processing {len(files_to_process)} Invoice files...[/bold blue]")
        
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}")) as progress:
            task = progress.add_task("[green]Extracting Invoices...", total=len(files_to_process))
            
            for filename in files_to_process:
                pdf_path = os.path.join(DOCS_DIR, filename)
                
                # Get all GT rows for this file
                file_gt_rows = [x for x in gt_data if x.get("File Name") == filename]
                
                if not os.path.exists(pdf_path):
                    console.print(f"[yellow]Skipping {filename} (PDF not found)[/yellow]")
                    progress.advance(task)
                    continue

                try:
                    extracted_obj, _ = await extract_invoice(pdf_path, "gemini-3-pro-preview")
                    # Flatten extracted data to match flat GT structure
                    flat_predictions = self.flatten_invoice_extraction(extracted_obj, filename)
                except Exception as e:
                    console.print(f"[red]Failed to extract {filename}: {e}[/red]")
                    progress.advance(task)
                    continue

                # Heuristic alignment: We assume order matches for simplicity, 
                # or match by Part No if available.
                # For this benchmark, we'll try to align by index (Row 1 GT vs Row 1 Pred).
                
                max_rows = max(len(file_gt_rows), len(flat_predictions))
                
                for i in range(max_rows):
                    gt_row = file_gt_rows[i] if i < len(file_gt_rows) else {}
                    pred_row = flat_predictions[i] if i < len(flat_predictions) else {}
                    
                    for gt_key, model_key in INVOICE_MAPPING.items():
                        # Only compare if GT has this field
                        if gt_key in gt_row:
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
            console.print("[red]No results to report. Check if TEST_ONLY_FILE matches a filename in your JSON.[/red]")
            return

        df = pd.DataFrame(self.results)
        
        # Overall Accuracy
        accuracy = (df["Match"].sum() / len(df)) * 100
        
        # Accuracy by Field
        field_acc = df.groupby("Field")["Match"].mean() * 100
        
        console.print("\n[bold underline]BENCHMARK REPORT[/bold underline]\n")
        console.print(f"Total Fields Checked: {len(df)}")
        console.print(f"Overall Accuracy: [bold green]{accuracy:.2f}%[/bold green]\n")
        
        # Field Breakdown Table
        table = Table(title="Accuracy by Field")
        table.add_column("Field Name", style="cyan")
        table.add_column("Accuracy", justify="right")
        table.add_column("Misses", justify="right")

        for field, acc in field_acc.sort_values(ascending=False).items():
            misses = len(df[(df["Field"] == field) & (df["Match"] == 0)])
            color = "green" if acc > 90 else "yellow" if acc > 70 else "red"
            table.add_row(field, f"[{color}]{acc:.1f}%[/{color}]", str(misses))
            
        console.print(table)
        
        # Show specific failures (limit to 10)
        failures = df[df["Match"] == 0].head(10)
        if not failures.empty:
            console.print("\n[bold red]Top 10 Mismatches:[/bold red]")
            fail_table = Table(show_header=True, header_style="bold magenta")
            fail_table.add_column("File")
            fail_table.add_column("Field")
            fail_table.add_column("Expected")
            fail_table.add_column("Got")
            
            for _, row in failures.iterrows():
                fail_table.add_row(
                    str(row["File"]), 
                    str(row["Field"]), 
                    str(row["Ground Truth"])[:30], 
                    str(row["Predicted"])[:30]
                )
            console.print(fail_table)

if __name__ == "__main__":
    engine = BenchmarkEngine()
    asyncio.run(engine.run_awb_test())
    asyncio.run(engine.run_invoice_test())
    engine.print_report()