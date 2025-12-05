import time
import google.generativeai as genai
from typing import Tuple, Optional
from models.schemas import Invoice, AirwayBill
from models.gemini_config import get_generation_config

INVOICE_PROMPT = """
You are a forensic Customs Data Extractor. Extract data for Customs Filing.

### FIELD MAPPING (Manager Layout):
- **Seller Name:** Map to `seller_name`.
- **Buyer Name:** Map to `buyer_name`.
- **IncoTerms:** Map to `invoice_toi` (e.g. FCA, FOB).
- **Currency:** Map to `currency`.
- **Total Amount:** Map to `total_amount`.

### LINE ITEMS:
- **Description:** `item_description`
- **Part No:** `item_part_no`
- **HS Code:** `hsn_code`
- **COO:** `country_of_origin`

Return JSON strictly matching the `Invoice` schema.
"""

AWB_PROMPT = """
Extract AIRWAY BILL details.
- Map "Shipper" to `shipper_name`.
- Map "Master AWB" to `master_awb_no`.
- Map "House AWB" to `house_awb_no`.
Return JSON matching the `AirwayBill` schema.
"""

def execute_with_retry(func, retries=3, delay=2):
    last_err = None
    for i in range(retries):
        try:
            return func()
        except Exception as e:
            print(f"Retry {i+1}: {e}")
            last_err = e
            time.sleep(delay)
    raise last_err

async def extract_invoice(pdf_path: str, model_name: str) -> Tuple[Invoice, Optional[dict]]:
    try:
        pdf_file = genai.upload_file(pdf_path, mime_type="application/pdf")
        model = genai.GenerativeModel(model_name)
        config = get_generation_config(response_schema=Invoice)
        
        def _call():
            return model.generate_content([INVOICE_PROMPT, pdf_file], generation_config=config, request_options={"timeout": 600})
            
        response = execute_with_retry(_call)
        
        usage = None
        if response.usage_metadata:
            usage = {
                "prompt_token_count": response.usage_metadata.prompt_token_count,
                "candidates_token_count": response.usage_metadata.candidates_token_count,
                "total_token_count": response.usage_metadata.total_token_count
            }
            
        return Invoice.model_validate_json(response.text), usage
    except Exception as e:
        print(f"Invoice Extraction Failed: {e}")
        return Invoice(), None

async def extract_airway_bill(pdf_path: str, model_name: str) -> Tuple[AirwayBill, Optional[dict]]:
    try:
        pdf_file = genai.upload_file(pdf_path, mime_type="application/pdf")
        model = genai.GenerativeModel(model_name)
        config = get_generation_config(response_schema=AirwayBill)
        
        def _call():
            return model.generate_content([AWB_PROMPT, pdf_file], generation_config=config, request_options={"timeout": 600})

        response = execute_with_retry(_call)
        
        usage = None
        if response.usage_metadata:
            usage = {
                "prompt_token_count": response.usage_metadata.prompt_token_count,
                "candidates_token_count": response.usage_metadata.candidates_token_count,
                "total_token_count": response.usage_metadata.total_token_count
            }

        return AirwayBill.model_validate_json(response.text), usage
    except Exception as e:
        print(f"AWB Extraction Failed: {e}")
        return AirwayBill(), None