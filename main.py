import os
import glob
import random
import json
import base64
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage
from src.vision_module import MedicalVisionModule
from src.retrieval_module import ClinicalRetrievalModule
from src.reporter_module import ClinicalReporter

# Import Gemini via LangChain
from langchain_google_genai import ChatGoogleGenerativeAI

def get_random_test_image(data_dir="./data/mednist/MedNIST"):
    """Grabs a random image from the MedNIST dataset for testing."""
    target_classes = ["CXR", "HeadCT"] 
    available_classes = [c for c in os.listdir(data_dir) if c in target_classes]
    
    if not available_classes:
        available_classes = os.listdir(data_dir)
        
    chosen_class = random.choice(available_classes)
    class_dir = os.path.join(data_dir, chosen_class)
    
    images = glob.glob(os.path.join(class_dir, "*.jpeg")) + glob.glob(os.path.join(class_dir, "*.jpg"))
    if not images:
        raise FileNotFoundError(f"No images found in {class_dir}")
        
    chosen_image = random.choice(images)
    return chosen_image, chosen_class

def extract_pathology_via_vision(llm, image_path, modality_prediction):
    """Passes the raw image to Gemini Vision to detect actual pathological findings."""
    print("      -> Analyzing scan for specific pathologies via Multimodal Vision...")
    
    # Read and encode the image
    with open(image_path, "rb") as image_file:
        image_data = base64.b64encode(image_file.read()).decode("utf-8")
        
    # Construct a multimodal prompt for Gemini
    prompt_text = (
        f"You are a radiologist. This is an image classified as '{modality_prediction}'. "
        "Identify any major pathological finding. If it looks normal, state 'Normal'. "
        "Keep your response strictly under 10 words, like 'CXR showing Cardiomegaly' or 'Normal HeadCT'."
    )
    
    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt_text},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}}
        ]
    )
    
    # Get the visual analysis
    try:
        response = llm.invoke([message])
        vision_finding = response.content.strip()
        return vision_finding
    except Exception as e:
        print(f"[WARN] Vision analysis failed: {e}. Falling back to default.")
        return f"Normal {modality_prediction}"
    
def run_triage_pipeline():
    print("="*50)
    print(" INITIALIZING AI MEDICAL TRIAGE PIPELINE (GEMINI EDITION)")
    print("="*50)

    # Load hidden API keys from the local .env file safely
    load_dotenv() 

    # Fail-safe check to make sure the environment key is present locally
    if "GOOGLE_API_KEY" not in os.environ:
        print("\n[ERROR] Missing GOOGLE_API_KEY! Please ensure your key is added to the local .env file.")
        return

    # Robust Fallback Cascade: Tries the newest models first, falls back smoothly on 404s
    primary_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    fallback_1 = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0)
    fallback_2 = ChatGoogleGenerativeAI(model="gemini-1.0-pro", temperature=0) 

    # Chain the fallbacks together
    robust_llm = primary_llm.with_fallbacks([fallback_1, fallback_2])

    print("\n[1/3] Loading Vision, Retrieval, and Reporting Modules...")
    weights_path = "./weights/densenet_mednist.pth"
    vision = MedicalVisionModule(model_weights_path=weights_path if os.path.exists(weights_path) else None)
    retriever = ClinicalRetrievalModule()
    
    # Pass the robust fallback model into the clinical reporter
    reporter = ClinicalReporter(llm=robust_llm) 

    # Fetch a random image for testing
    try:
        test_image_path, true_class = get_random_test_image()
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        print("Please ensure the MedNIST dataset training has run successfully.")
        return

    print(f"\n[2/3] New Patient Scan Received.")
    print(f"      Image Path: {test_image_path}")
    print(f"      Ground Truth Modality: {true_class}")

    print("\n[3/3] Executing Pipeline...")
    print("      -> Running CNN Analysis...")
    vision_result = vision.extract_finding(test_image_path)
    finding_label = vision_result["modality_finding"]
    confidence = vision_result["confidence_score"]
    
    print(f"         Prediction: {finding_label} (Confidence: {confidence:.2%})")

    # Use Gemini's Multimodal Vision to extract the real pathological finding from the image
    simulated_condition = extract_pathology_via_vision(robust_llm, test_image_path, finding_label)

    print(f"      -> Querying Vector Database for: '{simulated_condition}'")
    guideline = retriever.retrieve_guideline(simulated_condition)

    print("      -> Generating Structured Triage Report via Gemini...")
    patient_id = f"PT-{random.randint(10000, 99999)}"
    
    final_report = reporter.generate_report(
        patient_id=patient_id,
        finding=simulated_condition,
        confidence=confidence,
        guideline=guideline
    )

    print("\n" + "="*50)
    print(" FINAL CLINICAL TRIAGE REPORT")
    print("="*50)
    print(json.dumps(final_report, indent=4))

if __name__ == "__main__":
    run_triage_pipeline()