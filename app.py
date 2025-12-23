import streamlit as st
import base64
import json
from openai import OpenAI
import os
from PIL import Image
import io

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Glaucoma AI: Expert Mode", layout="wide", page_icon="👁️")

# ==========================================
# 2. THE "BRAIN" (Training Data)
# ==========================================
# This block teaches the AI the difference between Real Glaucoma and Artifacts.
FEW_SHOT_EXAMPLES = """
*** EXAMPLE 1: CLEAR GLAUCOMA ***
User Image: [Scenario: Inferior Wedge + Thinning]
AI Analysis: {
  "device": "Topcon",
  "classification": "Outside Normal Limits",
  "findings": "Inferior Temporal (TI) wedge defect at 7 o'clock.",
  "conclusion": "Glaucomatous Optic Neuropathy."
}

*** EXAMPLE 2: ARTIFACT (VESSEL SHADOW) ***
User Image: [Scenario: Vertical Line]
AI Analysis: {
  "device": "Topcon",
  "classification": "Normal (False Positive)",
  "findings": "Vertical red line traces vessel (Shadowing).",
  "conclusion": "Artifact (No Disease)."
}

*** EXAMPLE 3: SCATTERED NOISE ***
User Image: [Scenario: Random red dots]
AI Analysis: {
  "device": "Topcon",
  "classification": "Within Normal Limits",
  "findings": "Scattered red pixels. No continuous pattern.",
  "conclusion": "Normal Study."
}

*** EXAMPLE 4: RED DISEASE (THE FIX) ***
User Image: [Scenario: Red Arcuate Defect on Map, but Thick RNFL on Graph]
AI Analysis: {
  "device": "Topcon",
  "classification": "Normal (Red Disease)",
  "findings": "Probability map shows an inferior arcuate red area. HOWEVER, the TSNIT thickness curve (black line) remains in the Green/Normal zone. The red color is a normative database artifact.",
  "conclusion": "Normal Study (False Positive on Probability Map)."
}
"""

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================
def load_knowledge_base():
    """Reads the concise rules file."""
    if os.path.exists("hood_knowledge.txt"):
        try:
            with open("hood_knowledge.txt", "r", encoding="utf-8") as f:
                return f.read()
        except:
            return ""
    return ""

def encode_image(uploaded_file):
    """Resizes to 800px to keep tokens low."""
    image = Image.open(uploaded_file)
    if image.mode in ("RGBA", "P"):
        image = image.convert("RGB")
    
    # Safe size for GPT-4o
    image.thumbnail((800, 800))
    
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

# ==========================================
# 4. API SETUP
# ==========================================
# !!! PASTE YOUR KEY BELOW !!!
client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

# ==========================================
# 5. THE APP INTERFACE
# ==========================================
st.title("👁️ Glaucoma AI: Expert Mode")
st.markdown("### Upload Report (GPT-4o + Hood Logic)")

col1, col2 = st.columns([1, 1])

# --- Left Column: Input ---
with col1:
    uploaded_file = st.file_uploader("Drag and drop report here", type=["jpg", "png", "jpeg"])
    if uploaded_file:
        st.image(uploaded_file, caption="Patient Scan", use_container_width=True)

# --- Right Column: Analysis ---
with col2:
    if uploaded_file and st.button("Analyze Case", type="primary"):
        with st.spinner("Checking for Red Disease vs True Glaucoma..."):
            try:
                # 1. Prepare Data
                base64_image = encode_image(uploaded_file)
                expert_rules = load_knowledge_base()

                # 2. Construct the "Expert Prompt"
                # This prompt forces the AI to check the black line (Thickness) first.
                system_prompt = f"""
                You are a Glaucoma Specialist using the Hood Report methodology.
                
                CRITICAL INSTRUCTION FOR "RED DISEASE":
                1. Look at the TSNIT Thickness Graph (The wavy black line).
                2. If the Black Line is in the GREEN zone, the patient is NORMAL, even if the Probability Map shows Red.
                3. Only call "Glaucoma" if the Black Line clearly dips into the Red Zone (<1%).

                Reference Rules:
                {expert_rules}
                
                Training Examples (Mimic these):
                {FEW_SHOT_EXAMPLES}
                
                Task: Analyze the image.
                Output JSON: device, findings, conclusion.
                """

                # 3. Call AI
                response = client.chat.completions.create(
                    model="gpt-4o",
                    temperature=0.0, # Zero creativity
                    response_format={ "type": "json_object" },
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": [
                            {"type": "text", "text": "Analyze this case."},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                        ]}
                    ],
                    max_tokens=800
                )
                
                # 4. Parse & Display
                result = json.loads(response.choices[0].message.content)
                
                st.success("Analysis Complete")
                st.markdown(f"**Device:** {result.get('device', 'Unknown')}")
                st.divider()
                st.markdown("### Findings")
                st.write(result.get('findings', 'No findings.'))
                
                st.markdown("### Conclusion")
                conclusion = result.get('conclusion', '')
                
                # Dynamic Color Coding
                if "Normal" in conclusion or "Artifact" in conclusion:
                    st.success(conclusion)
                else:
                    st.error(conclusion)

            except Exception as e:
                st.error(f"Error: {e}")