from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
import os
from dotenv import load_dotenv
import base64

# --- Configuration ---
load_dotenv()

# --- LangChain Tools ---

@tool
def ocr_tool(image_path: str) -> str:
    """
    Reads English text from an image using the Gemini 1.5 Vision model.
    This is highly accurate for stylized and artistic fonts.
    """
    try:
        llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0)
        with open(image_path, "rb") as f:
            image_bytes = f.read()
        encoded_image = base64.b64encode(image_bytes).decode("utf-8")
        
        # A very specific prompt to force the model to act like an OCR engine
        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": "Analyze the attached image and extract all English text present within it. "
                            "Your response must ONLY contain the text you have identified, transcribed exactly as it appears. "
                            "Do not add any commentary, descriptions, or introductory phrases like 'The text in the image is:'. "
                            "If there is no discernible English text in the image, you must respond with the exact phrase 'No text found.' and nothing else."
                },
                {
                    "type": "image_url", 
                    "image_url": {"url": f"data:image/png;base64,{encoded_image}"}
                },
            ]
        )
        response = llm.invoke([message])
        return response.content.strip()

    except FileNotFoundError:
        return f"Error: Image file not found at {image_path}"
    except Exception as e:
        return f"An error occurred during Gemini OCR: {e}"

@tool
def image_description_tool(image_path: str) -> str:
    """
    Generates a detailed description of an image using the Gemini Vision model.
    """
    try:
        llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest")
        with open(image_path, "rb") as f:
            image_bytes = f.read()
        encoded_image = base64.b64encode(image_bytes).decode("utf-8")
        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": "Describe this manga panel in a detailed, narrative style. "
                            "Focus on the characters, their expressions, the setting, and any actions taking place. "
                            "Do not include any text you see in the image; only describe the visual elements."
                },
                {
                    "type": "image_url", 
                    "image_url": {"url": f"data:image/png;base64,{encoded_image}"}
                },
            ]
        )
        response = llm.invoke([message])
        return response.content
    except FileNotFoundError:
        return f"Error: Image file not found at {image_path}"
    except Exception as e:
        return f"An error occurred during image description: {e}"

if __name__ == '__main__':
    test_panel_path = os.path.join("temp_panels", "panel_1.png")
    if not os.path.exists(test_panel_path):
        print("Test panels not found. Please run 'python image_processing.py --image_path <your_manga_page>' first.")
    else:
        print(f"--- Testing Tools on: {test_panel_path} ---")
        
        print("\n[OCR Tool Output]")
        ocr_text = ocr_tool.invoke({"image_path": test_panel_path})
        print(ocr_text)

        print("\n[Image Description Tool Output]")
        description = image_description_tool.invoke({"image_path": test_panel_path})
        print(description)