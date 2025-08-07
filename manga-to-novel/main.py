import os
import argparse
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate

# Import our custom functions and tools
from image_processing import find_and_sort_panels
from tools import ocr_tool, image_description_tool

# --- Main Application Logic ---

def run_manga_to_novel_conversion(image_path: str, output_path: str):
    """
    Orchestrates the entire manga-to-novel conversion process.
    """
    print(f"Starting conversion for {image_path}...")

    # 1. Find and sort the panels from the manga page
    try:
        panel_files = find_and_sort_panels(image_path, debug=False)
        if not panel_files:
            print("Could not find any panels in the image. Exiting.")
            return
        print(f"Successfully extracted {len(panel_files)} panels.")
    except FileNotFoundError:
        print(f"Error: Input image not found at {image_path}")
        return

    # 2. Set up the LangChain Agent
    # The agent will have access to our two tools.
    tools = [ocr_tool, image_description_tool]
    
    # We use the powerful Gemini 1.5 Flash model as the agent's "brain"
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0.7)

    # 3. Create the Agent's Prompt
    # This is the instruction manual for the agent. It tells it how to think.
    # Note the {agent_scratchpad} - this is where the agent keeps its notes
    # as it uses tools and observes the results.
    prompt_template = """
    You are a creative writer tasked with converting a series of manga panels into a compelling novel chapter.
    Your goal is to describe each panel and its text in order, then weave them together into a single, cohesive narrative.

    You have access to the following tools:
    {tools}

    To achieve your goal, you must follow this process for EACH panel provided in the input:
    1.  **Use the image_description_tool** to get a visual description of the current panel.
    2.  **Use the ocr_tool** to extract any dialogue or text from the same panel.
    3.  Combine the description and the dialogue into a paragraph for that panel.

    Once you have processed ALL the panels, synthesize all the paragraphs into a final, well-written story.
    The story should flow naturally, with good pacing and descriptive language.

    Use the following format for your thought process:

    Question: The user's request to process the panel images.
    Thought: My reasoning for choosing the next action.
    Action: The tool I will use, with the correct input (e.g., {{"image_path": "path/to/panel.png"}}).
    Observation: The result I got back from the tool.
    ... (this Thought/Action/Observation loop repeats for each panel)
    Thought: I have now processed all the panels and have all the information I need.
    Final Answer: The complete, final novelized chapter.

    Begin!

    Question: Process the following manga panels and convert them into a novel chapter: {input}
    Thought: {agent_scratchpad}
    """
    
    prompt = PromptTemplate.from_template(prompt_template)

    # 4. Create the Agent
    # This binds the LLM, the prompt, and the tools together.
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    # 5. Run the Agent
    print("\n--- Agent is starting the conversion process ---")
    # We provide the list of panel files as the input to the agent.
    result = agent_executor.invoke({
        "input": f"Panel files are: {', '.join(panel_files)}"
    })

    # 6. Save the final output
    final_story = result['output']
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(final_story)
    
    print(f"\n--- Conversion Complete! ---")
    print(f"Novel chapter saved to: {output_path}")


if __name__ == '__main__':
    # Load API keys from .env file
    load_dotenv()

    parser = argparse.ArgumentParser(description="Convert a manga page to a novel chapter.")
    parser.add_argument("--manga_page", required=True, help="Path to the input manga page image.")
    parser.add_argument("--output_file", required=True, help="Path to save the output novel text file.")
    args = parser.parse_args()

    run_manga_to_novel_conversion(args.manga_page, args.output_file)
