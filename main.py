import asyncio
import os
from typing import TypedDict, Annotated
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END
from edge_tts import Communicate


# 1. Define the State
class StoryState(TypedDict):
    topic: str
    culture_type: str  # mythological, cultural, emotional, ancestral
    language: str  # e.g., 'hi' (Hindi), 'te' (Telugu), 'en' (English)
    script: str
    audio_path: str


# 2. Initialize Sarvam-1 via Ollama
# Ensure you have run 'ollama pull mashriram/sarvam-1'
llm = ChatOllama(model="mashriram/sarvam-1", temperature=0.7)


# 3. Define the Nodes
async def generate_script_node(state: StoryState):
    """Generates a storytelling script using Sarvam-1."""
    prompt = f"""
    You are a professional cultural storyteller. 
    Write a short, engaging {state["culture_type"]} story about {state["topic"]}.
    Keep it under 200 words for a short video format.
    Focus on rich cultural details.
    The story should be in {state["language"]}.
    """
    response = await llm.ainvoke(prompt)
    return {"script": response.content}


async def generate_audio_node(state: StoryState):
    """Converts the script to speech using edge-tts (multilingual)."""
    # Mapping language to edge-tts voices
    voice_map = {
        "hindi": "hi-IN-MadhurNeural",
        "bengali": "bn-IN-BashkarNeural",
        "telugu": "te-IN-MohanNeural",
        "tamil": "ta-IN-ValluvarNeural",
        "kannada": "kn-IN-GaganNeural",
        "marathi": "mr-IN-ManoharNeural",
        "gujarati": "gu-IN-NiranjanNeural",
        "malayalam": "ml-IN-MidhunNeural",
        "punjabi": "pa-IN-OjasNeural",
        "odia": "or-IN-SukantNeural",
        "assamese": "as-IN-PriyomNeural",
        "urdu": "ur-IN-SalmanNeural",
        "english": "en-IN-PrabhatNeural",  # Indian accent male
    }
    lang = state["language"].lower()

    # Select voice from the male-only map, default to Hindi if not found
    selected_voice = voice_map.get(lang, "hi-IN-MadhurNeural")

    output_file = f"output_story_{lang}.mp3"

    # We use a slightly slower rate (-5%) for a more 'storyteller' feel
    communicate = Communicate(state["script"], selected_voice, rate="-5%")
    await communicate.save(output_file)

    return {"audio_path": output_file}


# 4. Build the Graph
workflow = StateGraph(StoryState)

# Add Nodes
workflow.add_node("writer", generate_script_node)
workflow.add_node("narrator", generate_audio_node)

# Connect Nodes
workflow.set_entry_point("writer")
workflow.add_edge("writer", "narrator")
workflow.add_edge("narrator", END)

# Compile
app = workflow.compile()


# 5. Execution Function
async def run_storyteller():
    inputs: StoryState = {
        "topic": "The significance of the Peepal tree in Indian villages",
        "culture_type": "cultural",
        "language": "marathi",  # Change to 'english' or 'telugu' as needed
        "script": "",  # Default empty script
        "audio_path": "",  # Default empty audio path
    }

    print("--- Starting Story Generation ---")
    async for output in app.astream(inputs):
        for key, value in output.items():
            print(f"Node '{key}' finished.")
            if "script" in value:
                print(f"Script: {value['script'][:100]}...")


if __name__ == "__main__":
    asyncio.run(run_storyteller())
