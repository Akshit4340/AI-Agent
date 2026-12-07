from datetime import datetime
import json
import json
import requests

import json
from utils.utils import log
from rag import search

def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_city_weather(city):
    url = f"https://wttr.in/{city}?format=2"
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    return response.text

def get_user_city():
    return "Raipur"

def search_knowledge_base(query):
    result = search(query, 2)

    log(f"Knowledge base search: {query}")

    for r in result:
         log(f"    {r['score']:.2f} - {r['source']} #{r['chunk_id']}")

    blocks = []

    for r in result:

         sourceFileName = r['source']
         chunkId = r['chunk_id']
         chunkText = r['text']



         hearder = f"[{sourceFileName} #{chunkId}]"
         block = f"{hearder}\n{chunkText}"
         blocks.append(block)


    return "\n\n".join(blocks)
         
    

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Returns the current date and time in the format YYYY-MM-DD HH:MM:SS.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function" : {
            "name": "get_city_weather",
            "description": "Returns the current weather for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The name of the city to get the weather for."
                    }
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function" : {
            "name": "get_user_city",
            "description": "Returns the user's city. Use this when the user says 'my city' or 'where am I', wihout specifying the city.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
         "type": "function",
         "function": {
              "name": "search_knowledge_base",
              "description": "Searches the company knowledge base: leave, medical, HR, IT, hiring process, travel expenses. Use this when the user asks questions about company policies or procedures. Return the most relevant information from the knowledge base.",
              "parameters": {
                    "type": "object",
                    "properties": {
                            "query": {
                                "type": "string",
                                "description": "The user's query to search, rewritten in a way that is relevant to the knowledge base."
                            }
                    },
                    "required": ["query"]
                }
         },
         
    }
]

FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time": get_current_time,
    "get_user_city": get_user_city,
    "get_city_weather": get_city_weather,
    "search_knowledge_base": search_knowledge_base
}


def run_tool(tool_call):
    func_name = tool_call.function.name
    func_args = {}
    
    try:
        func_args = json.loads(tool_call.function.arguments or "{}")
        log(f"Calling function {func_name} with arguments: {func_args}")
        fn = FUNCTION_NAME_TO_FUNCTION_MAP[func_name]
    
        result = fn(**func_args)
    
    except Exception as e:
            result = f"Error occurred while executing function {func_name}: {e}"
            print(result)
    
    
    log(f"    {result}")

    return str(result)