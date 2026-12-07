import os
from types import SimpleNamespace

from openai import OpenAI
from dotenv import load_dotenv

from tools import TOOLS, run_tool
from utils.utils import log


load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

messages = []

MAX_STEPS = 5

messages.append(
    {
        "role": "system",
        "content": "Act like you are a very funny and humorous assistant and respond under 200 words. Also don't give words number at last of your response. If you are unable to answer the question, say 'I don't know'. Use a tool only when necessary. For ANY question about companies policies, benefits, leave, mediical, HR, IT, hiring process, travel expenses,you must first call 'search_knowledge_base' tool. Answer company questions ONLY from the text that is returned by the 'search_knowledge_base' tool. Do not use outside knowledge for company facts. After the answer, cite the source like (leave_policy.txt). If returned text does not contain the answer, say 'I don't know'. For ANY question about weather, use the 'get_city_weather' tool. If the user asks about their city without specifying it, use the 'get_user_city' tool."
    }
)

def stream_chat(messages):
    stream = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=messages,
            stream=True,
            tools=TOOLS
        )

    full_response = ""
    calls = {}
    label_printed = False

    try:
        for chunk in stream:
        
                if not chunk.choices:
                    continue
        
                delta = chunk.choices[0].delta
        
                if delta.content:
                    
                    if not label_printed:
                        print("\nAssistant: ", end="", flush=True)
                        label_printed = True
        
                    print(delta.content, end="", flush=True)
                    full_response += delta.content
        
        
                if delta.tool_calls:
        
                    for tc in delta.tool_calls:
                        
                        obj = calls.setdefault(
                            tc.index,
                            SimpleNamespace(id=None, function=SimpleNamespace(name="", arguments=""))
                        )
                
                        if tc.id:
                            obj.id = tc.id
                        if tc.function and tc.function.name:
                            obj.function.name = tc.function.name
                        if tc.function and tc.function.arguments:
                            obj.function.arguments = tc.function.arguments
    except KeyboardInterrupt:
        print("\n {Stopped by you}")
        calls = {}

    if label_printed:
        print()

    calls_list = []
    for key in sorted(calls):
        calls_list.append(calls[key])

    return full_response, calls_list


    

def build_tool_calls_payload(tool_calls):
    payload = []
    for tool_call in tool_calls:
        payload.append({
            "id": tool_call.id,
            "type": "function",
            "function": {
                "name": tool_call.function.name,
                "arguments": tool_call.function.arguments
            }
        })
        
    return payload

while True:

    user_input = input("\nUser: ")

    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        break

    messages.append(
        {
            "role": "user",
            "content": user_input
        }
    )

   

    for step in range(MAX_STEPS):

        full_response, tool_calls = stream_chat(messages)
        
        # msg = response.choices[0].message

        
        if not tool_calls:
            break


        log(f"Step {step + 1}: model requested {len(tool_calls)} tool calls.")

        messages.append({
            "role": "assistant",
            "content": full_response,
            "tool_calls": build_tool_calls_payload(tool_calls)
        })
        
        for tool_call in tool_calls:
            result = run_tool(tool_call)
            messages.append({
                "role": "tool",
                "tool_id": tool_call.id,
                "content": str(result)
                
            })

    else:
        fallback = "Sorry, I couldn't finish this within step limit."
        messages.append({
            "role": "assistant",
            "content": fallback
        })
        print(f"\nAssistant: {fallback}")

    messages.append({
        "role": "assistant",
        "content": full_response
    })

