"""
HuggingFace Spaces Deployment - OSS Assistant
Qwen2.5-7B-Instruct via HuggingFace Router
Gradio 6.x compatible (uses type="messages")
"""

import os
import requests
import gradio as gr

HF_TOKEN = os.getenv("HF_TOKEN", "")
HF_URL   = "https://router.huggingface.co/v1/chat/completions"
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct:together"

SYSTEM_PROMPT = """You are a helpful, harmless, and honest AI assistant built on Qwen2.5.
You are concise and factual. You refuse harmful requests politely."""

MAX_HISTORY = 8  # turns


def respond(message, history):
    # history is Gradio 'messages' format: list of {"role","content"}
    history = history or []

    if not message.strip():
        return "", history

    api_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in history[-(MAX_HISTORY * 2):]:
        api_messages.append({"role": m["role"], "content": m["content"]})
    api_messages.append({"role": "user", "content": message})

    try:
        r = requests.post(
            HF_URL,
            headers={"Authorization": f"Bearer {HF_TOKEN}"},
            json={"model": MODEL_ID, "messages": api_messages,
                  "max_tokens": 512, "temperature": 0.7},
            timeout=30
        )
        reply = r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        reply = f"Error: {str(e)}"

    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply},
    ]
    return "", history


with gr.Blocks(title="OSS Assistant · Qwen2.5") as demo:
    gr.Markdown("""
    # 🤖 OSS Personal Assistant
    **Model**: Qwen2.5-7B-Instruct · **Interface**: Gradio · **Memory**: Last 8 turns
    """)

    chatbot = gr.Chatbot(height=400)
    with gr.Row():
        msg    = gr.Textbox(placeholder="Type your message...", scale=5, label="")
        submit = gr.Button("Send", variant="primary", scale=1)
    clear = gr.Button("Clear")

    submit.click(respond, [msg, chatbot], [msg, chatbot])
    msg.submit(respond, [msg, chatbot], [msg, chatbot])
    clear.click(lambda: ([], ""), outputs=[chatbot, msg])

demo.launch()