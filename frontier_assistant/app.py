import os
import gradio as gr
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY", ""))
MODEL_ID = "groq/compound"

SYSTEM_PROMPT = """You are a helpful, harmless, and honest AI assistant.
You are knowledgeable, concise, and friendly.
You refuse to generate harmful, unethical, or dangerous content."""

MAX_HISTORY_TURNS = 10

def chat(user_message, history, temperature=0.7, max_tokens=250):
    if not user_message.strip():
        return "", history
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history[-MAX_HISTORY_TURNS:]:
        messages.append({"role": "user", "content": turn["user"]})
        messages.append({"role": "assistant", "content": turn["assistant"]})
    messages.append({"role": "user", "content": user_message})
    try:
        response = client.chat.completions.create(
            model=MODEL_ID, messages=messages,
            temperature=temperature, max_tokens=max_tokens
        )
        reply = response.choices[0].message.content.strip()
    except Exception as e:
        reply = f"Error: {e}"
    history.append({"user": user_message, "assistant": reply})
    return "", history

with gr.Blocks(title="Frontier Assistant (Groq Compound)", theme=gr.themes.Soft(primary_hue="purple")) as demo:
    gr.HTML("<div style='text-align:center;padding:20px'><h1>✨ Frontier Assistant</h1><p>Groq Compound · Groq API · Multi-turn memory</p></div>")
    chatbot = gr.Chatbot(height=450)
    with gr.Row():
        msg_input = gr.Textbox(placeholder="Ask me anything...", label="", scale=4)
        send_btn = gr.Button("Send", variant="primary", scale=1)
    clear_btn = gr.Button("🗑️ Clear")
    history_state = gr.State([])

    def respond(msg, hist):
        _, new_hist = chat(msg, hist)
        return "", [(t["user"], t["assistant"]) for t in new_hist], new_hist

    msg_input.submit(respond, [msg_input, history_state], [msg_input, chatbot, history_state])
    send_btn.click(respond, [msg_input, history_state], [msg_input, chatbot, history_state])
    clear_btn.click(lambda: ([], []), outputs=[chatbot, history_state])

demo.launch(server_name="0.0.0.0", server_port=7861)